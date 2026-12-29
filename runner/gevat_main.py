"""Fit or reload the GEVAT VAE and export signed E and D scores.

Usage from a fresh model directory
    python /path/to/gevat/runner/gevat_main.py panel.raw panel.bim cc

The three arguments are positional. This module starts work at import time.
Use the single-folder launcher's --association-only path to reuse scores.
"""

import os
import subprocess
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from hyperopt import fmin, hp, tpe, space_eval
from matplotlib import pyplot as plt

import utils
from utils import load_real_genotype_data_case_control, load_real_genotype_data

# Seed the Python, NumPy and TensorFlow draws. The split uses 42 in utils.
# Hyperopt receives no explicit rstate, so retain the selected fit and logs.
import random
SEED = 11
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
# For TensorFlow random operations
try:
    tf.random.set_seed(SEED)
except Exception:
    pass


os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'

os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

physical_devices = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(physical_devices))
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)

@tf.keras.utils.register_keras_serializable(package="Custom", name="VAE")
class VAE(tf.keras.Model):
    """Map B rows of M dosages through a sampled d-dimensional latent code.

    The encoder has 2d outputs per row. The first d encode the means and
    the remaining d encode log variances. The decoder returns B by M values.
    """
    def __init__(self, encoder, decoder, **kwargs):
        """Connect a Gaussian encoder and a dosage decoder.

        Parameters
        ----------
        encoder : tf.keras.Model
            Maps M SNP dosages to d means followed by d log variances.
        decoder : tf.keras.Model
            Maps a sampled d-vector back to the same M SNPs in input order.
        **kwargs
            Base Keras model options such as name and dtype.
        """
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def get_config(self) -> dict:
        """Return a Keras configuration dict with serialized encoder and decoder.

        Keras stores the learned parameter arrays separately in the checkpoint.
        """
        config = super(VAE, self).get_config()
        config.update({
            'encoder': tf.keras.utils.serialize_keras_object(self.encoder),
            'decoder': tf.keras.utils.serialize_keras_object(self.decoder),
        })
        return config

    @classmethod
    def from_config(cls, config: dict) -> 'VAE':
        """Rebuild both networks from the dict returned by get_config.

        The two network entries are popped from config. Pass a copy to retain
        the original dictionary. Keras restores fitted weights separately.
        """
        encoder = tf.keras.utils.deserialize_keras_object(config.pop('encoder'))
        decoder = tf.keras.utils.deserialize_keras_object(config.pop('decoder'))
        return cls(encoder=encoder, decoder=decoder)

    def reparameterize(self, mean, log_var):
        """Sample a diagonal Gaussian using the reparameterization trick.

        Parameters
        ----------
        mean, log_var : tf.Tensor
            Matching (batch, latent_dim) posterior means and log variances.

        Returns
        -------
        tf.Tensor
            A draw of the same shape, mean + exp(log_var / 2) * epsilon,
            with independent standard normal noise for every entry.
        """
        epsilon = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * epsilon

    def call(self, inputs):
        """Reconstruct a batch of M SNP dosages per individual.

        Parameters
        ----------
        inputs : tf.Tensor
            Dosages of shape (batch, M), in the training feature order.

        Returns
        -------
        tf.Tensor
            Linear decoder predictions of shape (batch, M). Sampling also
            occurs during inference, so repeated predictions may differ.
        """
        z_mean, z_log_var = tf.split(self.encoder(inputs), num_or_size_splits=2, axis=1)
        z = self.reparameterize(z_mean, z_log_var)
        reconstructed = self.decoder(z)
        return reconstructed

@tf.keras.utils.register_keras_serializable(package="Custom", name="vae_loss")
def vae_loss(encoder):
    """Build the reconstruction and Gaussian prior loss for Keras.

    Parameters
    ----------
    encoder : tf.keras.Model
        Network taking a B by M genotype matrix to B by 2d latent parameters.

    Returns
    -------
    callable
        Function of input and reconstruction matrices of equal shape. Its
        scalar result is mean squared dosage error plus mean KL divergence
        to a standard normal prior. Each term uses its own elementwise mean.
    """

    def loss(x, x_reconstructed):
        """Return scalar reconstruction MSE plus mean Gaussian KL divergence.

        Parameters
        ----------
        x, x_reconstructed : tf.Tensor
            Original and predicted dosages of shape (batch, M).

        Returns
        -------
        tf.Tensor
            Mean squared error across all dosage entries plus the mean KL
            term across all latent entries. The encoder is evaluated again
            on x to obtain the Gaussian parameters for the KL term.
        """
        z_mean, z_log_var = tf.split(encoder(x), num_or_size_splits=2, axis=1)
        reconstruction_loss = tf.reduce_mean(
            tf.square(tf.cast(x, x_reconstructed.dtype) - x_reconstructed)
        )
        kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        return reconstruction_loss + kl_loss
    return loss

def create_vae_model(input_dim, num_hidden_layers_encoder, num_hidden_layers_decoder, encoding_dimensions,
                     decoding_dimensions, activation, batch_size, epochs, learning_rate, latent_dim):
    """Construct and compile one candidate for the VAE search.

    Parameters
    ----------
    input_dim, latent_dim : int
        Number of input variants M and sampled coordinates d.
    num_hidden_layers_encoder, num_hidden_layers_decoder : int
        Hidden layer counts, excluding the two output projections.
    encoding_dimensions, decoding_dimensions : int
        Units in each hidden layer of the respective network.
    activation : str
        Keras activation for encoder layers and decoder hidden layers.
    batch_size, epochs : int
        Trial settings consumed by the caller at fit time.
    learning_rate : float
        Step size for Adam.

    Returns
    -------
    VAE
        Untrained model with a linear M-unit output in RAW column order.
    """
    encoder_layers = [input_dim] + [encoding_dimensions] * num_hidden_layers_encoder + [2 * latent_dim]
    encoder = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        *[tf.keras.layers.Dense(layer, activation=activation) for layer in encoder_layers[1:]]
    ])

    decoder = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(latent_dim,)),
        *[
            tf.keras.layers.Dense(decoding_dimensions, activation=activation)
            for _ in range(num_hidden_layers_decoder)
        ],
        # Integer dosages can reach 2. A linear output allows real-valued predictions.
        tf.keras.layers.Dense(input_dim, activation=None),
    ])

    vae = VAE(encoder=encoder, decoder=decoder)
    loss_function = vae_loss(vae.encoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss=loss_function)

    return vae

def save_model(model, snp_data_loc, directory, override=False):
    """Save the VAE as <directory>/<RAW stem>.keras.

    The caller selects the case-only or pooled checkpoint directory.
    An existing file raises FileExistsError unless override is true.
    The RAW path supplies the basename only. Returns None.
    """
    filename = f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}.keras"
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    print("Saving model to filepath", filepath)
    if os.path.exists(filepath) and not override:
        raise FileExistsError(f"The file {filename} already exists. Set override=True to overwrite.")
    model.save(filepath)

def load_model(snp_data_loc, directory_loc):
    """Load the VAE named by the RAW stem under directory_loc.

    Return None for a missing checkpoint. Load an existing network with
    compile=False for inference. Incompatible files raise a loading error.
    Check SNP order separately before using the restored parameters.
    """
    filename = f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}.keras"
    filepath = os.path.join(directory_loc, filename)
    if os.path.exists(filepath):
        print('Loading saved model: ', filepath)
        # Reconstruction and weight extraction do not need training loss/optimizer state.
        return tf.keras.models.load_model(
            filepath, custom_objects={"VAE": VAE, "vae_loss": vae_loss}, compile=False
        )
    else:
        print('Model not found: ', filepath)
        print('Now training...')
        return None

# cc_com is the pooled binary VAE option. Only the separate choice of
# association null model determines whether MOKA fits a logistic or linear model.
directory = ""
snp_data_loc = sys.argv[1]

if sys.argv[3] == 'quantitative' or sys.argv[3] == 'cc_com':
    X_train, X_test, snp_data, phenotype, y_train, y_test = load_real_genotype_data(snp_data_loc)

    hopt = "hopt_cc_com_or_quant"
    directory = f"{os.getcwd()}/model_cc_com_qt"
else:
    X_train, X_test, snp_data = load_real_genotype_data_case_control(snp_data_loc)

    hopt = "hopt"
    directory = f"{os.getcwd()}/model"

def objective(params):
    """Score a Hyperopt parameter dict using the last validation loss.

    Each trial fits a new model to the training genotypes, reserving 25%
    of those rows for validation. The return dict contains loss and status.
    """
    model = create_vae_model(input_dim=X_train.shape[1], **params)
    history = model.fit(X_train, X_train,
                        epochs=params['epochs'],
                        batch_size=params['batch_size'],
                        validation_split=0.25,
                        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
                        verbose=1)
    return {'loss': history.history['val_loss'][-1], 'status': 'ok'}



# A matching filename takes precedence over a new search. Check the source
# panel, alleles and feature order before reusing an existing checkpoint.
try:
    best_model = load_model(snp_data_loc, directory)
except Exception as e:
    raise RuntimeError(
        "Existing VAE checkpoint could not be loaded; refusing to retrain or overwrite it. "
        "Check the checkpoint and Keras/custom-model compatibility."
    ) from e


if best_model is None:
    space = {
        'num_hidden_layers_encoder': hp.choice('num_hidden_layers_encoder', range(1, 17)),
        'num_hidden_layers_decoder': hp.choice('num_hidden_layers_decoder', range(1, 17)),
        'encoding_dimensions': hp.choice('encoding_dimensions', [128, 256, 512]),
        'decoding_dimensions': hp.choice('decoding_dimensions', [128, 256, 512]),
        'activation': hp.choice('activation', ['relu', 'sigmoid']),
        'learning_rate': hp.choice('learning_rate', [0.000001, 0.00001, 0.0001, 0.001]),
        'epochs': hp.choice('epochs', [ 50, 100,150]),
        'batch_size': hp.choice('batch_size', [16, 32, 64, 128]),
        'latent_dim': hp.choice('latent_dim', [4, 8, 16, 32, 64, 128, 512, 1024, int(X_train.shape[1] * 0.01),
                                               int(X_train.shape[1] * 0.05), int(X_train.shape[1] * 0.1),
                                               int(X_train.shape[1] * 0.5)])
    }

    best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=10)
    best_hyperparameters = space_eval(space, best)
    print("Best hyperparameters for VAE:", best_hyperparameters)
    best_model = create_vae_model(input_dim=X_train.shape[1], **best_hyperparameters)
    best_history = best_model.fit(X_train, X_train, epochs=best_hyperparameters['epochs'],
                                  batch_size=best_hyperparameters['batch_size'], validation_split=0.25, callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
                             verbose=1)
    plt.figure(figsize=(10, 6))
    plt.plot(best_history.history['loss'], label='Training Loss')
    plt.plot(best_history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    output_folder = "model_outputs"
    if hopt:
        output_folder = output_folder + "/" + hopt
    os.makedirs(output_folder, exist_ok=True)
    plt.savefig(os.path.join(output_folder, f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_loss_curve.png"))
    plt.show()
    save_model(best_model, snp_data_loc, directory)

# Reconstruct input data using the trained VAE
reconstructed_data_test = best_model.predict(X_test)
reconstructed_full_data = best_model.predict(snp_data)

mse_test = utils.compute_rmse(X_test, reconstructed_data_test)**2
mse_whole = utils.compute_rmse(snp_data, reconstructed_full_data)**2
utils.save_mse_values(snp_data_loc, mse_test, mse_whole, hopt=hopt)
# Calculate R²

r2_test = np.mean(utils.evaluate_r2(X_test, reconstructed_data_test))
r2_whole = np.mean(utils.evaluate_r2(snp_data, reconstructed_full_data))
utils.save_r2_scores(snp_data_loc, r2_test, r2_whole, hopt=hopt)


print("MSE:", mse_whole)
print("R²:", r2_whole)

# This is a fold summary of one fitted VAE. No fold-specific training occurs.
avg_mse_test, avg_r2_test = utils.cross_validate_vae(snp_data, best_model)

# The CV MSE writer reuses the preceding MSE filename. Keep the console log
# to preserve the initial test and whole-data scores separately.
utils.save_mse_values_cv(snp_data_loc, avg_mse_test, hopt=hopt)
utils.save_r2_scores_cv(snp_data_loc, avg_r2_test, hopt=hopt)


# Extract feature importance
feature_importance_decoder = utils.extract_decoder_reconstruction_weights(best_model)
feature_importance_encoder = utils.extract_encoder_weights(best_model)

# In this runner pandas treats the first BIM line as column names.
# A standard headerless BIM therefore loses its first record at the join.
# Compare the exported IDs to the BIM as described in docs/training.md.
bim = pd.read_csv(sys.argv[2], sep="\t")
# Obtain SNPs and weights for both decoder and encoder
utils.obtain_snps_and_weights(X_train, feature_importance_decoder, bim, snp_data_loc, "decoder", hopt=hopt)
utils.obtain_snps_and_weights(X_train, feature_importance_encoder, bim, snp_data_loc, "encoder", hopt=hopt)
