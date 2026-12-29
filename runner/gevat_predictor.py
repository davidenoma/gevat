"""Fit classifiers to VAE latent means from a binary PLINK RAW file.

Run in a separate working directory. The script reads argv and starts work
on import. The VAE checkpoint path is shared with pooled reconstruction
experiments. This entry point reports prediction metrics.
"""

import os
import sys

import keras
import numpy as np
import tensorflow as tf
from hyperopt import fmin, hp, tpe, space_eval, STATUS_OK
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, r2_score
from sklearn.utils import class_weight,resample
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
# Set global seed (consistent across runs)
import random
SEED = 11
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
try:
    tf.random.set_seed(SEED)
except Exception:
    pass
# Set up environment
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'
physical_devices = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(physical_devices))
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)
import utils
from utils import load_real_genotype_data, cross_validate_classifier, save_classifier_metrics


# Load data
snp_data_loc = sys.argv[1]

X_train, X_test, snp_data, phenotype, y_train, y_test = load_real_genotype_data(snp_data_loc)
scaler = StandardScaler()

# The VAE receives the original dosages. Standardization is applied later
# to latent means. Require 1/2 labels upstream as all non-1 values map to 1.
y_train = np.where(y_train == 1, 0, 1)
y_test = np.where(y_test == 1, 0, 1)
phenotype = np.where(phenotype == 1, 0, 1)


# Extract SNP file name from path
snp_file_name = os.path.basename(snp_data_loc)
hopt = "gevat_classifier"

# Define the VAE class
@keras.saving.register_keras_serializable(package="Custom", name="VAE")
class VAE(tf.keras.Model):
    """Reconstruct genotype batches while learning features for classification.

    The encoder returns concatenated means and log variances. The decoder
    uses a random draw during reconstruction. The classifiers use only the
    first half of the encoder output, standardized with training statistics.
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

    def get_config(self):
        """Return a Keras configuration dict with serialized encoder and decoder.

        Keras stores the learned parameter arrays separately in the checkpoint.
        """
        config = super(VAE, self).get_config()
        config.update({
            'encoder': keras.saving.serialize_keras_object(self.encoder),
            'decoder': keras.saving.serialize_keras_object(self.decoder),
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild both networks from the dict returned by get_config.

        The two network entries are popped from config. Pass a copy to retain
        the original dictionary. Keras restores fitted weights separately.
        """
        encoder = keras.saving.deserialize_keras_object(config.pop('encoder'))
        decoder = keras.saving.deserialize_keras_object(config.pop('decoder'))
        return cls(encoder=encoder, decoder=decoder)


@keras.saving.register_keras_serializable(package="Custom", name="vae_loss")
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
    @keras.saving.register_keras_serializable(name="loss")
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
# Custom EarlyStopping callback to prevent loss from going below zero
class CustomEarlyStopping(tf.keras.callbacks.Callback):
    """Stop a VAE trial after an epoch with negative training or validation loss.

    This callback checks the sign of the reported loss. The separate Keras
    EarlyStopping callback handles patience and restoration of weights.
    """
    def on_epoch_end(self, epoch, logs=None):
        """Set model.stop_training when a reported loss falls below zero.

        Parameters
        ----------
        epoch : int
            Zero-based epoch index used in the diagnostic message.
        logs : dict
            Keras metrics mapping. Missing loss or val_loss keys are ignored.
        """
        train_loss = logs.get('loss')
        val_loss = logs.get('val_loss')
        if train_loss is not None and train_loss < 0:
            print(f"\nStopping training early at epoch {epoch + 1} as training loss has gone below zero.")
            self.model.stop_training = True
        elif val_loss is not None and val_loss < 0:
            print(f"\nStopping training early at epoch {epoch + 1} as validation loss has gone below zero.")
            self.model.stop_training = True

# Function to create the VAE model
def create_vae_model(input_dim, num_hidden_layers_encoder, num_hidden_layers_decoder, encoding_dimensions,
                     decoding_dimensions, activation, batch_size, epochs,
                     learning_rate, latent_dim):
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
        tf.keras.layers.Dense(input_dim, activation=None),
    ])

    vae = VAE(encoder=encoder, decoder=decoder)
    loss_function = vae_loss(vae.encoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss=loss_function)

    return vae

def save_model(model: tf.keras.Model, snp_data_loc: str,  override: bool = True):
    """Save model_cc_com_qt/<RAW stem>.keras, overwriting by default.

    With override=False an existing checkpoint raises FileExistsError.
    Only the RAW basename determines the filename.
    """
    directory = f"{os.getcwd()}/model_cc_com_qt"
    filename = f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}.keras"
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    print(f"Saving model to filepath: {filepath}")
    if os.path.exists(filepath) and not override:
        raise FileExistsError(f"The file {filename} already exists. Set override=True to overwrite.")
    model.save(filepath)

def load_model(snp_data_loc):
    """Return the trusted model_cc_com_qt/<RAW stem>.keras fit or None.

    The input path supplies only the filename stem. Deserialization uses
    safe_mode=False. A load error propagates to the caller, which can
    start a fresh fit and overwrite the checkpoint.
    """
    directory = f"{os.getcwd()}/model_cc_com_qt"
    filename = f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}.keras"
    filepath = os.path.join(directory, filename)
    if os.path.exists(filepath):
        return keras.models.load_model(filepath, custom_objects={"VAE": VAE, "vae_loss": vae_loss},safe_mode=False)
    else:
        return None

# Objective function for VAE
def objective(params):
    """Score one VAE trial using the lowest validation loss.

    Parameters
    ----------
    params : dict
        Decoded Hyperopt choices for create_vae_model, including epochs
        and batch_size. The feature count comes from X_train.

    Returns
    -------
    dict
        Hyperopt loss and status. Keras reserves the last quarter of
        X_train for validation before shuffling the training rows.
    """
    model = create_vae_model(input_dim=X_train.shape[1], **params)
    history = model.fit(X_train, X_train, epochs=params['epochs'], batch_size=params['batch_size'],
                        validation_split=0.25,
                        callbacks=[
                            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                            CustomEarlyStopping()  # Custom early stopping to prevent train loss from going below zero
                        ],
                        verbose=1)

    # Return the minimum validation loss instead of the training loss
    val_loss = min(history.history['val_loss'])
    return {'loss': val_loss, 'status': STATUS_OK}


# Define the search space for VAE hyperparameters
vae_space = {
    'num_hidden_layers_encoder': hp.choice('num_hidden_layers_encoder', range(1, 17)),
    'num_hidden_layers_decoder': hp.choice('num_hidden_layers_decoder', range(1, 17)),
    'encoding_dimensions': hp.choice('encoding_dimensions', [128, 256, 512]),
    'decoding_dimensions': hp.choice('decoding_dimensions', [128, 256, 512]),
    'activation': hp.choice('activation', ['relu', 'sigmoid']),
    'learning_rate': hp.choice('learning_rate', [0.000001, 0.00001, 0.0001, 0.001]),
    'epochs': hp.choice('epochs', [50, 100, 150]),
    'batch_size': hp.choice('batch_size', [16, 32, 64, 128]),
    'latent_dim': hp.choice('latent_dim', [4, 8, 16, 32, 64, 128, 512, 1024, int(X_train.shape[1] * 0.01),
                                           int(X_train.shape[1] * 0.05), int(X_train.shape[1] * 0.1),
                                           int(X_train.shape[1] * 0.5)])
}

# A missing or unreadable checkpoint triggers a new fit. The save below
# can replace an existing checkpoint after a failed load.
try:
    best_vae_model = load_model(snp_data_loc)
except Exception as e:
    print(f"Error loading VAE model: {e}")
    best_vae_model = None


if not best_vae_model:  # Hyperparameter optimization for VAE
    best_vae = fmin(fn=objective, space=vae_space, algo=tpe.suggest, max_evals=10)

    # Extract the best hyperparameters for VAE
    best_vae_hyperparameters = space_eval(vae_space, best_vae)
    print(f"Best hyperparameters for VAE ({snp_file_name}):", best_vae_hyperparameters)

    # Create and compile the best VAE model using the best hyperparameters
    best_vae_model = create_vae_model(input_dim=X_train.shape[1], **best_vae_hyperparameters)

    # Reserve a quarter of X_train for validation. X_test stays separate.
    best_vae_history = best_vae_model.fit(X_train, X_train, epochs=best_vae_hyperparameters['epochs'],
                                          batch_size=best_vae_hyperparameters['batch_size'],
                                          validation_split=0.25)

    save_model(best_vae_model, snp_data_loc)
# Calculate and save MSE and R2 scores for the VAE
best_model = best_vae_model
# Reconstruct input data using the trained VAE

reconstructed_data_test = best_model.predict(X_test)
reconstructed_full_data = best_model.predict(snp_data)

# Calculate MSE
mse_test = utils.compute_rmse(X_test, reconstructed_data_test)**2
mse_whole = utils.compute_rmse(snp_data, reconstructed_full_data)**2
utils.save_mse_values(snp_data_loc, mse_test, mse_whole, hopt=hopt)


# Calculate R²
r2_test = np.mean(utils.evaluate_r2(X_test, reconstructed_data_test))
r2_whole = np.mean(utils.evaluate_r2(snp_data, reconstructed_full_data))
utils.save_r2_scores(snp_data_loc, r2_test, r2_whole, hopt=hopt)


print("MSE (Whole):", mse_whole)
print("R² (Whole):", r2_whole)

# Summarize reconstruction across folds with one fixed VAE.
avg_mse_test, avg_r2_test = utils.cross_validate_vae(snp_data, best_model)

# Save cross-validation metrics
utils.save_mse_values_cv(snp_data_loc, avg_mse_test, hopt=hopt)
utils.save_r2_scores_cv(snp_data_loc, avg_r2_test, hopt=hopt)

# Use the encoder's mean vector for classification, without sampling noise.
encoder = best_vae_model.encoder
z_mean_full, _ = tf.split(encoder.predict(snp_data), num_or_size_splits=2, axis=1)
print(_,z_mean_full)
z_mean_train, _ = tf.split(encoder.predict(X_train), num_or_size_splits=2, axis=1)
z_mean_test, _ = tf.split(encoder.predict(X_test), num_or_size_splits=2, axis=1)

# Scale latent space
scaler = StandardScaler().fit(z_mean_train)
z_mean_train = scaler.transform(z_mean_train)
z_mean_test = scaler.transform(z_mean_test)
z_mean_full = scaler.transform(z_mean_full)  # Classifier CV below uses z_mean_train only.

# Class weights calculation
class_weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = {i: class_weights[i] for i in range(len(class_weights))}

# Define additional classifiers
def create_logistic_regression_model(C, penalty, class_weight=None):
    """Build an unfitted liblinear classifier for standardized latent means.

    Parameters
    ----------
    C : float
        Positive inverse regularization strength.
    penalty : str
        Regularizer selected from l1 and l2.
    class_weight : dict, optional
        Ignored. The constructor uses class_weights_dict from y_train.

    Returns
    -------
    LogisticRegression
        Binary estimator with a 1,000-iteration limit.
    """
    return LogisticRegression(C=C, penalty=penalty, solver='liblinear', max_iter=1000,class_weight=class_weights_dict)

def create_random_forest_model(n_estimators, max_depth, class_weight=None):
    """Build a binary random forest for the latent features.

    Parameters
    ----------
    n_estimators, max_depth : int
        Number of trees and maximum depth per tree.
    class_weight : dict, optional
        Ignored. The constructor uses class_weights_dict from y_train.

    Returns
    -------
    RandomForestClassifier
        Unfitted estimator with random_state=42.
    """
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42,class_weight=class_weights_dict)

def create_xgboost_model(learning_rate, n_estimators, max_depth, class_weight=None):
    """Build a binary gradient boosting estimator for latent features.

    Parameters
    ----------
    learning_rate : float
        Shrinkage applied at each boosting step.
    n_estimators, max_depth : int
        Number of boosting rounds and maximum tree depth.
    class_weight : dict, optional
        Ignored. The global class weight mapping is passed through.

    Returns
    -------
    XGBClassifier
        Unfitted estimator. The caller sets scale_pos_weight to the
        control-to-case count ratio from y_train before fitting.
    """
    return XGBClassifier(learning_rate=learning_rate, n_estimators=n_estimators, max_depth=max_depth,
                         use_label_encoder=False, eval_metric='logloss',class_weight=class_weights_dict)

def create_tf_classifier_model(input_dim, classifier_hidden_dim, activation, learning_rate, batch_size, epochs):
    """Compile a binary neural classifier on standardized posterior means.

    Parameters
    ----------
    input_dim, classifier_hidden_dim : int
        Latent width and width of each of the two hidden layers.
    activation : str
        Hidden-layer activation.
    learning_rate : float
        Adam step size.
    batch_size, epochs : int
        Fit settings supplied by the search and used by the caller.

    Returns
    -------
    tf.keras.Sequential
        Maps (batch, input_dim) features to (batch, 1) probabilities.
        Training minimizes binary cross-entropy.
    """
    classifier = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(input_dim,)),
        tf.keras.layers.Dense(classifier_hidden_dim, activation=activation),
        tf.keras.layers.Dense(classifier_hidden_dim, activation=activation),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    classifier.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                       loss='binary_crossentropy', metrics=['accuracy'])
    return classifier

# Hyperparameter spaces
classifier_space = {
    'tf_classifier': {
        'classifier_hidden_dim': hp.choice('classifier_hidden_dim', [128, 256, 512]),
        'activation': hp.choice('activation', ['relu', 'sigmoid']),
        'learning_rate': hp.choice('learning_rate', [0.00001, 0.0001, 0.001]),
        'epochs': hp.choice('epochs', [50, 100, 150]),
        'batch_size': hp.choice('batch_size', [16, 32, 64, 128])
    },
    'logistic_regression': {
        'C': hp.uniform('C', 0.01, 10.0),
        'penalty': hp.choice('penalty', ['l1', 'l2'])
    },
    'random_forest': {
        'n_estimators': hp.choice('n_estimators', [50, 100, 200]),
        'max_depth': hp.choice('max_depth', [5, 10, 15, 20,25,50])
    },
    'xgboost': {
        'learning_rate': hp.choice('learning_rate', [0.01, 0.05, 0.1, 0.2]),
        'n_estimators': hp.choice('n_estimators', [50, 100, 200]),
        'max_depth': hp.choice('max_depth', [3, 5, 7, 9])
    }
}




# Objective function for hyperparameter optimization
def objective_classifier(params, model_type):
    """Evaluate a classifier on an inner split of the training features.

    Parameters
    ----------
    params : dict
        Decoded settings from classifier_space for the chosen model.
    model_type : str
        tf_classifier, logistic_regression, random_forest or xgboost.

    Returns
    -------
    dict
        Hyperopt loss and status. Keras minimizes the lowest validation
        cross-entropy on the final 20% of training rows. Other estimators
        minimize one minus accuracy on a stratified 20% split (seed 77).

    Notes
    -----
    The VAE, latent scaling and class weights are fixed before this split.
    The outer test rows do not participate in this objective.
    """
    if model_type == 'tf_classifier':
        # Keras can rely on its own validation_split argument
        model = create_tf_classifier_model(input_dim=z_mean_train.shape[1],
                                           **params)
        hist = model.fit(
            z_mean_train, y_train,
            epochs=params['epochs'],
            batch_size=params['batch_size'],
            validation_split=0.20,            # inner-loop validation
            class_weight=class_weights_dict,
            verbose=0
        )
        val_loss = np.min(hist.history['val_loss'])
    else:
        # --- make an inner train/val split so we never peek at x_test ---
        X_tr, X_val, y_tr, y_val = train_test_split(
            z_mean_train, y_train,
            test_size=0.20, stratify=y_train, random_state=77)

        if model_type == 'logistic_regression':
            model = create_logistic_regression_model(**params)
        elif model_type == 'random_forest':
            model = create_random_forest_model(**params)
        elif model_type == 'xgboost':
            model = create_xgboost_model(**params)
            scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
            model.set_params(scale_pos_weight=scale_pos_weight)

        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        val_loss = 1.0 - accuracy_score(y_val, preds)   # minimise 1-accuracy

    return {'loss': val_loss, 'status': STATUS_OK}

# Usage
for model_type, space in classifier_space.items():
    best_classifier = fmin(fn=lambda params: objective_classifier(params, model_type), space=space, algo=tpe.suggest, max_evals=20)
    best_hyperparameters = space_eval(space, best_classifier)
    print(f"Best hyperparameters for {model_type} ({snp_file_name}): {best_hyperparameters}")

    # Train and evaluate the model with the best hyperparameters
    if model_type == 'tf_classifier':
        best_model = create_tf_classifier_model(input_dim=z_mean_train.shape[1], **best_hyperparameters)
        best_model.fit(
            z_mean_train, y_train, epochs=best_hyperparameters['epochs'], validation_split=0.25,
            batch_size=best_hyperparameters['batch_size'], class_weight=class_weights_dict,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)], verbose=1
        )
    elif model_type == 'logistic_regression':
        best_model = create_logistic_regression_model(**best_hyperparameters)
        best_model.fit(z_mean_train, y_train )
    elif model_type == 'random_forest':
        best_model = create_random_forest_model(**best_hyperparameters)
        best_model.fit(z_mean_train, y_train)
    elif model_type == 'xgboost':
        best_model = create_xgboost_model(**best_hyperparameters)
        scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
        best_model.set_params(scale_pos_weight=scale_pos_weight)
        best_model.fit(z_mean_train, y_train)

    # Evaluate classifier on an independent test set
    phenotype_predictions_test = best_model.predict(z_mean_test)
    if model_type == 'tf_classifier':
        phenotype_predictions_test = (phenotype_predictions_test > 0.5).astype(int)
    else:
        phenotype_predictions_test = best_model.predict_proba(z_mean_test)[:, 1]
        phenotype_predictions_test = (phenotype_predictions_test > 0.5).astype(int)

    ind_test_accuracy = accuracy_score(y_test, phenotype_predictions_test)
    # This held-out AUC uses labels thresholded at 0.5. The fold helper
    # uses continuous scores, so the two AUCs use different inputs.
    ind_test_auc = roc_auc_score(y_test, phenotype_predictions_test)


    print(f"Independent Test Accuracy for {model_type} ({snp_file_name}): {ind_test_accuracy}")
    print(f"Independent Test AUC for {model_type} ({snp_file_name}): {ind_test_auc}")


    # Cross-validation for each classifier
    avg_accuracy_val, avg_auc_val = cross_validate_classifier( z_mean_train, y_train, best_model)

    # Save classifier metrics,
    save_classifier_metrics(snp_data_loc, avg_accuracy_val, avg_auc_val,ind_test_accuracy,ind_test_auc
                            ,hopt=f"{hopt}/{model_type}")

    print(
        f"Cross-Validation Accuracy for {model_type} ({snp_file_name}) : {avg_accuracy_val}")
    print(f"Cross-Validation AUC for {model_type} ({snp_file_name} : {avg_auc_val}")
