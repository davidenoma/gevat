"""Train a joint reconstruction and binary prediction model on a PLINK RAW file.

Run with --help for the classification options. This experiment uses
phenotype labels during training and has its own loss coefficients.
For the E and D association scores use gevat_main.py.
"""

import os
import argparse

# ============================================================================
# CRITICAL: Disable XLA JIT compilation BEFORE importing TensorFlow
# This prevents "Can not combine dim orders" errors on GPU
# ============================================================================
os.environ['TF_XLA_FLAGS'] = '--tf_xla_auto_jit=0 --tf_xla_enable_xla_devices=false'
os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0 --xla_gpu_strict_conv_algorithm_picker=false'
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['TF_CUDNN_USE_AUTOTUNE'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# Disable oneDNN optimizations before TensorFlow initializes.
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import json
import matplotlib.pyplot as plt
from hyperopt import fmin, hp, tpe, Trials, STATUS_OK, space_eval
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                            average_precision_score, balanced_accuracy_score,
                            precision_score, recall_score, confusion_matrix)

# Disable XLA JIT compilation at TensorFlow level
try:
    tf.config.optimizer.set_jit(False)
    tf.config.optimizer.set_experimental_options({
        'disable_meta_optimizer': True,
        'disable_model_pruning': True
    })
except:
    pass

# Set up GPU memory growth
physical_devices = tf.config.list_physical_devices('GPU')
print("Num GPUs Available: ", len(physical_devices))
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)


# ============================================================================
# Custom Callbacks
# ============================================================================

class NanStopper(tf.keras.callbacks.Callback):
    """Request early termination on Python float NaNs in the Keras epoch logs.

    The callback sets the stop flag at epoch end. It does not restore weights.
    """
    def on_epoch_end(self, epoch, logs=None):
        """Stop training if a numeric epoch metric is NaN.

        Keras supplies a zero-based epoch index and an optional logs dict.
        The callback prints the offending logs and sets model.stop_training.
        """
        if logs is None:
            logs = {}

        # Check if any metric is NaN
        if any(np.isnan(v) if isinstance(v, (int, float)) else False for v in logs.values()):
            print(f"\n🛑 NaN detected in epoch {epoch + 1}")
            print(f"   Metrics: {logs}")
            print("   Stopping training immediately...")
            self.model.stop_training = True


# ============================================================================
# Joint VAE + Classifier
# ============================================================================

@keras.saving.register_keras_serializable(package="Custom", name="JointVAEClassifier")
class JointVAEClassifier(tf.keras.Model):
    """Share a sampled latent vector across two prediction heads.

    The encoder estimates a diagonal Gaussian per individual. The decoder
    reconstructs standardized SNPs and the classifier estimates case
    probability. JointTrainer combines their losses during fitting.
    """
    def __init__(self, encoder, decoder, classifier_head, alpha=1.0, beta=1.0, **kwargs):
        """Attach the three Keras networks and record objective settings.

        Parameters
        ----------
        encoder : tf.keras.Model
            Maps M standardized genotypes to 2d Gaussian parameters.
        decoder : tf.keras.Model
            Maps d latent coordinates to M linear predictions.
        classifier_head : tf.keras.Model
            Maps the same d coordinates to one sigmoid probability.
        alpha, beta : float
            Reconstruction and KL coefficients retained for serialization.
        **kwargs
            Additional Keras model options.
        """
        super(JointVAEClassifier, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.classifier_head = classifier_head
        self.alpha = alpha
        self.beta = beta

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

    def encode(self, x, training=False):
        """Return the posterior mean and log variance for a (B, M) batch.

        Each tensor has shape (B, d). The training flag controls dropout and
        batch normalization in the encoder.
        """
        encoder_output = self.encoder(x, training=training)
        z_mean, z_log_var = tf.split(encoder_output, num_or_size_splits=2, axis=1)
        return z_mean, z_log_var

    def decode(self, z, training=False):
        """Map (B, d) latent draws to (B, M) standardized dosage predictions.

        The training flag controls decoder dropout and batch normalization.
        """
        return self.decoder(z, training=training)

    def classify(self, z, training=False):
        """Map (B, d) latent draws to (B, 1) sigmoid case probabilities.

        The training flag controls dropout and batch normalization.
        """
        return self.classifier_head(z, training=training)

    def call(self, inputs, training=False):
        """Use the same latent draw for reconstruction and classification.

        Parameters
        ----------
        inputs : tf.Tensor
            Standardized genotype matrix of shape (B, M).
        training : bool
            Enables training behavior in all three networks. Gaussian
            sampling occurs in both training and evaluation.

        Returns
        -------
        tuple of tf.Tensor
            Reconstructed dosages (B, M), case probabilities (B, 1),
            posterior means (B, d) and log variances (B, d), in order.
        """
        # Encode
        z_mean, z_log_var = self.encode(inputs, training=training)

        # Reparameterize
        z = self.reparameterize(z_mean, z_log_var)

        # Decode
        reconstructed = self.decode(z, training=training)

        # Classify
        y_pred = self.classify(z, training=training)

        return reconstructed, y_pred, z_mean, z_log_var

    def get_config(self):
        """Return a dict describing the three networks and alpha and beta.

        The classification weight gamma belongs to the trainer wrapper.
        """
        config = super(JointVAEClassifier, self).get_config()
        config.update({
            'encoder': keras.saving.serialize_keras_object(self.encoder),
            'decoder': keras.saving.serialize_keras_object(self.decoder),
            'classifier_head': keras.saving.serialize_keras_object(self.classifier_head),
            'alpha': self.alpha,
            'beta': self.beta,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """Rebuild the joint network from a serialized Keras config dict.

        Consumes the three network entries and the two loss coefficients.
        Missing alpha or beta values default to 1.0. Keras loads weights
        separately from the network configuration.
        """
        encoder = keras.saving.deserialize_keras_object(config.pop('encoder'))
        decoder = keras.saving.deserialize_keras_object(config.pop('decoder'))
        classifier_head = keras.saving.deserialize_keras_object(config.pop('classifier_head'))
        alpha = config.pop('alpha', 1.0)
        beta = config.pop('beta', 1.0)
        return cls(encoder=encoder, decoder=decoder, classifier_head=classifier_head,
                  alpha=alpha, beta=beta)


def create_joint_vae_classifier(input_dim, latent_dim, num_hidden_layers_encoder,
                                num_hidden_layers_decoder, encoding_dimensions,
                                decoding_dimensions, classifier_hidden_dims,
                                activation, learning_rate, alpha=1.0, beta=1.0, gamma=1.0):
    """Build a joint reconstruction and case prediction model.

    Parameters
    ----------
    input_dim, latent_dim : int
        Number of SNPs M and latent coordinates d.
    num_hidden_layers_encoder, num_hidden_layers_decoder : int
        Number of dense hidden blocks on each side of the latent code.
    encoding_dimensions, decoding_dimensions : int
        Units per encoder and decoder hidden layer, respectively.
    classifier_hidden_dims : sequence of int
        Widths of successive hidden layers in the prediction head.
    activation : str
        Keras activation for hidden layers.
    learning_rate : float
        Adam step size.
    alpha, beta, gamma : float
        Weights on reconstruction MSE, Gaussian KL divergence and
        binary cross-entropy. Training ramps the KL weight up to beta.

    Returns
    -------
    JointTrainer
        Compiled Keras wrapper. Pass standardized (N, M) genotypes and
        N binary labels to fit. Its joint_model attribute exposes the
        encoder, linear decoder and sigmoid classifier.
    """

    # Shared encoder with BatchNormalization
    encoder_input = tf.keras.layers.Input(shape=(input_dim,))
    x = encoder_input
    for i in range(num_hidden_layers_encoder):
        x = tf.keras.layers.Dense(encoding_dimensions, activation=activation)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.2)(x)

    # Split into mean and log_var with proper initialization
    z_mean = tf.keras.layers.Dense(latent_dim, name='z_mean',
                                    kernel_initializer='glorot_uniform')(x)
    z_log_var = tf.keras.layers.Dense(latent_dim, name='z_log_var',
                                       kernel_initializer='glorot_uniform',
                                       bias_initializer=tf.keras.initializers.Constant(-2.0))(x)

    encoder_output = tf.keras.layers.Concatenate()([z_mean, z_log_var])
    encoder = tf.keras.Model(encoder_input, encoder_output, name="shared_encoder")

    # Decoder with BatchNormalization (linear output for StandardScaler data)
    decoder_input = tf.keras.layers.Input(shape=(latent_dim,))
    x = decoder_input
    for i in range(num_hidden_layers_decoder):
        x = tf.keras.layers.Dense(decoding_dimensions, activation=activation)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.2)(x)
    decoder_output = tf.keras.layers.Dense(input_dim, activation='linear')(x)
    decoder = tf.keras.Model(decoder_input, decoder_output, name="decoder")

    # Classification head
    classifier_layers = [tf.keras.layers.Input(shape=(latent_dim,))]
    for dim in classifier_hidden_dims:
        classifier_layers.extend([
            tf.keras.layers.Dense(dim, activation=activation),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3)
        ])
    classifier_layers.append(tf.keras.layers.Dense(1, activation='sigmoid'))

    classifier_head = tf.keras.Sequential(classifier_layers, name="classifier_head")

    # Create joint model
    joint_model = JointVAEClassifier(
        encoder=encoder,
        decoder=decoder,
        classifier_head=classifier_head,
        alpha=alpha,
        beta=beta
    )

    # Custom training step with KL annealing
    class JointTrainer(tf.keras.Model):
        """Fit a shared latent representation with three weighted losses.

        The wrapper maintains a batch counter for KL warmup. Each training
        step updates the underlying network once. Evaluation uses full beta.
        """
        def __init__(self, joint_model, alpha, beta, gamma):
            """Attach the JointVAEClassifier and initialize its batch counter.

            The scalar weights alpha, beta and gamma apply to MSE, KL and
            classification loss, respectively.
            """
            super().__init__()
            self.joint_model = joint_model
            self.alpha = alpha
            self.beta = beta
            self.gamma = gamma
            self._train_counter = tf.Variable(0, trainable=False, dtype=tf.int64)
            self._kl_warmup_steps = 1000  # Warmup steps for KL annealing

        def call(self, inputs):
            """Forward (B, M) genotypes to the joint model with its default mode.

            Return the reconstruction, case probabilities and both posterior
            parameter tensors in JointVAEClassifier.call order.
            """
            return self.joint_model(inputs)

        def _get_kl_weight(self):
            """Return beta times the fraction of the first 1,000 batches completed.

            The scalar tensor reaches beta at step 1,000 and remains there.
            """
            progress = tf.cast(self._train_counter, tf.float32) / tf.cast(self._kl_warmup_steps, tf.float32)
            return tf.minimum(progress, 1.0) * self.beta

        def train_step(self, data):
            """Update the joint network on one labeled minibatch.

            Parameters
            ----------
            data : tuple of tf.Tensor
                Standardized dosages (B, M) and binary labels reshaped to (B, 1).

            Returns
            -------
            dict
                Scalar tensors for total loss, MSE, KL, binary cross-entropy
                and accuracy at a probability threshold strictly above 0.5.

            Notes
            -----
            The counter advances before weighting KL. Posterior parameters
            are clipped to [-10, 10] for the KL calculation after sampling.
            KL is capped at 100 and gradients are clipped to global norm 1.
            """
            x, y = data
            self._train_counter.assign_add(1)
            kl_weight = self._get_kl_weight()

            with tf.GradientTape() as tape:
                reconstructed, y_pred, z_mean, z_log_var = self.joint_model(x, training=True)

                # Clip z_log_var and z_mean to prevent numerical issues
                z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)
                z_mean = tf.clip_by_value(z_mean, -10.0, 10.0)

                # Reconstruction loss - MSE for StandardScaler normalized data
                reconstruction_loss = tf.reduce_mean(tf.square(x - reconstructed))

                # KL divergence - with annealing and capping
                kl_loss = -0.5 * tf.reduce_mean(
                    1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
                )
                kl_loss = tf.clip_by_value(kl_loss, 0.0, 100.0)

                # Classification loss
                y_reshaped = tf.reshape(tf.cast(y, tf.float32), [-1, 1])
                classification_loss = tf.reduce_mean(
                    tf.keras.losses.binary_crossentropy(y_reshaped, tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7))
                )

                # Total loss with KL annealing
                total_loss = (self.alpha * reconstruction_loss +
                            kl_weight * kl_loss +
                            self.gamma * classification_loss)

                # Clip loss to prevent explosion
                total_loss = tf.clip_by_value(total_loss, -1e6, 1e6)

            # Compute gradients
            trainable_vars = self.joint_model.trainable_variables
            gradients = tape.gradient(total_loss, trainable_vars)

            # Filter out None gradients and clip
            gradients = [g if g is not None else tf.zeros_like(v)
                        for g, v in zip(gradients, trainable_vars)]
            clipped_gradients, _ = tf.clip_by_global_norm(gradients, clip_norm=1.0)
            self.optimizer.apply_gradients(zip(clipped_gradients, trainable_vars))

            # Compute accuracy
            y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
            y_reshaped_float = tf.cast(y_reshaped, tf.float32)
            accuracy = tf.reduce_mean(
                tf.cast(tf.equal(y_pred_binary, y_reshaped_float), tf.float32)
            )

            return {
                'loss': total_loss,
                'reconstruction_loss': reconstruction_loss,
                'kl_loss': kl_loss,
                'classification_loss': classification_loss,
                'accuracy': accuracy
            }

        def test_step(self, data):
            """Evaluate a labeled minibatch without updating weights or the counter.

            Parameters
            ----------
            data : tuple of tf.Tensor
                Standardized genotypes (B, M) and B binary labels.

            Returns
            -------
            dict
                Batch metrics with the same keys as train_step. Evaluation uses
                full beta even during warmup. Only log variance is clipped before
                the KL calculation. The latent draw remains stochastic.
            """
            x, y = data
            reconstructed, y_pred, z_mean, z_log_var = self.joint_model(x, training=False)

            # Clip for safety
            z_log_var = tf.clip_by_value(z_log_var, -10.0, 10.0)

            # Reconstruction loss - MSE for StandardScaler normalized data
            reconstruction_loss = tf.reduce_mean(tf.square(x - reconstructed))

            kl_loss = -0.5 * tf.reduce_mean(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
            )
            kl_loss = tf.clip_by_value(kl_loss, 0.0, 100.0)

            y_reshaped = tf.reshape(tf.cast(y, tf.float32), [-1, 1])
            classification_loss = tf.reduce_mean(
                tf.keras.losses.binary_crossentropy(y_reshaped, tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7))
            )
            total_loss = (self.alpha * reconstruction_loss +
                        self.beta * kl_loss +
                        self.gamma * classification_loss)

            y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
            y_reshaped_float = tf.cast(y_reshaped, tf.float32)
            accuracy = tf.reduce_mean(
                tf.cast(tf.equal(y_pred_binary, y_reshaped_float), tf.float32)
            )

            return {
                'loss': total_loss,
                'reconstruction_loss': reconstruction_loss,
                'kl_loss': kl_loss,
                'classification_loss': classification_loss,
                'accuracy': accuracy
            }

        def get_config(self):
            """Return the Keras base config and the three scalar loss weights.

            The nested joint_model and current warmup step are absent from
            this dictionary, so it cannot restore a trained wrapper alone.
            """
            config = super().get_config()
            config.update({
                'alpha': self.alpha,
                'beta': self.beta,
                'gamma': self.gamma,
            })
            return config

        @classmethod
        def from_config(cls, config):
            # Note: joint_model must be passed separately when reconstructing
            """Construct a trainer from a dictionary of constructor arguments.

            Supply joint_model, alpha, beta and gamma. Missing or unsupported
            keys raise TypeError. The warmup counter starts at zero.
            """
            return cls(**config)

    trainer = JointTrainer(joint_model, alpha, beta, gamma)
    # Disable jit_compile to prevent XLA "Can not combine dim orders" errors on GPU
    trainer.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        jit_compile=False
    )

    return trainer


# ============================================================================
# Utility Functions
# ============================================================================

def save_learning_curves(history, output_path, model_type):
    """Plot the total loss series in a Keras History object.

    Use model_type as the title label and output_path as the image filename.
    The 600 dpi plot includes validation loss when present. Returns None.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(history.history['loss'], label='Training', linewidth=2)
    if 'val_loss' in history.history:
        ax.plot(history.history['val_loss'], label='Validation', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Total Loss', fontsize=12)
    ax.set_title(f'{model_type} - Training Loss Curve', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Saved learning curves: {output_path}")


def save_model_parameters(params, output_path, model_type):
    """Write the parameter dict as labeled text and as JSON.

    Supply a .txt path string so the JSON file gets a distinct .json name.
    The text header uses model_type. NumPy arrays become lists for JSON.
    """
    with open(output_path, 'w') as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"{model_type} - Model Parameters\n")
        f.write(f"{'=' * 60}\n\n")

        for k, v in params.items():
            f.write(f"  {k}: {v}\n")

    # Also save as JSON
    json_path = output_path.replace('.txt', '.json')
    with open(json_path, 'w') as f:
        # Convert any non-serializable types
        params_serializable = {}
        for k, v in params.items():
            if isinstance(v, (list, tuple)):
                params_serializable[k] = list(v)
            elif isinstance(v, np.ndarray):
                params_serializable[k] = v.tolist()
            else:
                params_serializable[k] = v
        json.dump(params_serializable, f, indent=2)

    print(f"Saved model parameters: {output_path}")


def plot_model_architecture(model, output_path, model_type):
    """Render the joint network to output_path with layer names and shapes.

    Accept a Keras model or a wrapper exposing joint_model. Return True on
    success or print the plotting error and return False. The model_type
    argument is retained for compatibility.
    """
    try:
        # Try to use keras plot_model
        from tensorflow.keras.utils import plot_model

        # Get the underlying model
        if hasattr(model, 'joint_model'):
            underlying_model = model.joint_model
        else:
            underlying_model = model

        plot_model(
            underlying_model,
            to_file=output_path,
            show_shapes=True,
            show_layer_names=True,
            show_layer_activations=True,
            dpi=600
        )
        print(f"Saved model architecture: {output_path}")
        return True
    except ImportError:
        print("Note: Install pydot and graphviz to plot model architecture")
        return False
    except Exception as e:
        print(f"Could not plot model architecture: {e}")
        return False


def evaluate_model_comprehensive(trainer, X_test, y_test, model_type):
    """Measure binary prediction performance on one evaluation set.

    Parameters
    ----------
    trainer : JointTrainer
        Fitted wrapper exposing the joint_model network.
    X_test, y_test : ndarray
        Standardized (N, M) dosages and N binary labels. Include both
        classes for ROC AUC. Inference draws a fresh latent sample.
    model_type : str
        Compatibility label. The network comes from trainer.

    Returns
    -------
    metrics : dict
        Probability-based ROC AUC and average precision (auc_prc),
        classification metrics at probability > 0.5 and class counts.
    probabilities : ndarray
        Case probabilities in input order, shape (N,).
    latent_means : ndarray
        Encoder means of shape (N, d) for the prediction archive.
    """
    # Use joint_model for predictions
    _, y_pred_proba, z_mean, _ = trainer.joint_model(X_test, training=False)

    y_pred_proba = y_pred_proba.numpy().ravel()
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Compute comprehensive metrics
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
        'auc_roc': float(roc_auc_score(y_test, y_pred_proba)),
        'auc_prc': float(average_precision_score(y_test, y_pred_proba)),
        'f1_score': float(f1_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'sensitivity': float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        'true_positives': int(tp),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'n_samples': len(y_test),
        'n_positive': int(sum(y_test)),
        'n_negative': int(len(y_test) - sum(y_test))
    }

    return metrics, y_pred_proba, z_mean.numpy()


def evaluate_model(trainer, X_test, y_test, model_type):
    """Compute the validation scores used by the Hyperopt objective.

    Parameters
    ----------
    trainer : JointTrainer
        Fitted wrapper exposing the joint_model network.
    X_test, y_test : ndarray
        Standardized (N, M) dosages and N binary labels. Include both
        classes for ROC AUC. Inference draws a fresh latent sample.
    model_type : str
        Compatibility label. The network comes from trainer.

    Returns
    -------
    dict
        Accuracy, balanced accuracy and F1 use probability > 0.5.
        ROC AUC and average precision use the continuous scores.
    """
    # Use joint_model for predictions
    _, y_pred_proba, _, _ = trainer.joint_model(X_test, training=False)

    y_pred_proba = y_pred_proba.numpy().ravel()
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Compute metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'auc': roc_auc_score(y_test, y_pred_proba),
        'f1': f1_score(y_test, y_pred),
        'auprc': average_precision_score(y_test, y_pred_proba)
    }

    return metrics


# ============================================================================
# Cross-Validation Functions
# ============================================================================

def run_cross_validation(X, y, model_type, input_dim, params, n_folds=5, epochs=50, batch_size=32):
    """Refit the joint network on stratified folds of the development set.

    Parameters
    ----------
    X, y : ndarray
        (N, M) feature matrix and N binary labels. Each class should have
        at least n_folds examples.
    model_type : str
        Label used in progress messages.
    input_dim : int
        Number M of genotype columns.
    params : dict
        Shared model settings, optionally selected before cross-validation.
    n_folds, epochs, batch_size : int
        Fold count, maximum training epochs per fold and minibatch size.

    Returns
    -------
    cv_results : dict
        Per-fold histories and scores, unweighted means and population
        standard deviations across folds (ddof=0).
    fold_predictions : list of dict
        Zero-based fold numbers with validation labels and probabilities.

    Notes
    -----
    Each fold fits its scaler on its training rows. The validation rows
    guide early stopping and are also scored. The independent test set
    is held out by main before tuning and cross-validation.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_metrics = []
    fold_predictions = []
    fold_histories = []

    print(f"\n{'=' * 60}")
    print(f"Running {n_folds}-Fold Cross-Validation for {model_type.upper()}")
    print(f"{'=' * 60}")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold + 1}/{n_folds} ---")

        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]

        # Scale data using StandardScaler
        scaler = StandardScaler()
        X_train_fold = scaler.fit_transform(X_train_fold)
        X_val_fold = scaler.transform(X_val_fold)

        # Create model (only joint supported)
        model = create_joint_vae_classifier(
            input_dim=input_dim,
            latent_dim=params.get('latent_dim', 128),
            num_hidden_layers_encoder=params.get('num_hidden_layers_encoder', 2),
            num_hidden_layers_decoder=params.get('num_hidden_layers_decoder', 2),
            encoding_dimensions=params.get('encoding_dimensions', 256),
            decoding_dimensions=params.get('decoding_dimensions', 256),
            classifier_hidden_dims=params.get('classifier_hidden_dims', [128, 64]),
            activation=params.get('activation', 'relu'),
            learning_rate=params.get('learning_rate', 0.001),
            alpha=params.get('alpha', 1.0),
            beta=params.get('beta', 0.1),
            gamma=params.get('gamma', 1.0)
        )

        # Train
        history = model.fit(
            X_train_fold, y_train_fold,
            validation_data=(X_val_fold, y_val_fold),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss', patience=10,
                    restore_best_weights=True, min_delta=1e-4, verbose=0
                ),
                NanStopper()
            ],
            verbose=0
        )

        # Save fold history (for aggregated CV results, not individual plots)
        fold_histories.append(history.history)


        # Evaluate
        metrics, y_pred_proba, _ = evaluate_model_comprehensive(model, X_val_fold, y_val_fold, model_type)
        fold_metrics.append(metrics)
        fold_predictions.append({
            'y_true': y_val_fold,
            'y_pred_proba': y_pred_proba,
            'fold': fold
        })

        print(f"  Fold {fold + 1} - Accuracy: {metrics['accuracy']:.4f}, "
              f"AUC: {metrics['auc_roc']:.4f}, F1: {metrics['f1_score']:.4f}")

        # Clear memory
        tf.keras.backend.clear_session()

    # Aggregate metrics
    cv_results = {}
    metric_names = fold_metrics[0].keys()

    for metric in metric_names:
        if isinstance(fold_metrics[0][metric], (int, float)):
            values = [fm[metric] for fm in fold_metrics]
            cv_results[f'{metric}_mean'] = float(np.mean(values))
            cv_results[f'{metric}_std'] = float(np.std(values))

    cv_results['n_folds'] = n_folds
    cv_results['fold_metrics'] = fold_metrics
    cv_results['fold_histories'] = fold_histories

    print(f"\n--- Cross-Validation Summary ---")
    print(f"  Accuracy:     {cv_results['accuracy_mean']:.4f} ± {cv_results['accuracy_std']:.4f}")
    print(f"  Balanced Acc: {cv_results['balanced_accuracy_mean']:.4f} ± {cv_results['balanced_accuracy_std']:.4f}")
    print(f"  AUC-ROC:      {cv_results['auc_roc_mean']:.4f} ± {cv_results['auc_roc_std']:.4f}")
    print(f"  F1 Score:     {cv_results['f1_score_mean']:.4f} ± {cv_results['f1_score_std']:.4f}")
    print(f"  AUC-PRC:      {cv_results['auc_prc_mean']:.4f} ± {cv_results['auc_prc_std']:.4f}")

    return cv_results, fold_predictions


# ============================================================================
# Hyperparameter Optimization
# ============================================================================

def run_hyperparameter_optimization(X_train, y_train, X_val, y_val, model_type, input_dim,
                                     max_evals=20, epochs=50, batch_size=32):
    """Select joint model settings by validation ROC AUC.

    Parameters
    ----------
    X_train, X_val : ndarray
        Training and validation matrices with the same M features.
    y_train, y_val : ndarray
        Corresponding binary label vectors. Validation needs both classes.
    model_type : str
        Label for the search log.
    input_dim : int
        Feature count M.
    max_evals, epochs, batch_size : int
        Trial budget, maximum epochs per trial and minibatch size.

    Returns
    -------
    best_params : dict
        Decoded choices from Hyperopt's TPE search.
    trials : hyperopt.Trials
        Trial history. Check for successful negative-AUC evaluations
        before interpreting a selected configuration.
    """
    print(f"\n{'=' * 60}")
    print(f"Running Hyperparameter Optimization for {model_type.upper()}")
    print(f"{'=' * 60}")

    # Define search space
    space = {
        'latent_dim': hp.choice('latent_dim', [32, 64, 128, 256]),
        'encoding_dimensions': hp.choice('encoding_dimensions', [128, 256, 512]),
        'decoding_dimensions': hp.choice('decoding_dimensions', [128, 256, 512]),
        'learning_rate': hp.loguniform('learning_rate', np.log(1e-4), np.log(1e-2)),
        'alpha': hp.uniform('alpha', 0.5, 2.0),
        'beta': hp.uniform('beta', 0.01, 1.0),  # Reduced range to prevent KL explosion
        'gamma': hp.uniform('gamma', 0.5, 2.0),
        'num_hidden_layers_encoder': hp.choice('num_hidden_layers_encoder', [1, 2]),  # Reduced to prevent XLA issues
        'num_hidden_layers_decoder': hp.choice('num_hidden_layers_decoder', [1, 2]),  # Reduced to prevent XLA issues
    }

    def objective(params):
        """Return a Hyperopt result for one decoded parameter dictionary.

        Early stopping tracks validation loss. The search minimizes negative
        validation ROC AUC. XLA or dimension-order errors allow one retry.
        On failure the result has loss 1.0 and STATUS_OK with no metrics.
        """
        max_retries = 2

        for attempt in range(max_retries):
            try:
                # Clear GPU memory before each trial
                tf.keras.backend.clear_session()
                import gc
                gc.collect()

                # Create joint model for hyperopt
                model = create_joint_vae_classifier(
                    input_dim=input_dim,
                    latent_dim=params['latent_dim'],
                    num_hidden_layers_encoder=params['num_hidden_layers_encoder'],
                    num_hidden_layers_decoder=params['num_hidden_layers_decoder'],
                    encoding_dimensions=params['encoding_dimensions'],
                    decoding_dimensions=params['decoding_dimensions'],
                    classifier_hidden_dims=[128, 64],
                    activation='relu',
                    learning_rate=params['learning_rate'],
                    alpha=params['alpha'],
                    beta=params['beta'],
                    gamma=params['gamma']
                )

                # Train with run_eagerly=True to avoid XLA graph compilation issues
                # This is slower but more stable
                model.compile(
                    optimizer=model.optimizer,
                    run_eagerly=True  # Disable graph compilation
                )

                # Train
                model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=epochs,
                    batch_size=batch_size,
                    callbacks=[
                        tf.keras.callbacks.EarlyStopping(
                            monitor='val_loss', patience=5,
                            restore_best_weights=True, verbose=0
                        ),
                        NanStopper()
                    ],
                    verbose=0
                )

                # Evaluate
                metrics = evaluate_model(model, X_val, y_val, model_type)

                # Use negative AUC as loss (we want to maximize AUC)
                loss = -metrics['auc']

                # Cleanup
                del model
                tf.keras.backend.clear_session()
                gc.collect()

                return {'loss': loss, 'status': STATUS_OK, 'metrics': metrics}

            except Exception as e:
                error_msg = str(e)
                print(f"Trial attempt {attempt + 1}/{max_retries} failed: {error_msg[:200]}")

                # Clean up on failure
                tf.keras.backend.clear_session()
                import gc
                gc.collect()

                # If this is an XLA/dim order error, try again
                if "dim order" in error_msg.lower() or "xla" in error_msg.lower():
                    if attempt < max_retries - 1:
                        print("  Retrying with different random seed...")
                        continue

                # For other errors or max retries reached, return failure
                return {'loss': 1.0, 'status': STATUS_OK}

        return {'loss': 1.0, 'status': STATUS_OK}

    trials = Trials()
    best = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=trials,
        verbose=True
    )

    # Convert best params from indices to actual values
    best_params = space_eval(space, best)

    print(f"\nBest Hyperparameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    return best_params, trials


def save_cv_results(cv_results, output_path, model_type, params=None):
    """Write a text summary of the dictionary from run_cross_validation.

    The output_path file includes the model_type label, optional parameter
    mapping, fold means, standard deviations and individual fold metrics.
    Predictions and training histories are excluded from this report.
    """
    with open(output_path, 'w') as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"{model_type} - Cross-Validation Results\n")
        f.write(f"{'=' * 60}\n\n")
        f.write(f"Number of folds: {cv_results['n_folds']}\n\n")

        # Write model parameters if provided
        if params:
            f.write("Model Parameters:\n")
            f.write("-" * 40 + "\n")
            for k, v in params.items():
                f.write(f"  {k}: {v}\n")
            f.write("\n")

        f.write("Aggregated Metrics (Mean ± Std):\n")
        f.write("-" * 40 + "\n")

        metric_names = ['accuracy', 'balanced_accuracy', 'auc_roc', 'auc_prc',
                       'f1_score', 'precision', 'recall', 'sensitivity', 'specificity']

        for metric in metric_names:
            mean_key = f'{metric}_mean'
            std_key = f'{metric}_std'
            if mean_key in cv_results:
                f.write(f"  {metric:20s}: {cv_results[mean_key]:.4f} ± {cv_results[std_key]:.4f}\n")

        f.write("\n" + "-" * 40 + "\n")
        f.write("Per-Fold Metrics:\n")
        f.write("-" * 40 + "\n")

        for i, fold_metric in enumerate(cv_results.get('fold_metrics', [])):
            f.write(f"\nFold {i + 1}:\n")
            for k, v in fold_metric.items():
                if isinstance(v, float):
                    f.write(f"  {k}: {v:.4f}\n")
                else:
                    f.write(f"  {k}: {v}\n")

    print(f"Saved CV results: {output_path}")


def save_independent_test_results(metrics, output_path, model_type, params=None):
    """Write held-out accuracy and ROC AUC to output_path under model_type.

    The metrics dict accepts accuracy or acc and auc_roc or auc. Missing
    values appear as None. The optional params argument is unused.
    """
    # Prefer AUC-ROC if available, fallback to 'auc' (do NOT use 'auprc')
    auc_val = None
    for key in ('auc_roc', 'auc'):
        if key in metrics:
            auc_val = metrics[key]
            break

    acc_val = metrics.get('accuracy', metrics.get('acc', None))

    # Build a minimal metrics dict for JSON-friendly saving
    minimal = {
        'accuracy': float(acc_val) if acc_val is not None else None,
        'auc': float(auc_val) if auc_val is not None else None
    }

    # Write a compact human-readable text file
    with open(output_path, 'w') as f:
        f.write(f"{model_type} - Independent Test Results\n")
        f.write(f"{'-' * 40}\n")
        f.write(f"  accuracy: {minimal['accuracy']}\n")
        f.write(f"  auc:      {minimal['auc']}\n")

    print(f"Saved independent test results: {output_path}")


def save_hyperparameters(params, output_path, model_type):
    """Save the selected parameter dict under the model_type heading.

    Supply a .txt path string. The companion .json file contains the same
    mapping, so its values must be JSON serializable.
    """
    with open(output_path, 'w') as f:
        f.write(f"{'=' * 60}\n")
        f.write(f"{model_type} - Best Hyperparameters\n")
        f.write(f"{'=' * 60}\n\n")

        for k, v in params.items():
            f.write(f"  {k}: {v}\n")

    # Also save as JSON for programmatic access
    json_path = output_path.replace('.txt', '.json')
    with open(json_path, 'w') as f:
        json.dump(params, f, indent=2)

    print(f"Saved hyperparameters: {output_path}")


def print_comprehensive_metrics(metrics, model_type, output_file=None):
    """Print the metrics mapping with the supplied model_type label.

    Missing score fields display as zero. If output_file is supplied, write
    the same lines there and report any file error on the console.
    """
    lines = [
        f"\n{'=' * 60}",
        f"{model_type} - Comprehensive Evaluation Metrics",
        f"{'=' * 60}",
        f"  Accuracy:           {metrics.get('accuracy', 0):.4f}",
        f"  Balanced Accuracy:  {metrics.get('balanced_accuracy', 0):.4f}",
        f"  AUC-ROC:            {metrics.get('auc_roc', metrics.get('auc', 0)):.4f}",
        f"  AUC-PRC:            {metrics.get('auc_prc', metrics.get('auprc', 0)):.4f}",
        f"  F1 Score:           {metrics.get('f1_score', metrics.get('f1', 0)):.4f}",
        f"  Precision:          {metrics.get('precision', 0):.4f}",
        f"  Recall:             {metrics.get('recall', 0):.4f}",
        f"  TP: {metrics.get('true_positives', metrics.get('true_positives', 0))}, ",
        f"  Total Samples: {metrics.get('n_samples', 'N/A')}",
        f"{'=' * 60}\n"
    ]

    for l in lines:
        print(l)

    if output_file:
        try:
            with open(output_file, 'w') as f:
                f.write('\n'.join(lines))
        except Exception as e:
            print(f"Could not write comprehensive metrics to {output_file}: {e}")


def main():
    """Run the binary prediction experiment using command-line arguments.

    Read a PLINK additive RAW with six metadata columns and M dosages.
    Supply only phenotype codes 1 and 2. Split off the stratified test
    set (default 20%, seed 42) before optional tuning and validation.

    Outputs
    -------
    The output directory receives the joint model, parameters and plots.
    The independent_test folder includes test scores and an NPZ containing
    individual labels, probabilities and latent means. Keep this file
    private. Optional runs write additional reports to cv and hyperopt.
    """
    parser = argparse.ArgumentParser(description='Joint VAE + Classifier')
    parser.add_argument('snp_data_loc', type=str, help='Path to SNP data file (.raw)')
    parser.add_argument('--model_type', type=str, default='joint',
                       choices=['joint'],
                       help='Model type: joint (Joint VAE + Classifier)')
    parser.add_argument('--latent_dim', type=int, default=128,
                       help='Latent dimension size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--alpha', type=float, default=1.0,
                       help='Weight for reconstruction loss')
    parser.add_argument('--beta', type=float, default=0.1,
                       help='Weight for KL divergence (lower default to prevent explosion)')
    parser.add_argument('--gamma', type=float, default=1.0,
                       help='Weight for classification loss')
    parser.add_argument('--output_dir', type=str, default='./model_outputs',
                       help='Output directory for results')

    # Cross-validation arguments
    parser.add_argument('--run_cv', action='store_true',
                       help='Run cross-validation')
    parser.add_argument('--n_folds', type=int, default=5,
                       help='Number of CV folds')

    # Hyperparameter optimization arguments
    parser.add_argument('--run_hyperopt', action='store_true',
                       help='Run hyperparameter optimization')
    parser.add_argument('--max_evals', type=int, default=5 ,
                       help='Maximum number of hyperopt evaluations')

    # Test set evaluation
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Proportion of data for independent test set')

    args = parser.parse_args()

    # Extract base name from input file for output naming
    input_basename = os.path.splitext(os.path.basename(args.snp_data_loc))[0]

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    cv_dir = os.path.join(args.output_dir, 'cv')
    hyperopt_dir = os.path.join(args.output_dir, 'hyperopt')
    test_dir = os.path.join(args.output_dir, 'independent_test')
    os.makedirs(cv_dir, exist_ok=True)
    os.makedirs(hyperopt_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print("Joint VAE + Classifier")
    print(f"{'=' * 60}")
    print(f"Model type: {args.model_type}")
    print(f"SNP data: {args.snp_data_loc}")
    print(f"Latent dim: {args.latent_dim}")
    print(f"Run CV: {args.run_cv} (folds: {args.n_folds})")
    print(f"Run Hyperopt: {args.run_hyperopt} (max_evals: {args.max_evals})")
    print(f"{'=' * 60}\n")

    # Load data
    print("Loading data...")
    data = pd.read_csv(args.snp_data_loc, sep='\\s+')

    # Extract phenotype and genotype data
    phenotype = data['PHENOTYPE'].values
    genotype_data = data.iloc[:, 6:].values

    # Require 1/2 labels upstream. Any other code, including -9, maps to a case.
    labels = np.where(phenotype == 1, 0, 1)

    # Split data: hold out independent test set first
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        genotype_data, labels, test_size=args.test_size, random_state=42, stratify=labels
    )

    # Fit on the development partition only. The CV routine also fits
    # a separate scaler to each fold's training rows.
    scaler = StandardScaler()
    X_trainval_scaled = scaler.fit_transform(X_trainval)
    X_test_scaled = scaler.transform(X_test)

    print(f"Train/Val samples: {X_trainval.shape[0]}")
    print(f"Independent Test samples: {X_test.shape[0]}")
    print(f"Features: {X_trainval.shape[1]}")
    print(f"Class distribution - Train/Val: {np.bincount(y_trainval)}, Test: {np.bincount(y_test)}")

    input_dim = X_trainval.shape[1]

    # Define base params
    base_params = {
        'latent_dim': args.latent_dim,
        'num_hidden_layers_encoder': 2,
        'num_hidden_layers_decoder': 2,
        'encoding_dimensions': 256,
        'decoding_dimensions': 256,
        'classifier_hidden_dim': 128,
        'classifier_hidden_dims': [128, 64],
        'activation': 'relu',
        'learning_rate': args.learning_rate,
        'alpha': args.alpha,
        'beta': args.beta,
        'gamma': args.gamma
    }


    # ============================================================================
    # Joint VAE + Classifier Training Pipeline
    # ============================================================================
    if args.model_type in ['joint', 'both']:
        print(f"\n{'=' * 60}")
        print("Training Joint VAE + Classifier")
        print(f"{'=' * 60}\n")

        best_params_joint = base_params.copy()

        # Hyperparameter optimization
        if args.run_hyperopt:
            X_train_hp, X_val_hp, y_train_hp, y_val_hp = train_test_split(
                X_trainval_scaled, y_trainval, test_size=0.2, random_state=42, stratify=y_trainval
            )
            best_params_joint, trials = run_hyperparameter_optimization(
                X_train_hp, y_train_hp, X_val_hp, y_val_hp,
                model_type='joint', input_dim=input_dim,
                max_evals=args.max_evals, epochs=args.epochs // 2, batch_size=args.batch_size
            )
            base_params.update(best_params_joint)
            best_params_joint = base_params.copy()

            save_hyperparameters(
                best_params_joint,
                os.path.join(hyperopt_dir, f'{input_basename}_joint_best_hyperparameters.txt'),
                'Joint VAE+Classifier'
            )

        # Reuse the selected hyperparameters across folds. When tuning is
        # enabled, the held-out test set remains outside both tuning and CV.
        if args.run_cv:
            cv_results_joint, fold_predictions = run_cross_validation(
                X_trainval_scaled, y_trainval,
                model_type='joint', input_dim=input_dim,
                params=best_params_joint,
                n_folds=args.n_folds, epochs=args.epochs, batch_size=args.batch_size
            )
            save_cv_results(
                cv_results_joint,
                os.path.join(cv_dir, f'{input_basename}_joint_cv_results.txt'),
                'Joint VAE+Classifier',
                params=best_params_joint
            )
            with open(os.path.join(cv_dir, f'{input_basename}_joint_cv_results.json'), 'w') as f:
                cv_save = {k: v for k, v in cv_results_joint.items() if k not in ['fold_metrics', 'fold_histories']}
                json.dump(cv_save, f, indent=2)

        # Train final model
        print(f"\n--- Training Final Joint Model ---")
        joint_model = create_joint_vae_classifier(
            input_dim=input_dim,
            latent_dim=best_params_joint.get('latent_dim', args.latent_dim),
            num_hidden_layers_encoder=best_params_joint.get('num_hidden_layers_encoder', 2),
            num_hidden_layers_decoder=best_params_joint.get('num_hidden_layers_decoder', 2),
            encoding_dimensions=best_params_joint.get('encoding_dimensions', 256),
            decoding_dimensions=best_params_joint.get('decoding_dimensions', 256),
            classifier_hidden_dims=best_params_joint.get('classifier_hidden_dims', [128, 64]),
            activation=best_params_joint.get('activation', 'relu'),
            learning_rate=best_params_joint.get('learning_rate', args.learning_rate),
            alpha=best_params_joint.get('alpha', args.alpha),
            beta=best_params_joint.get('beta', args.beta),
            gamma=best_params_joint.get('gamma', args.gamma)
        )

        # Train with enhanced callbacks
        history_joint = joint_model.fit(
            X_trainval_scaled, y_trainval,
            validation_split=0.1,
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=15,
                    restore_best_weights=True,
                    min_delta=1e-4,
                    verbose=1
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=7,
                    min_lr=1e-6,
                    verbose=1
                ),
                NanStopper()
            ],
            verbose=1
        )

        # Save learning curves
        save_learning_curves(
            history_joint,
            os.path.join(args.output_dir, f'{input_basename}_joint_learning_curves.png'),
            'Joint VAE+Classifier'
        )

        # Evaluate on independent test set
        joint_metrics, joint_pred_proba, joint_latent = evaluate_model_comprehensive(
            joint_model, X_test_scaled, y_test, 'Joint'
        )
        print_comprehensive_metrics(joint_metrics, 'Joint VAE+Classifier (Independent Test)')
        save_independent_test_results(
            joint_metrics,
            os.path.join(test_dir, f'{input_basename}_joint_test_results.txt'),
            'Joint VAE+Classifier',
            params=best_params_joint
        )

        # Save predictions
        np.savez(
            os.path.join(test_dir, f'{input_basename}_joint_test_predictions.npz'),
            y_true=y_test,
            y_pred_proba=joint_pred_proba,
            latent_space=joint_latent
        )

        # Save model and metrics
        joint_model.save(os.path.join(args.output_dir, f'{input_basename}_joint_model.keras'))
        # Save only accuracy and AUROC to JSON for consistency (do NOT use auprc)
        minimal_metrics = {
            'accuracy': float(joint_metrics.get('accuracy', joint_metrics.get('acc', 0.0))),
            'auc': float(joint_metrics.get('auc_roc', joint_metrics.get('auc', 0.0)))
        }
        with open(os.path.join(test_dir, f'{input_basename}_joint_test_metrics.json'), 'w') as f:
             json.dump(minimal_metrics, f, indent=2)

        # Save model parameters
        save_model_parameters(
            best_params_joint,
            os.path.join(args.output_dir, f'{input_basename}_joint_model_parameters.txt'),
            'Joint VAE+Classifier'
        )

        # Plot model architecture if available
        plot_model_architecture(
            joint_model,
            os.path.join(args.output_dir, f'{input_basename}_joint_model_architecture.png'),
            'Joint VAE+Classifier'
        )

    print(f"\n{'=' * 60}")
    print(f"Training complete. Results saved to: {args.output_dir}")
    print(f"  - CV results: {cv_dir}")
    print(f"  - Hyperopt results: {hyperopt_dir}")
    print(f"  - Independent test results: {test_dir}")
    print(f"  - Model parameters: {args.output_dir}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
