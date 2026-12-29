"""Shared RAW loaders, fixed-model diagnostics and GEVAT variant exports.

The order of all M feature columns must agree with the checkpoint. Keep
the RAW header, BIM, logs and weights together for later alignment checks.
"""

import os
import subprocess

import keras
import pandas as pd
import sys
from matplotlib import pyplot as plt
from sklearn import clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import  mean_squared_error, accuracy_score, roc_auc_score
import tensorflow as tf
import numpy as np
from sklearn.model_selection import KFold

# Model randomness is separate from the random_state used to split people.
import random
SEED = 11
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
try:
    tf.random.set_seed(SEED)
except Exception:
    pass



def extract_phenotype(genotype_file):
    """Read the sixth field of a PLINK additive file in row order.

    Parameters
    ----------
    genotype_file : str
        Trusted, shell-safe filename including the .raw extension. The file
        must start with the six PLINK metadata columns and one header row.

    Returns
    -------
    pandas.Series
        N numeric phenotypes. Invalid numeric fields raise a conversion error.
    """
    # Construct the awk command to extract the phenotype column, skipping the header
    awk_command = f"awk -F' ' 'NR > 1 {{print $6}}' {genotype_file}"

    # Run the awk command and capture the output
    result = subprocess.run(awk_command, shell=True, capture_output=True, text=True)

    # Convert the result to a list of phenotype values
    phenotype = result.stdout.strip().split('\n')

    # Convert to a Pandas Series
    phenotype = pd.Series(phenotype, dtype='float')

    return phenotype

def load_real_genotype_data(snp_data_loc):
    """Split all individuals for quantitative or pooled reconstruction.

    Parameters
    ----------
    snp_data_loc : str
        Space-delimited PLINK RAW file. Supply integer dosages with missing
        calls already handled. This loader does no scaling or variant QC.

    Returns
    -------
    X_train, X_test, snp_data : pandas.DataFrame
        The 80% and 20% partitions and the N by M feature matrix. RAW allele
        suffixes are retained. The split uses random_state=42.
    phenotype, y_train, y_test : pandas.Series
        Numeric phenotype in full, training and test row order, respectively.
        The reconstruction objective uses only the genotypes.
    """
    # Extract the phenotype column using the extract_phenotype function
    print(snp_data_loc)
    phenotype = extract_phenotype(snp_data_loc)

    chunk_size = 1000
    # Columns to skip during reading
    columns_to_skip = ['FID', 'IID', 'PAT', 'MAT', 'SEX', 'PHENOTYPE']
    # Initialize an empty DataFrame
    snp_data = pd.DataFrame()


    # Read data in chunks, skipping unwanted columns
    reader = pd.read_csv(f"{snp_data_loc}", sep=" ", usecols=lambda column: column not in columns_to_skip,
                         dtype='int8', chunksize=chunk_size, verbose=True)

    i = 0
    for chunk in reader:
        snp_data = pd.concat([snp_data, chunk])

        i += 1
    # Remove the PHENOTYPE column if it is still in the DataFrame
    if 'PHENOTYPE' in snp_data.columns:
        snp_data = snp_data.drop(columns=['PHENOTYPE'])

    print(snp_data.shape)
    print("Done loading the recoded genotype")

    # Preprocess the SNP data (train-test split)
    X_train, X_test, y_train, y_test = train_test_split(snp_data, phenotype, test_size=0.2, random_state=42)

    return X_train, X_test, snp_data, phenotype, y_train, y_test


def load_real_genotype_data_case_control(snp_data_loc):
    """Load the case subset used for binary reconstruction.

    Parameters
    ----------
    snp_data_loc : str
        Space-delimited PLINK RAW file with integer dosages and binary
        phenotype coded 1 for controls and 2 for cases.

    Returns
    -------
    X_train, X_test, snp_data : pandas.DataFrame
        An 80/20 split and the full eligible matrix, each with M SNP columns.
        When a 2 occurs, only rows coded 2 enter these matrices. Otherwise the
        historical fallback retains every row. Check the code counts first.

    Notes
    -----
    The later association test obtains both cases and controls from the FAM.
    """
    chunk_size = 1000
    # Columns to skip during reading
    columns_to_skip = ['FID', 'IID', 'PAT', 'MAT', 'SEX']
    # Initialize an empty DataFrame
    snp_data = pd.DataFrame()
    # Read data in chunks
    reader = pd.read_csv(snp_data_loc, sep=" ", usecols=lambda column: column not in columns_to_skip,
                         dtype='int8', chunksize=chunk_size, verbose=True)
    i = 0
    for chunk in reader:
        snp_data = pd.concat([snp_data, chunk])

    # Filter rows based on 'PHENOTYPE'

    if 'PHENOTYPE' in snp_data.columns:
        if 2 in snp_data['PHENOTYPE'].unique():
            snp_data = snp_data[snp_data['PHENOTYPE'] == 2]
        snp_data = snp_data.drop(columns=['PHENOTYPE'])
    else:
        # Handle the case where 'PHENOTYPE' column is not present
        pass
    # Reset positions after subsetting. Original sample keys remain in the FAM.
    snp_data.reset_index(inplace=True, drop=True)
    print("Snp data shape:", snp_data.shape)
    print("Done loading the recoded genotype")
    # Split unscaled allele counts using the same seed as the pooled loader.
    X_train, X_test, = train_test_split(snp_data, test_size=0.2, random_state=42)

    return X_train, X_test, snp_data



def save_summary(snp_data_loc, vae, hopt=None):
    """Write the encoder and decoder summaries of a fitted VAE.

    The RAW basename determines the two <stem>_*_model_summary.txt files
    in model_outputs/<hopt>. The helper redirects process-wide stdout
    while printing each network and returns None.
    """
    output_folder = "model_outputs"
    if hopt:
        output_folder = output_folder + "/" + hopt
    os.makedirs(output_folder, exist_ok=True)
    with open(os.path.join(output_folder,
                           f'{os.path.splitext(os.path.basename(snp_data_loc))[0]}_encoder_model_summary.txt'),
              'w') as f:
        sys.stdout = f  # Redirect standard output to the file
        vae.encoder.summary()  # Print the model summary
        sys.stdout = sys.__stdout__  # Reset standard output

    # Write Decoder to summary
    with open(os.path.join(output_folder,
                           f'{os.path.splitext(os.path.basename(snp_data_loc))[0]}_decoder_model_summary.txt'),
              'w') as f:
        sys.stdout = f  # Redirect standard output to the file
        vae.decoder.summary()  # Print the model summary
        sys.stdout = sys.__stdout__  # Reset standard output


def extract_decoder_reconstruction_weights(vae):
    """Compute one signed decoder score per reconstructed variant.

    Parameters
    ----------
    vae : fitted VAE
        Its final dense layer must have an H by M kernel followed by an
        M-element bias, where H is the final hidden width.

    Returns
    -------
    list of float
        M column sums in reconstruction order. The bias is excluded.
        Opposite-signed connections can cancel before kernel weighting.
    """
    decoder_weights = vae.decoder.get_weights()
    decoder_weight_paths = vae.decoder.get_config

    decoder_layers = vae.decoder.layers
    # Print layer names and types so the selected projection can be checked.
    for layer in decoder_layers:
        print(f"Layer: {layer.name}")
        print(f"Type: {layer.__class__.__name__}")
        print("Config:")

    # Keras stores the final kernel and bias as the last two arrays.
    kernel_weights_for_2nd_to_last_neuron = decoder_weights[-2]
    feature_importance = []
    print([w.shape for w in decoder_weights])  # Print shapes of all layers' weights
    print(len(decoder_weights))
    kernel_weights_for_2nd_to_last_layer = decoder_weights[-2]
    print(kernel_weights_for_2nd_to_last_layer.shape)  # Should be 2D

    for i in range(kernel_weights_for_2nd_to_last_neuron.shape[1]):
        weights = kernel_weights_for_2nd_to_last_neuron[:, i]
        sum_weights_for_layer = np.sum(weights)
        feature_importance.append(sum_weights_for_layer)
    return feature_importance


def extract_encoder_weights(vae):
    """Compute one signed encoder score per input variant.

    Parameters
    ----------
    vae : fitted VAE
        The first encoder parameter must be an M by H input kernel.

    Returns
    -------
    list of float
        M row sums, each over the first H hidden units. Preserve RAW order
        when attaching these scores to variant IDs.
    """
    encoder_weights = vae.encoder.get_weights()

    kernel_weights_for_first_neuron = encoder_weights[0]
    feature_importance = []
    print('Encoder Size', kernel_weights_for_first_neuron.shape)
    for i in range(kernel_weights_for_first_neuron.shape[0]):
        weights = kernel_weights_for_first_neuron[i]
        sum_weights_for_layer = np.sum(weights)
        feature_importance.append(sum_weights_for_layer)
    return feature_importance


def save_plots(history, snp_data_loc, hopt=None):
    """Plot the epoch series from a Keras History object.

    Save model_outputs/<hopt>/<RAW stem>_loss_and_epoch.png, then display
    the figure using the current Matplotlib backend. Returns None.
    """
    output_folder = "model_outputs"
    if hopt:
        output_folder = output_folder + "/" + hopt

    os.makedirs(output_folder, exist_ok=True)
    plt.plot(pd.DataFrame(history.history))
    plt.ylabel("loss")
    plt.xlabel("epochs")
    plt.title("Loss over Epochs")
    # Add legend if necessary
    plt.legend(['Train Loss', 'Validation Loss'])
    plt.savefig(
        os.path.join(output_folder, f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_loss_and_epoch.png"))
    plt.show()




def save_classifier_metrics(snp_data_loc, accuracy, auc, ind_test_accuracy,
                            ind_test_auc,
                         hopt=None):
    """Write classifier accuracy and area under the ROC curve.

    Parameters
    ----------
    snp_data_loc : str
        RAW path supplying the output stem.
    accuracy, auc, ind_test_accuracy, ind_test_auc : float
        Validation accuracy and AUC followed by the held-out pair.
    hopt : str, optional
        Subdirectory of model_outputs.

    Returns
    -------
    None
        Writes <stem>_classifier_metrics.txt, replacing an existing report.
    """
    output_folder = "model_outputs"

    if hopt:
        output_folder = os.path.join(output_folder, hopt)

    os.makedirs(output_folder, exist_ok=True)

    # Write the metrics to a file
    with open(os.path.join(output_folder,
                           f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_classifier_metrics.txt"),
              "w") as file:

        file.write(f"Model Accuracy: {accuracy}\n")
        file.write(f"Model AUC: {auc}\n")
        file.write(f"Independent Test Accuracy: {ind_test_accuracy}\n")
        file.write(f"Independent Test AUC: {ind_test_auc}\n")



def obtain_snps_and_weights(X_train, feature_importance, bim, snp_data_loc, feature_type, hopt=None):
    """Attach BIM coordinates to the M scores in additive RAW feature order.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Training individuals by M SNP columns with single-base allele suffixes.
    feature_importance : sequence of float
        Exactly one score per feature, in the same order.
    bim : pandas.DataFrame
        Six PLINK variant fields in BIM order. Column labels are changed in place.
    snp_data_loc : str
        RAW filename supplying the output stem.
    feature_type : str
        Score source, typically encoder or decoder.
    hopt : str, optional
        Subdirectory of output_weights.

    Returns
    -------
    None
        Writes a comma-delimited <stem>_<feature_type>_snp_and_weights.tsv.
        The inner join omits unmatched IDs and may expand duplicate IDs.
        Verify row counts and coordinates before association.
    """
    original_feature_names = X_train.columns
    rep_weights_and_snps = dict(zip(original_feature_names, feature_importance))
    df_rep_weights_and_snps = pd.DataFrame(rep_weights_and_snps.items(), columns=['SNP_ID', 'Weight'])
    df_rep_weights_and_snps['SNP_ID'] = df_rep_weights_and_snps['SNP_ID'].str[:-2]
    # BIM columns five and six are allele codes. Only ID and coordinates are exported.
    bim.columns = ['Chromosome', 'SNP_ID', 'Start', 'Position', 'Ref', 'Alt']
    # Merge the two dataframes based on SNP_ID
    merged_data = pd.merge(df_rep_weights_and_snps, bim, how="inner", on='SNP_ID')
    # Select the required columns and rename them
    merged_data = merged_data[['SNP_ID', 'Chromosome', 'Position', 'Weight']]
    # Save the merged data to snp_and_weights file
    output_folder = "output_weights"
    if hopt:
        output_folder = "output_weights" + "/" + hopt

    os.makedirs(output_folder, exist_ok=True)
    # Update output file name with feature importance variable name
    output_file = os.path.join(output_folder,
                               f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_{feature_type}_snp_and_weights.tsv")
    merged_data.to_csv(output_file, index=False)


def evaluate_r2(original, reconstructed):
    """Calculate the runner's reconstruction score separately for each column.

    Parameters
    ----------
    original, reconstructed : array-like of shape (N, M)
        Observed and predicted dosages in identical row and variant order.

    Returns
    -------
    array-like of shape (M,)
        One minus residual sum of squares divided by the centered sum of
        squares. The implementation calls np.mean(original) without an axis.
        Its centering can depend on the input type and pandas version.
        A zero denominator can produce a nonfinite result.
    """
    ss_res = np.sum((original - reconstructed) ** 2, axis=0)
    ss_total = np.sum((original - np.mean(original)) ** 2, axis=0)
    rsquared = 1 - (ss_res / ss_total)

    return rsquared



def compute_rmse(y_true, y_pred):
    """Compute the square root of the mean squared dosage error.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (N, M)
        Observed and reconstructed genotypes in identical sample and SNP order.

    Returns
    -------
    float
        RMSE across entries. The VAE runner squares this value to report MSE.
    """
    if isinstance(y_true, pd.DataFrame):
        y_true = y_true.values
    if isinstance(y_pred, pd.DataFrame):
        y_pred = y_pred.values

    return np.sqrt(mean_squared_error(y_true, y_pred))

def save_model(model, snp_data_loc, override=False):
    """Save a Keras model as model/<RAW stem>.keras in the working directory.

    Return None on success. Raise FileExistsError on a name collision
    unless override is true. No input genotype records are read.
    """
    directory = f"{os.getcwd()}/model"
    filename = f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}.keras"
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    print("Saving model to filepath", filepath)
    if os.path.exists(filepath) and not override:
        raise FileExistsError(f"The file {filename} already exists. Set override=True to overwrite.")
    model.save(filepath)


def load_model(snp_data_loc):
    """Return a Keras network from model/<RAW stem>.keras or None if absent.

    Use trusted checkpoints only. Deserialization disables safe mode and
    propagates loading errors. The RAW path supplies only the name.
    """

    directory = f"{os.getcwd()}/model"
    filename = f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}.keras"
    filepath = os.path.join(directory, filename)
    if os.path.exists(filepath):
        return keras.models.load_model(filepath, safe_mode=False)
    else:
        return None

def cross_validate_vae(snp_data, best_model, n_splits=5, random_state=11):
    """Summarize reconstruction over shuffled partitions of one fitted VAE.

    Parameters
    ----------
    snp_data : pandas.DataFrame
        N eligible individuals by M original variant columns.
    best_model : fitted VAE
        Reused for every prediction. No new network is fitted in a fold.
    n_splits, random_state : int
        Number of folds and shuffle seed passed to KFold.

    Returns
    -------
    tuple of float
        Mean fold MSE and mean reconstruction score. Since the network may
        have seen these individuals, use the original held-out split for an
        estimate on data excluded from fitting.
    """
    mse_train_list = []
    mse_val_list = []
    r2_train_list = []
    r2_val_list = []

    pearson_corr_train_list = []
    pearson_corr_val_list = []

    # Perform K-fold cross-validation
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Iterate over cross-validation folds
    for train_index, val_index in kf.split(snp_data):
        # Split data into training and validation sets
        X_train, X_val = snp_data.iloc[train_index], snp_data.iloc[val_index]

        # Reconstruct the input data using the trained VAE model
        reconstructed_data_train = best_model.predict(X_train)
        reconstructed_data_val = best_model.predict(X_val)

        # Calculate MSE for both training and validation sets
        mse_train = mean_squared_error(X_train, reconstructed_data_train)
        mse_val = mean_squared_error(X_val, reconstructed_data_val)

        # Use the same reconstruction convention as in the initial split.
        r2_train = evaluate_r2(X_train, reconstructed_data_train)
        r2_val = evaluate_r2(X_val, reconstructed_data_val)

        # Append metrics to lists
        mse_train_list.append(mse_train)
        mse_val_list.append(mse_val)
        r2_train_list.append(r2_train)
        r2_val_list.append(r2_val)


    # Calculate average metrics over all folds
    avg_mse_val = np.mean(mse_val_list)
    avg_r2_val = np.mean(r2_val_list)


    # Return all metrics
    return (

        avg_mse_val,
        avg_r2_val
    )


def cross_validate_classifier(X, y, model, n_splits=5, random_state=11):
    """Refit a classifier on each stratified split of supplied features.

    Parameters
    ----------
    X, y : array-like
        N by d features and N binary labels.
    model : estimator
        Cloneable scikit-learn classifier or Keras model.
    n_splits, random_state : int
        Fold count and split seed.

    Returns
    -------
    tuple of float
        Mean accuracy and mean ROC AUC. Only the classifier is refitted.
        Feature learning and upstream scaling are outside this function.
    """
    X, y = np.asarray(X), np.asarray(y)
    kf   = StratifiedKFold(n_splits=n_splits, shuffle=True,
                           random_state=random_state)

    acc_val, auc_val = [] , []

    for tr_idx, val_idx in kf.split(X, y):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        if isinstance(model, tf.keras.Model):
            fold_model = tf.keras.models.clone_model(model, clone_function=None)
            fold_model.compile(optimizer=tf.keras.optimizers.Adam(),
                               loss='binary_crossentropy')
            fold_model.fit(X_tr, y_tr,
                           epochs=10, batch_size=32, verbose=0)
            y_val_proba = fold_model.predict(X_val, verbose=0).ravel()
        else:
            fold_model = clone(model)
            fold_model.fit(X_tr, y_tr)
            y_val_proba = (fold_model.predict_proba(X_val)[:, 1]
                           if hasattr(fold_model, "predict_proba")
                           else fold_model.predict(X_val))


        y_val_pred = (y_val_proba > 0.5).astype(int)


        acc_val.append(accuracy_score(y_val, y_val_pred))
        auc_val.append(roc_auc_score(y_val, y_val_proba))

    return ( np.mean(acc_val),
            np.mean(auc_val))



def save_mse_values(snp_data_loc, mse_test, mse_whole, hopt=None, mse_train=None):
    """Write scalar test, whole-panel and optional training MSE values.

    The RAW stem determines model_outputs/<hopt>/<stem>_mse_results.txt.
    The fold summary uses this same filename. Preserve the console log
    to retain the original split metrics.
    """
    output_folder = "model_outputs"
    if hopt:
        output_folder = output_folder + "/" + hopt
    os.makedirs(output_folder, exist_ok=True)

    # Print the MSE values
    if mse_train is not None:
        print("Mean Squared Error (MSE) between input and reconstructed train data:", mse_train)
    print("Mean Squared Error (MSE) between input and reconstructed test data:", mse_test)
    print("Mean Squared Error (MSE) between input and reconstructed whole data:", mse_whole)

    # Write the MSE values to a file
    with open(os.path.join(output_folder, f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_mse_results.txt"),
              "w") as file:

        if mse_train is not None:
            file.write("Mean Squared Error (MSE) between reconstructed train data: " + str(mse_train) + "\n")
        file.write("Mean Squared Error (MSE) between reconstructed test data: " + str(mse_test) + "\n")
        file.write("Mean Squared Error (MSE) between reconstructed whole data: " + str(mse_whole) + "\n")


def save_mse_values_cv(snp_data_loc, mse_test, hopt=None):
    """Write the mean fold MSE supplied as mse_test.

    This replaces model_outputs/<hopt>/<RAW stem>_mse_results.txt with a
    single value. It performs no fitting or averaging itself.
    """
    output_folder = "model_outputs"
    if hopt:
        output_folder = output_folder + "/" + hopt
    os.makedirs(output_folder, exist_ok=True)

    # Print the MSE values

    print("Mean Squared Error (MSE) between input and reconstructed test data:", mse_test)

    # Write the MSE values to a file
    with open(os.path.join(output_folder, f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_mse_results.txt"),
              "w") as file:
        file.write("Mean Squared Error (MSE) between reconstructed test data: " + str(mse_test) + "\n")


def save_r2_scores(snp_data_loc, r2test, r2whole, hopt=None, r2train=None):
    """Record the supplied test, whole-panel and optional training R² values.

    Write model_outputs/<hopt>/<RAW stem>_r2_results.txt. Repeated calls
    with the same stem and subdirectory replace the previous report.
    """
    output_folder = "model_outputs"

    if hopt:
        output_folder = os.path.join(output_folder, hopt)

    os.makedirs(output_folder, exist_ok=True)
    # Print the R2 scores
    if r2train is not None:
        print("R-squared (R2) for  train data:", r2train)
    print("R-squared (R2) for  test data:", r2test)
    print("R-squared (R2) for  whole data:", r2whole)

    # Write the R2 scores to a file
    with open(os.path.join(output_folder, f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_r2_results.txt"),
              "w") as file:
        if r2train is not None:
            file.write("R-squared (R2) for  train data: " + str(r2train) + "\n")
        file.write("R-squared (R2) for  test data: " + str(r2test) + "\n")
        file.write("R-squared (R2) for  whole data: " + str(r2whole) + "\n")


def save_r2_scores_cv(snp_data_loc, r2test, hopt=None):
    """Write the supplied mean fold R² under model_outputs/cv/<hopt>.

    The <RAW stem>_r2_results.txt file is separate from the original split
    report. The caller computes the fold average.
    """
    output_folder = "model_outputs/cv"

    if hopt:
        output_folder = os.path.join(output_folder, hopt)

    os.makedirs(output_folder, exist_ok=True)
    # Print the R2 scores
    print("R-squared (R2) for  test data:", r2test)

    # Write the R2 scores to a file
    with open(os.path.join(output_folder, f"{os.path.splitext(os.path.basename(snp_data_loc))[0]}_r2_results.txt"),
              "w") as file:
        file.write("R-squared (R2) for  test data: " + str(r2test) + "\n")
