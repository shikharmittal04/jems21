'''
Preprocessing
=============

This module contains functions for preprocessing the data before training the emulator. The main function is :func:`preprocess`, which splits the data into training, validation, and test sets, standardizes the parameters, and applies PCA to the 21-cm signal.
'''

import jax.numpy as jnp
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

from .utils import _to_jax

def preprocess(params, signal, one_plus_z, param_names, n_comp, output_direc, split_ratio=(0.8, 0.1, 0.1), logs = None):
    '''
    Preprocess the data: split, standardise, PCA.
    
    Arguments
    ---------
    params: numpy array
        Parameter array in shape (n_samples, n_parameters).

    signal: numpy array
        Output array in shape (n_samples, n_redshifts).
    
    one_plus_z: numpy array
        Array of :math:`1+z` values (in decreasing order) corresponding to the redshifts in the signal, shape (n_redshifts,).
    
    param_names: list
        List of parameter names, in the same order as the columns in `params`. This is used for logging and later interpretation of the emulator.

    n_comp: int
        Number of PCA components to keep.
    
    output_direc: str
        Path to the directory to save the preprocessing parameters (mean, scale, PCA components, etc.) for later use in prediction and inverse transform.
    
    split_ratio: tuple
        Ratio for splitting the data into training, validation, and test sets.

    logs: list
        An ordered list of boolean values indicating which parameters are log-transformed. Must be the same length as the number of parameters. If None, no log transformation is applied.

    Returns
    -------
    train_val_test_data: dict
        Dictionary containing the training, validation, and test data. No standardisation is applied.

    scaling_params: dict
        Dictionary containing the scaling parameters for inverse transformation.

    evr: float
        Explained variance ratio by the chosen number of PCA components.
    '''
    params = np.asarray(params, dtype=np.float32)
    signal = np.asarray(signal, dtype=np.float32)

    if params.shape[0] != signal.shape[0]:
        raise ValueError("Number of samples in params and signal must match.")

    #First split into train and temp (val+test), then split temp into val and test.
    params_tr, params_tmp, signal_tr, signal_tmp = train_test_split(params, signal, test_size=1-split_ratio[0], random_state=42)
    params_val, params_te, signal_val, signal_te = train_test_split(params_tmp, signal_tmp, test_size=split_ratio[1]/(split_ratio[1] + split_ratio[2]), random_state=42)

    #Save data as dictionary
    train_val_test_data = {
        "params_tr": params_tr,
        "params_val": params_val,
        "params_te": params_te,
        "signal_tr": signal_tr,
        "signal_val": signal_val,
        "signal_te": signal_te,
        "one_plus_z": one_plus_z
    }

    if os.path.isdir(output_direc)==False:
        print('\nThe requested directory does not exist. Creating ',output_direc)
        os.mkdir(output_direc)
        
    np.savez(os.path.join(output_direc,"preprocessed_data.npz"), **train_val_test_data)

    # Take log of the parameters and standardize (fit on train only!).
    n_params = params.shape[1]
    if logs is None:
        logs = [False] * n_params
    
    params_tr_log = params_tr.copy()
    params_tr_log[:, logs] = np.log10(params_tr_log[:, logs])
    x_scaler = StandardScaler().fit(params_tr_log)

    params_mean  = x_scaler.mean_.astype(np.float32)
    params_scale = x_scaler.scale_.astype(np.float32)
    
    del params_tr_log
    #-------------------------------------------------------
    #For the 21-cm signal, PCA first then standardise.
    pca = PCA(n_components=n_comp).fit(signal_tr)              # fit on raw training signals (mK)
    evr = pca.explained_variance_ratio_.sum()
    print("\nExplained variance:", evr)  # want > 0.999

    # (n_comp, n_redshifts)
    pca_components = pca.components_.astype(np.float32)
    # (n_redshifts,)    
    pca_mean   = pca.mean_.astype(np.float32)          

    pcaed_signal_tr_p  = pca.transform(signal_tr)

    recon = pca.inverse_transform(pca.transform(signal_te))
    floor = np.mean(np.sqrt(np.mean((recon - signal_te)**2, axis=1)))
    print(f"\nAdditional diagnostics:\nPCA-only RMSE floor on test set: {floor:.3f} mK")

    # Standardize the PCA coefficients — they have very different scales
    pcaed_signal_mean = pcaed_signal_tr_p.mean(axis=0).astype(np.float32)
    pcaed_signal_scale  = pcaed_signal_tr_p.std(axis=0).astype(np.float32) + 1e-6

    scaling_params = dict(
        params_mean=params_mean, params_scale=params_scale,
        pca_components=pca_components, pca_mean=pca_mean,
        pcaed_signal_mean=pcaed_signal_mean, pcaed_signal_scale=pcaed_signal_scale, logs=logs, param_names=param_names)
    
    # Save the preprocessing parameters for later use in the inverse transform and prediction.
    np.savez(os.path.join(output_direc, "preprocessing_params.npz"), **scaling_params)
    
    print("\nSaved all data to", output_direc)

    train_val_test_data = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in train_val_test_data.items()}
    scaling_params = {k: _to_jax(k, v) for k, v in scaling_params.items()}

    return train_val_test_data, scaling_params, evr
