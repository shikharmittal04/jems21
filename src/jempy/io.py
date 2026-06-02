'''
Input/Output
============

This module contains functions for loading and saving data and models. The main functions are :func:`get_raw_data`, :func:`load_preprocessed_data`, :func:`load_preprocessing_params`, :func:`save_emulator`, and :func:`load_emulator`.
'''

import pickle
import pandas as pd
import numpy as np
import jax.numpy as jnp
from flax import nnx
import os
from .model import Emulator
from .utils import _cast

def get_raw_data(path_to_dataset):
    '''
    Load the raw data from disk. This is the first step before preprocessing.

    Arguments
    ---------
    path_to_dataset: str
        Path to the raw data file, a ``.h5`` file.

    Returns
    -------
    tuple
        Raw parameters, signals, and redshifts as numpy arrays: params, signal, one_plus_z, param_names.
    '''
    with pd.HDFStore(path_to_dataset) as store:
        params_df = store["params"]
        one_plus_z = store["Z"].values
        T21 = store["T21"].values
        #xHI = store["xHI"].values
        #tau = store["tau"].values

    param_names = list(params_df.columns)
    params = params_df.values.astype(np.float32)
    signal = T21.astype(np.float32)

    return params, signal, one_plus_z, param_names

def load_preprocessed_data(output_direc):
    '''
    Load the preprocessed data from disk.

    Arguments
    ---------
    output_direc: str
        Path to the directory containing all outputs.

    Returns
    -------
    dict
        Preprocessed training, validation, and test data: (params_tr, params_val, params_te, signal_tr, signal_val, signal_te, one_plus_z). All are JAX arrays.
    '''
    data = np.load(os.path.join(output_direc, "preprocessed_data.npz"))
    data = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in data.items()}
    return data

def load_preprocessing_params(output_direc):
    '''
    Load the preprocessing parameters from disk.
    
    Arguments
    ---------
    output_direc: str
        Path to the directory containing all outputs.

    Returns
    -------
    dict
        Preprocessing parameters: (params_mean, params_scale, pca_components, pca_mean, pcaed_signal_mean, pcaed_signal_scale, logs). All are JAX arrays.
    '''
    data = np.load(os.path.join(output_direc, "preprocessing_params.npz"))
    data = {k: _cast(k, v) for k, v in data.items()}

    return data

def save_emulator(output_direc, emulator, hidden_sizes, *, tr_hist=None, val_hist=None, timings=None, one_plus_z = None):
    '''
    Save the trained emulator to disk.

    Arguments
    ---------
    output_direc: str
        Directory where the emulator should be saved.
    
    emulator: nnx.Module
        The trained emulator to save.    
    
    hidden_sizes: tuple
        The architecture of the hidden layers, needed to reconstruct the model when loading.
    
    tr_hist: list
        Training loss history, optional.
    
    val_hist: list
        Validation loss history, optional.
    
    timings: dict
        Timing information, optional.
    '''
    _, state, _ = nnx.split(emulator, nnx.Param, ...)
    
    arch = {
        'n_in':  emulator.params_mean.value.shape[0],
        'n_out': emulator.pca_components.value.shape[0],
        'hidden_sizes': hidden_sizes
    }
    
    bundle = {
        'nn_state': nnx.to_pure_dict(state),
        'arch':     arch,
        'tr_hist':  tr_hist,
        'val_hist': val_hist,
        'timings':  timings,
        'one_plus_z': one_plus_z
    }

    bundle['scaling_params'] = {
    'params_mean':        np.asarray(emulator.params_mean.value),
    'params_scale':       np.asarray(emulator.params_scale.value),
    'pca_components':     np.asarray(emulator.pca_components.value),
    'pca_mean':           np.asarray(emulator.pca_mean.value),
    'pcaed_signal_mean':  np.asarray(emulator.pcaed_signal_mean.value),
    'pcaed_signal_scale': np.asarray(emulator.pcaed_signal_scale.value),
    'logs':               np.asarray(emulator.log_mask.value, dtype=bool),
    'param_names':        np.asarray(emulator.param_names)
    }

    output_direc = os.path.join(output_direc, 'emulator.pkl')
    with open(output_direc, 'wb') as f:
        pickle.dump(bundle, f)
    
    print(f"\nEmulator saved to {output_direc}")
    return None

def load_emulator(output_direc):
    '''
    Load a trained emulator from disk.

    Arguments
    ---------
    output_direc: str
        Directory where the emulator is saved.

    Returns
    -------
    tuple
        Emulator object and its metadata.
    '''
    print(f"\nLoading emulator from {output_direc} ...")

    output_direc = os.path.join(output_direc, 'emulator.pkl')
    with open(output_direc, 'rb') as f:
        b = pickle.load(f)
    
    arch = b['arch']

    # Instantiate with the real scaling constants from the bundle.
    emulator = Emulator(
        n_in=arch['n_in'], n_out=arch['n_out'], hidden_sizes=arch['hidden_sizes'],
        scaling_params=b['scaling_params'], rngs=nnx.Rngs(0),
    )

    # Split into (graphdef, trainable Params, everything-else).
    graphdef, abstract_params, scaling_state = nnx.split(emulator, nnx.Param, ...)

    # Fill the abstract Param state with the saved weights.
    nnx.replace_by_pure_dict(abstract_params, b['nn_state'])

    # Merge back: graphdef + restored weights + untouched scaling state.
    print('Done.\n')
    return nnx.merge(graphdef, abstract_params, scaling_state), b