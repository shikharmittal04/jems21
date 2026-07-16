'''
Postprocessing
==============

This module contains functions for postprocessing the results after training the emulator. The main function is :func:`compute_test_errors`, which computes the per-sample RMSE on the test set and returns summary statistics. There are also plotting functions for visualizing the training history, error distribution, and representative predicted vs true signals.
'''

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import os
import shutil

if shutil.which('latex'):
    plt.rc('text', usetex=True)
    plt.rc('font', family='serif')


def _nice_limits(vmin, vmax, n_ticks=5, pad=0.05):
    """Round (vmin, vmax) outward to limits that fall on nice multiples."""
    if vmax <= vmin:
        vmax = vmin + 1.0
    span = vmax - vmin
    vmin -= pad * span
    vmax += pad * span
    raw_step = (vmax - vmin) / n_ticks
    mag = 10.0 ** np.floor(np.log10(raw_step))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw_step)
    lo = np.floor(vmin / step) * step
    hi = np.ceil(vmax / step) * step
    return lo, hi

def compute_test_errors(emulator, params_te, signal_te):
    """
    Per-sample RMSE (K/mK) on the test set, plus summary stats and the raw arrays.

    Arguments
    ---------
    emulator: Emulator
        The trained emulator model.
    
    params_te: jax array
        Test set parameters, shape (N_test, n_parameters).
    
    signal_te: jax array
        Test set true signals, shape (N_test, n_redshifts).
    
    Returns
    -------
    rmse: jax array
        Per-sample RMSE, shape (N_test,).
    
    stats: dict
        Summary statistics.
    
    pred: jax array
        Predicted signals, shape (N_test, n_redshifts).
    
    true: jax array
        True signals, shape (N_test, n_redshifts).
    """
    pred = emulator(params_te)
    true = signal_te
    rmse = jnp.sqrt(jnp.mean((pred - true) ** 2, axis=1))          # (N_test,), mK

    stats = {
        'mean': float(jnp.mean(rmse)),
        'p95':  float(jnp.percentile(rmse, 95)),
        'max':  float(jnp.max(rmse)),
    }
    return rmse, stats, pred, true


def plot_losses(tr_history, val_history, output_direc):
    '''
    Plot training and validation losses over epochs.

    Arguments
    ---------
    tr_history: list or array
        Training loss history, length n_epochs.
    
    val_history: list or array
        Validation loss history, length n_epochs.
    
    output_direc: str
        Directory to save the plot.
    '''
    fig,ax=plt.subplots(figsize=(8.3,7.3),dpi=300)
    fig.subplots_adjust(left=0.12, bottom=0.1, right=0.88, top=0.97)

    epochs = np.arange(1, len(tr_history) + 1)
    ax.plot(epochs, tr_history, 'b', label='Training')
    ax.plot(epochs, val_history, 'r--', label='Validation')
    ax.set_xlabel('Epoch',fontsize=20)
    ax.set_ylabel('$L$',fontsize=20)
    ax.set_yscale('log')                       # losses usually span orders of magnitude

    ax.minorticks_on()
    ax.legend(fontsize=18,frameon=False)
    ax.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
    ax.tick_params(axis='both', which='minor', length=3, width=1)
    #ax.set_aspect(1.0/ax.get_data_ratio(), adjustable='box')
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')
    fig.savefig(os.path.join(output_direc, 'loss.pdf'))
    plt.close(fig)
    return None


def plot_error_histogram(rmse, stats, output_direc):
    '''
    Plot histogram of per-sample RMSE on the test set, with vertical lines for mean, 95th percentile, and max.

    Arguments
    ---------
    rmse: jax array
        Per-sample RMSE, shape (N_test,).
        
    stats: dict
        Summary statistics with keys 'mean', 'p95', and 'max'.

    output_direc: str
        Directory to save the plot.
    '''
    fig,ax=plt.subplots(figsize=(8.3,7.3),dpi=300)
    fig.subplots_adjust(left=0.12, bottom=0.1, right=0.88, top=0.97)
    ax.hist(rmse, bins=50, color='blue', alpha=0.8, density=True)
    ax.axvline(stats['mean'], color='red', ls='--', lw = 3, label=f"mean = {stats['mean']:.3g} mK")
    ax.axvline(stats['p95'],  color='limegreen', ls='--', lw = 3, label=f"95th = {stats['p95']:.3g} mK")
    ax.axvline(stats['max'],  color='k', ls='--', lw = 3, label=f"max  = {stats['max']:.3g} mK")
    ax.set_xlabel('$E$ (mK)',fontsize=20)
    ax.set_ylabel('Density',fontsize=20)
    ax.minorticks_on()
    ax.legend(fontsize=18,frameon=False)
    ax.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
    ax.tick_params(axis='both', which='minor', length=3, width=1)
    ax.set_aspect(1.0/ax.get_data_ratio(), adjustable='box')
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')
    fig.savefig(os.path.join(output_direc, 'error_dist.pdf'))
    plt.close(fig)
    return None


def plot_representative_signals(rmse, stats, pred, true, one_plus_z, output_direc):
    '''
    Plot the predicted vs true signals for three representative test samples: one closest to the mean error, one closest to the 95th percentile error, and the actual worst case.

    Arguments
    ---------
    rmse: jax array
        Per-sample RMSE, shape (N_test,).
    
    stats: dict
        Summary statistics with keys 'mean', 'p95', and 'max'.
    
    pred: jax array
        Predicted signals, shape (N_test, n_redshifts).
    
    true: jax array
        True signals, shape (N_test, n_redshifts).
    
    z_array: jax array
        Array of redshift values (1+z) corresponding to the signal, shape (n_redshifts,).
    
    output_direc: str
        Directory to save the plot.
    '''
    idx_mean = int(np.argmin(np.abs(rmse - stats['mean'])))   # closest to mean error
    idx_p95  = int(np.argmin(np.abs(rmse - stats['p95'])))    # closest to 95th-pct error
    idx_max  = int(np.argmax(rmse))                           # the actual worst sample

    cases = [('Mean', idx_mean),
             ('95th', idx_p95),
             ('Worst', idx_max)]

    idxs  = [idx_mean, idx_p95, idx_max]

    pred_np, true_np = np.asarray(pred), np.asarray(true)

    # Common, rounded y-limits across all three columns (one range per row)
    sig_vals = np.concatenate([true_np[idxs].ravel(), pred_np[idxs].ravel()])
    res_vals = (pred_np[idxs] - true_np[idxs]).ravel()
    sig_lo, sig_hi = _nice_limits(sig_vals.min(), sig_vals.max())
    res_lo, res_hi = _nice_limits(res_vals.min(), res_vals.max())

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey='row', dpi=300, gridspec_kw={'height_ratios': [3, 1]})
    for col, (label, idx) in enumerate(cases):
        ax_sig, ax_res = axes[0, col], axes[1, col]
        ax_sig.plot(one_plus_z, true[idx], lw=2, color='b', label='True' if col==0 else None)
        ax_sig.plot(one_plus_z, pred[idx], ls='--', color='r', label='Predicted' if col==0 else None)
        ax_sig.set_ylim(sig_lo, sig_hi)
        ax_sig.axhline(0, color='k', lw=0.5)
        ax_sig.set_title(f'{label} ({rmse[idx]:.3g} mK)', fontsize=16, pad=12)
        if col==0: ax_sig.legend(fontsize=14, frameon= False) 
        ax_sig.minorticks_on()
        ax_sig.yaxis.set_ticks_position('both')
        ax_sig.xaxis.set_ticks_position('both')
        ax_sig.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
        ax_sig.tick_params(axis='both', which='minor', length=3, width=1)
        ax_sig.set_xscale('log')

        ax_res.plot(one_plus_z, pred[idx] - true[idx], color='limegreen')
        ax_res.set_ylim(res_lo, res_hi)
        ax_res.axhline(0, color='k', lw=0.5)
        ax_res.set_xlabel('$1+z$',fontsize=20)
        ax_res.minorticks_on()
        ax_res.yaxis.set_ticks_position('both')
        ax_res.xaxis.set_ticks_position('both')
        ax_res.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
        ax_res.tick_params(axis='both', which='minor', length=3, width=1)
        ax_res.set_xscale('log')
        ax_sig.invert_xaxis()

    axes[0, 0].set_ylabel(r'$T_{21}$ (mK)',fontsize=20)
    axes[1, 0].set_ylabel(r'$\Delta T_{21}$ (mK)',fontsize=20)
    fig.tight_layout()
    fig.savefig(os.path.join(output_direc, 'quality.pdf'))
    plt.close(fig)
    return None