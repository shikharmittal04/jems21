# jempy/postprocess.py
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import os

plt.rc('text', usetex=True)
plt.rc('font', family='serif')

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


def plot_losses(tr_history, val_history, savepath):
    '''
    Plot training and validation losses over epochs.

    Arguments
    ---------
    tr_history: list or array
        Training loss history, length n_epochs.
    
    val_history: list or array
        Validation loss history, length n_epochs.
    
    savepath: str
        Directory to save the plot.
    '''
    fig, ax = plt.subplots(figsize=(7, 5))
    epochs = np.arange(1, len(tr_history) + 1)
    ax.plot(epochs, tr_history, label='Training')
    ax.plot(epochs, val_history, label='Validation')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_yscale('log')                       # losses usually span orders of magnitude

    ax.minorticks_on()
    ax.legend(fontsize=18,frameon=False)
    ax.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
    ax.tick_params(axis='both', which='minor', length=3, width=1)
    #ax.set_aspect(1.0/ax.get_data_ratio(), adjustable='box')
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')
    fig.savefig(os.path.join(savepath, 'loss.pdf'))
    return None


def plot_error_histogram(rmse, stats, savepath):
    '''
    Plot histogram of per-sample RMSE on the test set, with vertical lines for mean, 95th percentile, and max.

    Arguments
    ---------
    rmse: jax array
        Per-sample RMSE, shape (N_test,).
        
    stats: dict
        Summary statistics with keys 'mean', 'p95', and 'max'.

    savepath: str
        Directory to save the plot.
    '''
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(rmse, bins=50, color='C0', alpha=0.8)
    ax.axvline(stats['mean'], color='C1', ls='--', label=f"mean = {stats['mean']:.3g} mK")
    ax.axvline(stats['p95'],  color='C2', ls='--', label=f"95th = {stats['p95']:.3g} mK")
    ax.axvline(stats['max'],  color='C3', ls='--', label=f"max  = {stats['max']:.3g} mK")
    ax.set_xlabel('Per-sample RMSE (mK)')
    ax.set_ylabel('Count')
    ax.minorticks_on()
    ax.legend(fontsize=18,frameon=False)
    ax.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
    ax.tick_params(axis='both', which='minor', length=3, width=1)
    ax.set_aspect(1.0/ax.get_data_ratio(), adjustable='box')
    ax.yaxis.set_ticks_position('both')
    ax.xaxis.set_ticks_position('both')
    fig.savefig(os.path.join(savepath, 'loss.pdf'))

    return None


def plot_representative_signals(rmse, stats, pred, true, z_array, savepath):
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
    
    savepath: str
        Directory to save the plot.
    '''
    idx_mean = int(np.argmin(np.abs(rmse - stats['mean'])))   # closest to mean error
    idx_p95  = int(np.argmin(np.abs(rmse - stats['p95'])))    # closest to 95th-pct error
    idx_max  = int(np.argmax(rmse))                           # the actual worst sample

    cases = [('Mean error', idx_mean),
             ('95th percentile', idx_p95),
             ('Worst case', idx_max)]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1]})
    for col, (label, idx) in enumerate(cases):
        ax_sig, ax_res = axes[0, col], axes[1, col]
        ax_sig.plot(z_array, true[idx], lw=2, label='True')
        ax_sig.plot(z_array, pred[idx], ls='--', label='Predicted')
        ax_sig.set_title(f'{label}\nRMSE = {rmse[idx]:.3g} mK')
        ax_sig.legend(fontsize=9, Frameon= False)
        ax_sig.minorticks_on()
        ax_sig.yaxis.set_ticks_position('both')
        ax_sig.xaxis.set_ticks_position('both')
        ax_sig.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
        ax_sig.tick_params(axis='both', which='minor', length=3, width=1)

        ax_res.plot(z_array, pred[idx] - true[idx], color='C3')
        ax_res.axhline(0, color='k', lw=0.5)
        ax_res.set_xlabel('$1+z$')
        ax_res.minorticks_on()
        ax_res.yaxis.set_ticks_position('both')
        ax_res.xaxis.set_ticks_position('both')
        ax_res.tick_params(axis='both', which='major', labelsize=20, length=6, width=1)
        ax_res.tick_params(axis='both', which='minor', length=3, width=1)

    axes[0, 0].set_ylabel(r'$T_{21}$ (mK)')
    axes[1, 0].set_ylabel('Residual (mK)')
    fig.tight_layout()
    fig.savefig(os.path.join(savepath, 'quality.pdf'))
    return None