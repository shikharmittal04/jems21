'''
Model
=====

This module contains the definition of the emulator model, which is a feedforward neural network implemented using FLAX. The main class is :class:`Emulator`, which takes in physical parameters and outputs the predicted 21-cm signal.
'''

import jax
import jax.numpy as jnp
from flax import nnx


class Emulator(nnx.Module):
    '''
    Arguments
    ---------
    n_in: int
        Number of parameters (e.g. astrophysical parameters).

    n_out: int
        Number of PCA components.

    hidden_sizes: tuple
        A tuple of nodes in the hidden layers.
    
    scaling_params: dict
        A dictionary of z-score standardisation constants for parameters and signals. Also, the PCA components and mean. It should also contain a boolean mask for which parameters to log-transform before standardisation.

    Return
    ------
    float
        Predicted :math:`T_{21}` for each redshift bin. Shape is (n_samples, n_z).
    '''
    def __init__(self, n_in, n_out, hidden_sizes, scaling_params, *, activation=jax.nn.silu, rngs: nnx.Rngs):
        # --- trainable network ---
        sizes = [n_in, *hidden_sizes]
        self.hidden = nnx.data([nnx.Linear(sizes[i], sizes[i + 1], rngs=rngs) for i in range(len(hidden_sizes))])
        
        self.out = nnx.Linear(hidden_sizes[-1], n_out, rngs=rngs)
        self.activation = activation

        # --- frozen preprocessing constants (non-trainable; nnx.Variable, not nnx.Param) ---
        self.params_mean        = nnx.Variable(scaling_params['params_mean'])
        self.params_scale       = nnx.Variable(scaling_params['params_scale'])
        self.pca_components     = nnx.Variable(scaling_params['pca_components'])
        self.pca_mean           = nnx.Variable(scaling_params['pca_mean'])
        self.pcaed_signal_mean  = nnx.Variable(scaling_params['pcaed_signal_mean'])
        self.pcaed_signal_scale = nnx.Variable(scaling_params['pcaed_signal_scale'])
        self.log_mask           = nnx.Variable(scaling_params['logs'])
        self.param_names = tuple(str(x) for x in scaling_params['param_names'])   # static, hashable
        return None

    def _network(self, x):
        for layer in self.hidden:
            x = self.activation(layer(x))
        return self.out(x)

    def _from_coeffs(self, std_coeffs):
        coeffs = std_coeffs * self.pcaed_signal_scale + self.pcaed_signal_mean
        return coeffs @ self.pca_components + self.pca_mean

    def __call__(self, params):
        """
        Full pipeline: raw physical params -> T21(z) in physical units.
        
        Arguments
        ---------
        params: jax.numpy array
            Array of shape (n_samples, n_parameters) containing the input parameters in physical units.
        
        Returns
        -------
        jax.numpy array
            Array of shape (n_samples, n_z) containing the predicted :math:`T_{21}` values in physical units.
        
        """
        x = jnp.where(self.log_mask, jnp.log10(params), params)
        x = (x - self.params_mean) / self.params_scale
        return self._from_coeffs(self._network(x))


def loss_func(model, params, T21_true, eps_w=5):
    """
    Weighted Loss function. Weights are proportional to the absolute value of :math:`T_{21}`, which gives more importance to epochs where the signal is stronger.

    Arguments
    ---------
    model: Emulator
        The emulator model.

    params: jax.numpy array
        Parameter array.

    T21_true: jax.numpy array
        True T21.

    eps_w: float
        A small constant added to the weights to prevent them from being zero when :math:`T_{21}` vanishes. Default is 5 mK.

    Return
    ------
    float
        Weighted MSE loss in physical units (mK).
    """
    T21_pred = model(params)
    w   = jnp.abs(T21_true) + eps_w
    err = T21_pred - T21_true
    wmse = (w * err**2).sum(-1) / w.sum(-1)
    return wmse.mean()
