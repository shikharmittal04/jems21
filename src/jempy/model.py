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

    Return
    ------
    float
      Predicted T21 for each redshift bin. Shape is (n_samples, n_z).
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
        return None

    def _network(self, x_n):
        for layer in self.hidden:
            x_n = self.activation(layer(x_n))
        return self.out(x_n)

    def _from_coeffs(self, std_coeffs):
        coeffs = std_coeffs * self.pcaed_signal_scale + self.pcaed_signal_mean
        return coeffs @ self.pca_components + self.pca_mean

    def __call__(self, params):
        """Full pipeline: raw physical params -> T21(z) in physical units."""
        x_n = (params - self.params_mean) / self.params_scale
        return self._from_coeffs(self._network(x_n))


def weighted_loss(model, params, T21_true, eps_w=1e-3):
    """
    Weighted Loss function. Weights are proportional to the absolute value of T21, which gives more importance to epochs where the signal is stronger.

    Arguments
    ---------
    model: Emulator
        The emulator model.

    params: jax.numpy array
        Parameter array.

    T21_true: jax.numpy array
        True T21.

    Return
    ------
    float
        Weighted MSE loss in physical units (K or mK accordingly as T21 is in K or mK).
    """
    T21_pred = model(params)
    w   = jnp.abs(T21_true) + eps_w
    err = T21_pred - T21_true
    wmse = (w * err**2).sum(-1) / w.sum(-1)
    return wmse.mean()
