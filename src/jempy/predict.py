# jempy/predict.py
import jax
import jax.numpy as jnp
from .io import load_emulator

class Predictor:
    """Load a trained emulator once, then predict at native or arbitrary redshifts."""
    def __init__(self, output_direc):
        '''
        Load the trained emulator from disk.

        Arguments
        ---------
        output_direc: str
            Path to the directory containing all outputs, including the trained emulator and preprocessing parameters.
        '''
        self.emulator, meta = load_emulator(output_direc)     # loaded ONCE
        native = jnp.asarray(meta['one_plus_z'])
        assert native[0] > native[-1], "native redshift grid must be descending"
        self._one_plus_z = native[::-1]
        
        self.param_names = self.emulator.param_names
        return None
    
    def __call__(self, params, one_plus_z=None):
        '''
        Predict the 21-cm signal for given parameters and redshifts.
        
        Arguments
        ---------
        params : array or dict
            Parameters for the emulator. It can be 1D (n_parameters,) or 2D (n_samples, n_parameters).
        
        one_plus_z : float, optional
            Redshifts (:math:`1+z`) for which to predict the signal. Default is None, which means to predict on the native grid.
        
        Returns
        -------
        signal : jnp.ndarray
            Predicted 21-cm signal. Shape is (n_z,) if input params is 1D, or (n_samples, n_z) if input params is 2D. The redshift grid is determined by `one_plus_z` argument.
        '''
        if isinstance(params, dict):
            params = jnp.stack([params[k] for k in self.param_names], axis=-1)

        signal = self.emulator(params)                    # (..., n_z) on native grid
        if one_plus_z is None:
            return signal
        one_plus_z   = jnp.asarray(one_plus_z)
        sig = signal[..., ::-1]
        interp_one = lambda s: jnp.interp(one_plus_z, self._one_plus_z, s)
        return interp_one(sig) if sig.ndim == 1 else jax.vmap(interp_one)(sig)