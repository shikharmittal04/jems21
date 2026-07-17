"""Smoke test: verifies the installed environment can import and run jems21's core stack."""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import flax
import optax
import numpy as np


def test_imports():
    import jems21
    assert jems21.__version__


def test_jax_backend_runs():
    x = jnp.arange(5.0)
    y = jax.jit(lambda a: a * 2)(x)
    np.testing.assert_allclose(np.asarray(y), np.array([0, 2, 4, 6, 8]))


def test_flax_optax_compatible():
    from flax import nnx
    import optax

    model = nnx.Linear(3, 2, rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)

    x = jnp.ones((4, 3))

    @nnx.jit
    def train_step(model, optimizer, x):
        def loss_fn(model):
            return jnp.mean(model(x) ** 2)
        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    loss = train_step(model, optimizer, x)
    assert jnp.isfinite(loss)
