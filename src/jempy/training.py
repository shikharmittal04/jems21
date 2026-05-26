import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np

from .model import Emulator, weighted_loss


@nnx.jit
def _train_step(emulator, optimizer, params, T21):
    loss, grads = nnx.value_and_grad(weighted_loss, wrt=nnx.Param)(emulator, params, T21)
    optimizer.update(emulator, grads)
    return loss


def train_emulator(train_val_test_data, scaling_params, *, hidden_sizes = (512,) * 4,  n_epochs=200, batch_size=16, learning_rate=1e-3, seed=0, log_every=10):
    """
    Train an Emulator and return (model, tr_history, val_history).

    `scaling_params` is a dict of the six scaling arrays from your
    `load_preprocessing_params`. Bundling them keeps the signature short.
    """
    params_tr = train_val_test_data['params_tr']
    signal_tr = train_val_test_data['signal_tr']
    params_val  = train_val_test_data['params_val']
    signal_val = train_val_test_data['signal_val']

    n_in  = params_tr.shape[-1]
    n_out = scaling_params['pca_components'].shape[0]

    emulator = Emulator(n_in=n_in, n_out=n_out, hidden_sizes=hidden_sizes, scaling_params=scaling_params, rngs=nnx.Rngs(seed))

    n_train = params_tr.shape[0]
    total_steps = n_epochs * (n_train // batch_size)
    schedule = optax.cosine_decay_schedule(init_value=learning_rate, decay_steps=total_steps)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate=schedule))
    optimizer = nnx.Optimizer(emulator, tx, wrt=nnx.Param)

    tr_history, val_history = [], []
    key = jax.random.PRNGKey(seed)
    for epoch in range(n_epochs):
        key, sub = jax.random.split(key)
        perm = jax.random.permutation(sub, n_train)

        losses = []
        for i in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            losses.append(_train_step(emulator, optimizer,
                                      params_tr[idx], signal_tr[idx]))

        tr_loss  = float(jnp.mean(jnp.stack(losses)))
        val_loss = float(weighted_loss(emulator, params_val, signal_val))
        tr_history.append(tr_loss)
        val_history.append(val_loss)

        if (epoch + 1) % log_every == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d}  train={tr_loss:.4e}  val={val_loss:.4e}")

    return emulator, np.asarray(tr_history), np.asarray(val_history)