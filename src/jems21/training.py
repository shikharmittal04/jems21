'''
Training
========

This module contains the training loop for the emulator. The main function is :func:`train_emulator`, which trains the emulator and returns the trained model along with training history and timing information.
'''
import time
import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
from tqdm.auto import tqdm
from .model import Emulator, loss_func


@nnx.jit
def _train_step(emulator, optimizer, params, T21, eps_w=5.0):
    loss, grads = nnx.value_and_grad(loss_func)(emulator, params, T21, eps_w)
    optimizer.update(emulator, grads)
    return loss


def train_emulator(train_val_test_data, scaling_params, *, hidden_sizes = (512,) * 4,  n_epochs=200, batch_size=16, learning_rate=1e-3, wd=1e-4, seed=0, patience=50, eps_w=5):
    """
    Train the emulator.

    Arguments
    ---------
    train_val_test_data: dict
        A dict containing the training and validation data, with keys 'params_tr', 'signal_tr', 'params_val', 'signal_val'. All are JAX arrays.
    
    scaling_params: dict
        A dict containing the six scaling (JAX) arrays.
    
    hidden_sizes: tuple
        The architecture of the hidden layers, e.g. (512, 512, 512, 512).
    
    n_epochs: int
        Number of training epochs.
    
    batch_size: int
        Training batch size.
    
    learning_rate: float
        Initial learning rate for the Adam optimizer.
    
    wd: float
        Weight decay for the AdamW optimizer.

    seed: int
        Random seed for reproducibility.

    patience: int
        Number of epochs to wait for improvement in validation loss before early stopping.

    eps_w: float
        A small constant added to the weights to prevent them from being zero when :math:`T_{21}` vanishes. Default is 5 mK.
    
    Returns
    -------
    tuple
        (emulator, tr_history, val_history, timing) where ``emulator`` is the trained Emulator object, and ``tr_history`` and ``val_history`` are numpy arrays containing the training and validation loss (in mK) history over epochs. ``timing`` is a dictionary containing timing information.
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
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=schedule, weight_decay=wd))
    optimizer = nnx.Optimizer(emulator, tx, wrt=nnx.Param)

    tr_history, val_history = [], []
    key = jax.random.PRNGKey(seed)

    #epoch_times will record the time taken for each epoch. t_start marks the start of timer.
    epoch_times = []
    t_start = time.perf_counter()

    best_val   = float('inf')
    best_state = None
    no_improve = 0
    
    epoch_iter = tqdm(range(n_epochs), desc="Indoctrinating", disable=False)
    for epoch in epoch_iter:
        t0 = time.perf_counter()

        key, sub = jax.random.split(key)
        perm = jax.random.permutation(sub, n_train)

        losses = []
        for i in range(0, n_train - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            losses.append(_train_step(emulator, optimizer,
                                      params_tr[idx], signal_tr[idx], eps_w=eps_w))

        tr_loss  = float(jnp.mean(jnp.stack(losses)))
        val_loss = float(loss_func(emulator, params_val, signal_val, eps_w=eps_w))
        tr_history.append(tr_loss)
        val_history.append(val_loss)

        if val_loss < best_val:
            best_val   = val_loss
            _, current_state, _ = nnx.split(emulator, nnx.Param, ...)        # snapshot at best epoch
            best_state    = nnx.to_pure_dict(current_state)
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
        epoch_times.append(time.perf_counter() - t0)

        #This will update losses in realtime. 
        epoch_iter.set_postfix(trn = f"{tr_loss:.3e}", val = f"{val_loss:.3e}")


    total_time   = time.perf_counter() - t_start
    first_epoch  = epoch_times[0]                          # includes JIT compilation
    steady_state = float(np.mean(epoch_times[1:])) if len(epoch_times) > 1 else first_epoch

    print(f"\nTotal wall time:                {total_time:.1f} s")
    print(f"First epoch (including JIT compile): {first_epoch:.2f} s")
    print(f"Steady-state per epoch:          {steady_state:.3f} s "f"(±{np.std(epoch_times[1:]):.3f})\n")

    timing = {
    'total': total_time,
    'first_epoch': first_epoch,
    'steady_state_per_epoch': steady_state,
    'epoch_times': np.asarray(epoch_times),
    }

    graphdef, abstract_params, scaling_state = nnx.split(emulator, nnx.Param, ...)
    nnx.replace_by_pure_dict(abstract_params, best_state)
    emulator = nnx.merge(graphdef, abstract_params, scaling_state)

    return emulator, np.asarray(tr_history), np.asarray(val_history), timing
