import os
from datetime import datetime
import jax.numpy as jnp

banner_1 = """\n\033[94m
         ██╗███████╗███╗   ███╗██████╗ ██╗   ██╗
         ██║██╔════╝████╗ ████║██╔══██╗╚██╗ ██╔╝
         ██║█████╗  ██╔████╔██║██████╔╝ ╚████╔╝ 
    ██   ██║██╔══╝  ██║╚██╔╝██║██╔═══╝   ╚██╔╝  
    ╚█████╔╝███████╗██║ ╚═╝ ██║██║        ██║   
     ╚════╝ ╚══════╝╚═╝     ╚═╝╚═╝        ╚═╝   
     Copyright (c) 2026, Shikhar Mittal. All rights reserved.
     \033[00m\n"""

banner_2 = """\n
         ██╗███████╗███╗   ███╗██████╗ ██╗   ██╗
         ██║██╔════╝████╗ ████║██╔══██╗╚██╗ ██╔╝
         ██║█████╗  ██╔████╔██║██████╔╝ ╚████╔╝ 
    ██   ██║██╔══╝  ██║╚██╔╝██║██╔═══╝   ╚██╔╝  
    ╚█████╔╝███████╗██║ ╚═╝ ██║██║        ██║   
     ╚════╝ ╚══════╝╚═╝     ╚═╝╚═╝        ╚═╝   
     Copyright (c) 2026, Shikhar Mittal. All rights reserved.
     \n"""

def print_banner():
    print(banner_1)
    return None


def _section(title, width=60):
    return f"\n{'-' * width}\n{title}\n{'-' * width}"

def write_summary(cfg, evr=None, stats=None, timing=None):
    """Write a human-readable run summary to summary.txt."""
    sumfile = os.path.join(cfg['output_direc'], "summary.txt")

    key_width = max(len(k) for k in cfg)
    cfg_lines = "\n".join(f"  {k:<{key_width}} : {v}" for k, v in cfg.items())

    parts = [
        banner_2,
        f"Run at: {datetime.now():%Y-%m-%d %H:%M:%S}",
        _section("Configuration"),
        cfg_lines,
    ]
    if evr is not None:
        parts += [_section("Preprocessing"),
                  f"  Explained variance : {evr:.5f}"]
    if timing is not None:
        parts += [
            _section("Timing"),
            f"  Total                   : {timing['total']:.1f} s",
            f"  First epoch (incl JIT)  : {timing['first_epoch']:.2f} s",
            f"  Steady-state per epoch  : {timing['steady_state_per_epoch']:.3f} s",
        ]
    if stats is not None:
        parts += [
            _section("Test-set per-sample RMSE [mK]"),
            f"  mean : {stats['mean']:.4g}",
            f"  95th : {stats['p95']:.4g}",
            f"  max  : {stats['max']:.4g}",
        ]
    parts.append("")   # trailing newline

    with open(sumfile, "w") as f:
        f.write("\n".join(parts))

    return None


def _to_jax(k, v):
    if k == 'logs':
        return jnp.asarray(v, dtype=bool)
    if k == 'param_names':
        return [str(x) for x in v]          # keep as Python strings — NOT a JAX array
    return jnp.asarray(v, dtype=jnp.float32)

def _cast(k, v):
    if k == 'logs':        return jnp.asarray(v, dtype=bool)
    if k == 'param_names': return [str(x) for x in v]
    return jnp.asarray(v, dtype=jnp.float32)