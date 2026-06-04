import os, json
from datetime import datetime
import jax.numpy as jnp

_TITLES = {
    'configuration':  'Configuration',
    'preprocessing':  'Preprocessing',
    'timing':         'Timing',
    'test_errors_mK': 'Test Errors (mK)',
}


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

def update_summary(output_direc, section, data):
    """Update one section of the run summary, preserving all others."""
    path = os.path.join(output_direc, "summary.json")
    summary = {}
    if os.path.exists(path):
        with open(path) as f:
            summary = json.load(f)
    summary[section] = {**data, "_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)   # default=str handles tuples/np types
    _render_txt(output_direc, summary)
    return None

def _render_txt(output_direc, summary):
    parts = [banner_2]
    for section, data in summary.items():
        title = _TITLES.get(section, section.replace('_', ' ').title())
        parts.append(_section(title))
        parts += [f"  {k:<24}: {v}" for k, v in data.items()]
    parts.append("")
    with open(os.path.join(output_direc, "summary.txt"), "w") as f:
        f.write("\n".join(parts))

    return None

def _section(title, width=60):
    return f"\n{'-' * width}\n{title}\n{'-' * width}"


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