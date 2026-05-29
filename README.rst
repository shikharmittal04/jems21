Basics
======

Overview
--------

:Name: JAX-based EMulator in PYthon
:Author: `Shikhar Mittal <https://sites.google.com/view/shikharmittal/home>`_
:Paper: `Mittal et al (2026) <https://doi.org/10.1093/rasti/rzag001>`_
:Documentation: `jempy.readthedocs.io <https://jempy.readthedocs.io/en/latest/index.html>`_

Why do you need this code?
--------------------------

``JEMPy`` is a JAX-based emulator for the global 21-cm signal. It is designed to be fast, accurate, and easy to use. It can be used to quickly generate predictions for the global 21-cm signal for a wide range of astrophysical and cosmological parameters. This makes it a valuable tool for interpreting current and future observations of the global 21-cm signal, and for exploring the physics of the early universe.

Read more about it in the paper `Mittal et al (2026) <https://doi.org/10.1093/rasti/rzag001>`_.

Installation and requirements
-----------------------------

This package can be installed as

.. code:: bash

   pip install jempy

We recommend working on a Python version > 3.8. Packages required are 

- `numpy <https://pypi.org/project/numpy/>`_ (recommended version 2.1.3)
- `tqdm <https://pypi.org/project/tqdm/>`_ (recommended version 4.67.1)
- `pandas <https://pypi.org/project/pandas/>`_ (recommended version 3.0.1)
- `tables <https://pypi.org/project/tables/>`_ (recommended version 3.11.1)
- `jax <https://pypi.org/project/jax/>`_ (recommended version 0.10.1)
- `flax <https://pypi.org/project/flax/>`_ (recommended version 0.12.7)
- `optax <https://pypi.org/project/optax/>`_ (recommended version 0.2.8)
- `scikit-learn <https://pypi.org/project/scikit-learn/>`_ (recommended version 1.8.0)

Quick start
-----------

The following code more or less captures the main functionalities of this package.

.. code:: python

   from jempy import pipeline

   # --- config ---
   cfg = dict(
   n_comp       = 30,
   split_ratio  = (0.8, 0.1, 0.1),
   hidden_sizes = (256,) * 4,
   n_epochs     = 500,
   batch_size   = 64,
   learning_rate=3e-3,
   wd           = 1e-4,
   seed=0,
   patience=50,
   logs = [False, False, False, False, False, False, False, True, True, False, True, True],
   filepath     = 'your/desired/path/to/outputs/',
   data_direc   = 'path/to/your/data/',
   )

   pipeline(cfg, load_and_preprocess=True, train_and_save=True, postprocess=True)

Save the above code as (say) ``jem.py`` and run it as

.. code:: bash

    python jem.py

Running the above will generate several files in `filepath` which will contain trained emulator. For a more in-depth usage see the documentation.

Documentation
-------------
For more details on the working of the package and understanding the output files refer to the 
`documentation <https://jempy.readthedocs.io/en/latest/index.html>`_.

License and citation
--------------------
The software is free to use on the MIT open-source license. If you use the software then please cite `Mittal et al (2026) <https://doi.org/10.1093/rasti/rzag001>`_.

If the code is used in a project where the author has provided significant scientific input, guidance on methodology, or assistance with interpretation of results, then co-authorship on resulting publications is expected, following standard academic practice.

Users are encouraged to contact the author when using the code for new scientific applications or major projects.