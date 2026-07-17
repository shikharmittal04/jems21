.. image:: https://github.com/shikharmittal04/jems21/actions/workflows/test.yml/badge.svg
   :target: https://github.com/shikharmittal04/jems21/actions/workflows/test.yml

Basics
======

Overview
--------

:Name: JAX-based EMulator for 21-cm signal
:Author: `Shikhar Mittal <https://sites.google.com/view/shikharmittal/home>`_
:Paper: `Mittal et al (2026) <https://doi.org/10.1093/rasti/rzag001>`_
:Documentation: `jems21.readthedocs.io <https://jems21.readthedocs.io/en/latest/index.html>`_

Why do you need this code?
--------------------------

``JEMS21`` is a JAX-based emulator for global 21-cm signal. It is designed to be fast, accurate, and easy to use. It can be used to quickly generate predictions for the global 21-cm signal for a wide range of astrophysical and cosmological parameters. This makes it a valuable tool for interpreting current and future observations of the global 21-cm signal, and for exploring the physics of the early universe.

Read more about it in the paper `Mittal et al (2026) <https://doi.org/10.1093/rasti/rzag001>`_.

Installation and requirements
-----------------------------

This package can be installed as

.. code:: bash

   pip install jems21


Quick start
-----------

The following code more or less captures the main functionalities of this package.

.. code:: python

   from jems21 import pipeline

   # --- config ---
   cfg = dict(
   n_comp       = 30,
   split_ratio  = (0.8, 0.1, 0.1),
   hidden_sizes = (256,) * 4,
   n_epochs     = 500,
   batch_size   = 64,
   learning_rate= 3e-3,
   wd           = 1e-4,
   seed         = 0,
   patience     = 50,
   logs         = None,
   output_direc = 'your/desired/path/to/outputs/',
   path_to_dataset   = 'path/to/your/input/data/',
   )

   pipeline(cfg, load_and_preprocess=True, train_and_save=True, postprocess=True)

Save the above code as (say) ``jem.py`` and run it as

.. code:: bash

    python jem.py

Running the above will generate several files in ``output_direc`` which will contain trained emulator. For a more in-depth usage see the documentation.

Testing your installation
--------------------------

After installing, you can verify that your environment (JAX, Flax, Optax, etc.) is set up correctly by running the test suite:

.. code:: bash

   pip install "jems21[test]"
   pytest

This runs a quick sanity check on the JAX/Flax/Optax stack and executes the tutorial notebook (``example/tutorials.ipynb``) end-to-end.

Documentation
-------------
For more details on the working of the package and understanding the output files refer to the 
`documentation <https://jems21.readthedocs.io/en/latest/index.html>`_.

License and citation
--------------------
The software is free to use on the MIT open-source license. If you use the software then please cite `Mittal et al (2026) <https://doi.org/10.1093/rasti/rzag001>`_.

If the code is used in a project where the author has provided significant scientific input, guidance on methodology, or assistance with interpretation of results, then co-authorship on resulting publications is expected, following standard academic practice.

Users are encouraged to contact the author when using the code for new scientific applications or major projects.