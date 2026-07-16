.. _detexp:

In-depth usage
==============

General comments
----------------

In ``jems21`` all configuration settings for preprocessing your data and neural network architecture are provided through a dictionary (``cfg``). I have designed the package in such a manner that all the functions from loading to postprocessing can be accessed through the :func:`pipeline`. Once this is done, you can make new predictions using the module :mod:`predict`. Check out the `example <https://github.com/shikharmittal04/jems21/tree/master/example>`_ folder which has a small dataset and a tutorial notebook to help you get started. In the following sections let us go through each of the steps one-by-one.

Dataset and Pre-processing
--------------------------

The first step is to provide the full path to the file holding your parameters, redshift and the signals. Use the dict keyword ``path_to_dataset`` for this. The file should be an hdf5 (.h5 format) file which contains a pandas dataframe of parameters (shape: :math:`N_{\mathrm{samp}}\times N_{\mathrm{p}}`), redshifts (**should be in decreasing order**; shape: :math:`N_{z}`), and finally an array of the global signals (**also in decreasing order**, shape: :math:`N_{\mathrm{samp}}\times N_{z}`). Here :math:`N_{\mathrm{samp}}` is the number of samples in your dataset, :math:`N_{\mathrm{p}}` is the number of parameters, and :math:`N_{z}` is the number of redshift points.

Internally, the code uses the following set of command to read input

.. code:: python

    import h5py
    import pandas as pd

    with h5py.File(path_to_dataset, "r") as f:
        # Parameter table
        params_df = pd.DataFrame.from_records(f["params_df"][:])

        # Redshift grids
        one_plus_z = f["one_plus_z"][:]

        # 21-cm signal
        T21 = f["T21"][:]

This will give you a sense of how to structure your .h5 file.

Next, you want to do some preprocess of your data before training:

    [I] split your data into training, validation and test sets. This is done by providing the split ratio through the dict keyword ``split_ratio``. For example, if you want to split your data into 80% training, 10% validation and 10% test sets, you can set ``split_ratio=(0.8, 0.1, 0.1)``.
    
    [II] as you would typically have large number of redshift points, we do dimensionality reduction on the signals by performing a principal component analysis (PCA). Provide your choice of the number of principal components through the dict keyword ``n_comp``.

    [III] finally, there might be some parameters (such as minimum virial temperature) in your model that have a very wide range of values. In such cases, I would recommended to log-transforming them before training. This can be done by providing an ordered list (length equal to the number of parameters, :math:`N_{\mathrm{p}}`) of bool values. For example, in `ECHO21 <https://github.com/shikharmittal04/echo21>`_ we have five astrophysical parameters :math:`f_{\mathrm{Ly}}, f_{\mathrm{X}}, w, f_{\mathrm{esc}}`, and :math:`T^{\mathrm{min}}_{\mathrm{vir}}`. I typically adopt log-scale for all parameters except :math:`w` in which case I would have ``logs = [True, True, False, True, True]``. Use the dict keyword ``logs`` for this.

All your preprocessing (and later the trained emulator) will be saved in the directory provided through the dict keyword ``output_direc``.

To run this function set the keyword argument ``load_and_preprocess=True``.

Training
--------

Once you have preprocessed your data, you can train your emulator. The architecture of the neural network is a simple feed-forward fully connected network. You can provide the number of hidden layers and the number of neurons in each layer through the dict keyword ``hidden_sizes``. For example, if you want to have 4 hidden layers with 512 neurons in each layer, you can set ``hidden_sizes=(512,) * 4``. Other settings for training include the number of epochs (``n_epochs``), batch size (`batch_size`), and learning rate (``learning_rate``). Finally, you can set a random seed for reproducibility through the dict keyword ``seed``.

Once the training is done, the trained emulator will be saved in the directory provided through ``output_direc``. You can also choose to load a previously trained emulator by setting ``train_and_save=False`` and ``load_and_preprocess=False`` (if you have already preprocessed your data).

To run this function set the keyword argument ``train_and_save=True``.

Post-processing
---------------

Once you have a trained emulator, you can use it to make predictions for the global 21-cm signal for any set of parameters within the range of your training data. You can also do some diagnostics to evaluate the performance of your emulator. The code will generate three figures in the ``output_direc`` directory: (i) a histogram of RMSE on test data set, (ii) a plot showing the training and validation loss as a function of epochs, and (iii) a plot showing the predicted vs true signals.

To run this function set the keyword argument ``postprocess=True``.


Understanding the Outputs
-------------------------

The output directory (``output_direc``) will contain 8 files.

1. ``emulator.pkl``: is the single most important output of this code. It is a pickle file, a dictionary, containing the trained neural network parameters, architecture, training & validation loss histories, etc. To load this file use the function :func:`load_emulator` from the :mod:`io` module.

2. ``preprocessing_params.npz``: contains the standardisation constants, PCA components of signal, and log-transformation bool list. If you ever need to load this file yourself, use the function :func:`load_preprocessing_params`.

3. ``preprocessed_data.npz``: is a dictionary of seven arrays, namely parameter training, validation and test sets, similarly for signal, and finally the redshift array.

4. ``summary.txt``: is a simple text file that gives a summary of run including the input parameters. (There would also be a ``summary.json`` file but you can ignore that).

5. ``loss.pdf``, ``error_dist.pdf``, and ``quality.pdf``: are the three diagnostic plots described in the previous section.

Making Predictions
------------------

Now that you have a trained emulator, you can use it to make predictions for the global 21-cm signal for any set of parameters within the range of your training data. To do this, you can use the :class:`Predictor` class from the :mod:`predict` module. This class loads the trained emulator from disk and provides a convenient interface for making predictions on new parameter sets and redshifts. **To make predctions you no longer need other files generated during the training; only ``emulator.pkl`` file is required.**

*Few points to note*:

1. The redshift array can be in increasing or decreasing order, the code will handle it internally. However, they should be :math:`1+z` and not :math:`z`. The predicted signal will be returned in the same order of redshifts as the input redshift array.

2. The parameter set can be an array as well as a dictionary. Dictionaries are useful if you want to plug the emulator into `BlackJAX-NS <https://github.com/handley-lab/blackjax>`_ which requires the parameter set to be a dictionary. In this case, the keys of the dictionary should be the same as the column names in your input dataset.

3. The predictor can handle both single parameter sets and batches of parameter sets. In the case of batches, the input parameter array should have shape :math:`N_{\mathrm{batch}}\times N_{\mathrm{p}}` and the output predicted signal will have shape :math:`N_{\mathrm{batch}}\times N_{z}`. If your parameter set is a dictionary, all keys should be arrays of shape :math:`N_{\mathrm{batch}}`.

Here is an example code snippet to illustrate how to use the :class:`Predictor` class to make predictions with your trained emulator. See also the example notebook in the `example <https://github.com/shikharmittal04/jems21/tree/master/example>`_ directory.

.. code:: python

    from jems21 import predict
    emu = predict.Predictor(output_direc='path/to/your/output/directory/where/emulator.pkl/is/saved/')

    # --- example parameter set (corresponds to fLy, fX, wX, fesc, Tmin_vir) ---
    params = jnp.array([1.0, 0.1, 1.5, 0.01, 1e4])

    # --- example redshift array (can be in increasing order as well) ---
    one_plus_z = jnp.linspace(30, 5, 100)

    # --- make prediction ---
    pred_signal = emu(params, one_plus_z)

    #That's it!