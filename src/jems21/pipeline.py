'''
Pipeline
========

This module contains the main pipeline function for running the full emulation workflow.
The main function is :func:`pipeline`, which orchestrates the entire process from loading raw data, preprocessing, training the emulator, saving the results, and postprocessing for evaluation and visualization. The pipeline is designed to be flexible, allowing users to run specific stages independently or the full workflow end-to-end.
'''

from .preprocess import preprocess
from .training import train_emulator
from .io import get_raw_data, save_emulator, load_emulator, load_preprocessed_data, load_preprocessing_params
from .utils import *
from .postprocess import *

default_cfg = dict(
   n_comp       = 30,
   split_ratio  = (0.8, 0.1, 0.1),
   hidden_sizes = (512,) * 4,
   n_epochs     = 200,
   batch_size   = 16,
   learning_rate= 1e-3,
   wd           = 1e-4,
   seed         = 0,
   patience     = 50,
   eps_w        = 5,
   output_direc     = 'path/to/save/emulator',
   path_to_dataset  = 'path/to/raw/data',
   logs         = None
)

def pipeline(cfg, load_and_preprocess=True, train_and_save=True, postprocess = True):
    '''
    Run the full pipeline: get data, preprocess, train, save, and postprocess.
    
    Arguments
    ---------
    cfg: dict
        Configuration dictionary containing all necessary parameters and paths. E.g.:
        ``cfg = dict(n_comp = 10, split_ratio = (0.8, 0.1, 0.1), logs = [True, False, False], hidden_sizes = (8, 8), n_epochs = 200, batch_size = 16, learning_rate=1e-3, wd=1e-4, seed=0, patience=50, eps_w=5, output_direc = 'path/to/save/emulator', path_to_dataset = 'path/to/raw/data')``

        For ``path_to_dataset``, see API of :func:`get_raw_data`.

        For ``n_comp``, ``split_ratio``, ``logs``, and ``output_direc``, see API of :func:`preprocess`.
        
        For ``hidden_sizes``, ``n_epochs``, ``batch_size``, ``learning_rate``, ``wd``, ``seed``, ``patience``, and ``eps_w``, see API of :func:`train_emulator`.
    
    load_and_preprocess: bool
        Load the data and preprocess (such as standardisation). Default: ``True``
    
    train_and_save: bool
        Start the training and save the results. Default: ``True``

    postprocess: bool
        Generate figures of loss history, error distribution, etc. Default: ``True``
    '''
    print_banner()

    #Replace missing keys in cfg with defaults
    for key, value in default_cfg.items():
        if key not in cfg:
            cfg[key] = value

    if load_and_preprocess:
        params, signal, one_plus_z, param_names = get_raw_data(cfg['path_to_dataset'])
        train_val_test_data, scaling_params, evr = preprocess(params, signal, one_plus_z, param_names, n_comp=cfg['n_comp'], output_direc=cfg['output_direc'], split_ratio=cfg['split_ratio'], logs = cfg['logs'])
        update_summary(cfg['output_direc'], 'configuration', cfg)
        update_summary(cfg['output_direc'], 'preprocessing', {'explained_variance': float(evr), 'param_names': list(param_names), 'total np.of models': np.shape(params)[0]})
    else:
        train_val_test_data = load_preprocessed_data(cfg['output_direc'])
        scaling_params = load_preprocessing_params(cfg['output_direc'])
        one_plus_z = train_val_test_data['one_plus_z']


    if train_and_save:
        emulator, tr_hist, val_hist, timing = train_emulator(
            train_val_test_data, scaling_params,
            hidden_sizes=cfg['hidden_sizes'], n_epochs=cfg['n_epochs'], batch_size=cfg['batch_size'], learning_rate=cfg['learning_rate'], wd=cfg['wd'], seed=cfg['seed'], patience=cfg['patience'], eps_w=cfg['eps_w'])

        save_emulator(cfg['output_direc'], emulator, hidden_sizes=cfg['hidden_sizes'],
                        tr_hist=tr_hist, val_hist=val_hist, timings=timing, one_plus_z=one_plus_z)

        update_summary(cfg['output_direc'], 'timing', {
        'total_s':                  round(timing['total'], 1),
        'first_epoch_s':            round(timing['first_epoch'], 2),
        'steady_state_s_per_epoch': round(timing['steady_state_per_epoch'], 3),
        'epochs_run':               len(tr_hist),
        })

    if postprocess:
        if train_and_save is False:
            emulator, meta = load_emulator(cfg['output_direc'])
            tr_hist = meta['tr_hist']
            val_hist= meta['val_hist']
            one_plus_z= meta['one_plus_z']

        rmse, stats, pred, true = compute_test_errors(emulator, train_val_test_data['params_te'], train_val_test_data['signal_te'])

        print("Test-set per-sample RMSE (mK):")
        print(f"  mean = {stats['mean']:.4g}")
        print(f"  95th = {stats['p95']:.4g}")
        print(f"  max  = {stats['max']:.4g}\n")

        plot_losses(tr_hist, val_hist, cfg['output_direc'])
        plot_error_histogram(rmse, stats, cfg['output_direc'])
        plot_representative_signals(rmse, stats, pred, true, one_plus_z, cfg['output_direc'])

        update_summary(cfg['output_direc'], 'test_errors_mK', {
        'mean': stats['mean'], 'p95': stats['p95'], 'max': stats['max'],
        })
        
    return None

