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
   learning_rate=1e-3,
   wd           = 1e-4,
   seed=0,
   patience=50,
   filepath     = 'path/to/save/emulator',
   data_direc   = 'path/to/raw/data',
   logs         = None
)

def pipeline(cfg, load_and_preprocess=True, train_and_save=True, postprocess = True):
    '''
    Run the full pipeline: get data, preprocess, train, save, and postprocess.
    
    Arguments
    ---------
    cfg: dict
        Configuration dictionary containing all necessary parameters and filepaths. E.g.:
        ``cfg = dict(n_comp = 10, split_ratio = (0.8, 0.1, 0.1), logs = [True, False, False], hidden_sizes = (8, 8), n_epochs = 200, batch_size = 16, learning_rate=1e-3, wd=1e-4, seed=0, patience=50, filepath = 'path/to/save/emulator', data_direc = 'path/to/raw/data')``

        For ``data_direc``, see API of :func:`get_raw_data`.

        For ``n_comp``, ``split_ratio``, ``logs``, and ``filepath``, see API of :func:`preprocess`.
        
        For ``hidden_sizes``, ``n_epochs``, ``batch_size``, ``learning_rate``, ``wd``, ``seed``, and ``patience``, see API of :func:`train_emulator`.
    
    load_and_preprocess: bool
        Load the data and preprocess (such as standardisation). Default: True
    
    train_and_save: bool
        Start the training and save the results. Default: True

    postprocess: bool
        Generate figures of losses, error distribution, etc. Default: True
    '''
    print_banner()

    #Replace missing keys in cfg with defaults
    for key, value in default_cfg.items():
        if key not in cfg:
            cfg[key] = value

    if load_and_preprocess:
        params, signal, one_plus_z = get_raw_data(cfg['data_direc'])
        train_val_test_data, scaling_params, PEV = preprocess(params, signal, one_plus_z, n_comp=cfg['n_comp'], filepath=cfg['filepath'], split_ratio=cfg['split_ratio'], logs = cfg['logs'])
    else:
        train_val_test_data = load_preprocessed_data(cfg['filepath'])
        scaling_params = load_preprocessing_params(cfg['filepath'])
        one_plus_z = train_val_test_data['one_plus_z']


    if train_and_save:
        emulator, tr_hist, val_hist, timing = train_emulator(
            train_val_test_data, scaling_params,
            hidden_sizes=cfg['hidden_sizes'], n_epochs=cfg['n_epochs'], batch_size=cfg['batch_size'], learning_rate=cfg['learning_rate'], wd=cfg['wd'], seed=cfg['seed'], patience=cfg['patience'])

        save_emulator(cfg['filepath'], emulator, hidden_sizes=cfg['hidden_sizes'],
                        tr_hist=tr_hist, val_hist=val_hist, timings=timing, one_plus_z=one_plus_z)
    
    if postprocess:
        if train_and_save is False:
            emulator, meta = load_emulator(cfg['filepath'])
            tr_hist = meta['tr_hist']
            val_hist= meta['val_hist']
            one_plus_z= meta['one_plus_z']

        rmse, stats, pred, true = compute_test_errors(emulator, train_val_test_data['params_te'], train_val_test_data['signal_te'])

        print("Test-set per-sample RMSE (mK):")
        print(f"  mean = {stats['mean']:.4g}")
        print(f"  95th = {stats['p95']:.4g}")
        print(f"  max  = {stats['max']:.4g}\n")

        plot_losses(tr_hist, val_hist, cfg['filepath'])
        plot_error_histogram(rmse, stats, cfg['filepath'])
        plot_representative_signals(rmse, stats, pred, true, one_plus_z, cfg['filepath'])

    write_summary(
    cfg,
    PEV=PEV if load_and_preprocess else None,
    stats=stats if postprocess else None,
    timing=timing if train_and_save else None,
    )
    return None

def predict(cfg, params):
    '''
    Predict the signal for given parameters using the trained emulator.

    Arguments
    ---------
    params: jax array
        Input parameters for which to predict the signal, in shape (n_samples, n_parameters).
    
    Returns
    -------
    jax array
        Predicted signal in shape (n_samples, n_redshifts), in physical units (mK).
    '''
    emulator, _ = load_emulator(cfg['filepath'])
    signal = emulator(params)
    
    return signal
