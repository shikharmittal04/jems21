from .preprocess import preprocess
from .training import train_emulator
from .io import get_raw_data, save_emulator, load_emulator, load_preprocessed_data, load_preprocessing_params
from .utils import print_banner

default_cfg = dict(
   n_comp       = 30,
   split_ratio  = (0.8, 0.1, 0.1),
   hidden_sizes = (512,) * 4,
   n_epochs     = 200,
   batch_size   = 16,
   learning_rate=1e-3,
   seed=0,
   filepath     = 'path/to/save/emulator',
   data_direc   = 'path/to/raw/data',
)

def pipeline(cfg, load_and_preprocess=True, train_and_save=True):
    '''
    Run the full pipeline: get data, preprocess, train, save.
    
    Arguments
    ---------
    cfg: dict
        Configuration dictionary containing all necessary parameters and filepaths. E.g.:
        cfg = dict(n_comp = 10, split_ratio = (0.8, 0.1, 0.1), hidden_sizes = (8, 8), n_epochs = 200, batch_size = 16, learning_rate=1e-3, seed=0, log_every=10, filepath = 'path/to/save/emulator', data_direc = 'path/to/raw/data')

        For `data_direc`, see API of :func:`get_raw_data`.

        For `n_comp`, `split_ratio`, and `filepath`, see API of :func:`preprocess`.
        
        For `hidden_sizes`, `n_epochs`, `batch_size`, `learning_rate`, `seed`, and `log_every`, see API of :func:`train_emulator`.
    '''
    print_banner()
    
    #Replace missing keys in cfg with defaults
    for key, value in default_cfg.items():
        if key not in cfg:
            cfg[key] = value

    if load_and_preprocess:
        params, signal = get_raw_data(cfg['data_direc'])
        train_val_test_data, scaling_params = preprocess(params, signal, n_comp=cfg['n_comp'], filepath=cfg['filepath'], split_ratio=cfg['split_ratio'])
    else:
        train_val_test_data = load_preprocessed_data(cfg['filepath'])
        scaling_params = load_preprocessing_params(cfg['filepath'])


    if train_and_save:
        emulator, tr_hist, val_hist = train_emulator(
            train_val_test_data, scaling_params,
            hidden_sizes=cfg['hidden_sizes'], n_epochs=cfg['n_epochs'], batch_size=cfg['batch_size'], learning_rate=cfg['learning_rate'], seed=cfg['seed'], log_every=cfg['log_every'])

        save_emulator(emulator, cfg['filepath'],
                        hidden_sizes=cfg['hidden_sizes'],
                        tr_history=tr_hist, val_history=val_hist,
                        metadata={'data_source': cfg['data_direc']})
    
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
        Predicted signal in shape (n_samples, n_redshifts), in physical units (K or mK).
    '''
    emulator, _ = load_emulator(cfg['filepath'])
    signal = emulator(params)
    
    raise signal