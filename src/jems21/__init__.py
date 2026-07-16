# jems21/__init__.py
from .model      import Emulator, loss_func
from .training   import train_emulator
from .io         import save_emulator, load_emulator, load_preprocessed_data, load_preprocessing_params
from .preprocess import preprocess
from .pipeline   import pipeline
from .postprocess import compute_test_errors, plot_losses, plot_error_histogram, plot_representative_signals
from .predict    import Predictor

__version__ = "0.1.0"

__all__ = [
    "Emulator", "loss_func",
    "train_emulator",
    "save_emulator", "load_emulator",
    "preprocess", "load_preprocessed_data", "load_preprocessing_params",
    "pipeline",
    "compute_test_errors", "plot_losses", "plot_error_histogram", "plot_representative_signals",
    "Predictor"
]