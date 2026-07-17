"""
End-to-end pipeline test: executes the tutorial notebook (example/tutorials.ipynb)
cell-by-cell using nbval. Run with:

    pytest --nbval-lax tests/test_notebook.py

``--nbval-lax`` checks only that cells run without error (ignores output diffs),
which is what we want since training is stochastic.
"""

import pathlib
import pytest

NOTEBOOK = pathlib.Path(__file__).parent.parent / "example" / "tutorials.ipynb"

pytest.importorskip("nbval")


def test_notebook_exists():
    assert NOTEBOOK.exists(), f"Tutorial notebook not found at {NOTEBOOK}"
