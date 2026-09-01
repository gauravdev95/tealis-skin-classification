"""Helpers to make runs reproducible and pick the right device."""

import os
import random

import numpy as np


def set_seed(seed, torch_module=None):
    """Seed Python, numpy and (optionally) torch so results repeat."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch_module is not None:
        torch_module.manual_seed(seed)
        if torch_module.cuda.is_available():
            torch_module.cuda.manual_seed_all(seed)
        # Deterministic but a bit slower.
        torch_module.backends.cudnn.deterministic = True
        torch_module.backends.cudnn.benchmark = False


def get_device(torch_module):
    """Return 'cuda' when a GPU is present, otherwise 'cpu'."""
    return "cuda" if torch_module.cuda.is_available() else "cpu"
