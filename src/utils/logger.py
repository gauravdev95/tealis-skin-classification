"""Shared logging setup so all modules print in the same format."""

import logging
import sys

_configured = False


def setup_logging(level=logging.INFO, log_file=None):
    """Set up the root logger once. Calling it again is a no-op."""
    global _configured
    if _configured:
        return

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.FileHandler(log_file, encoding="utf-8") if log_file \
        else logging.StreamHandler(sys.stdout)
    handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)

    _configured = True


def get_logger(name):
    """Return a logger for a module."""
    return logging.getLogger(name)
