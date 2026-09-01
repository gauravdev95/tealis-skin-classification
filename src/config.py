"""Config loading.

All settings live in YAML files under configs/. This just reads them into
dicts and makes relative paths point at the project root.
"""

from pathlib import Path

import yaml

# Repo root = two folders above this file.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIGS = {
    "dataset": PROJECT_ROOT / "configs" / "dataset_config.yaml",
    "training": PROJECT_ROOT / "configs" / "training_config.yaml",
    "trust": PROJECT_ROOT / "configs" / "trust_config.yaml",
}


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a YAML mapping")
    return data


def load_config(name_or_path, resolve=True):
    """Load a config by default name ('dataset'/'training'/'trust') or by path."""
    if isinstance(name_or_path, str) and name_or_path in DEFAULT_CONFIGS:
        path = DEFAULT_CONFIGS[name_or_path]
    else:
        path = Path(name_or_path)

    cfg = load_yaml(path)

    # Resolve any top-level path-ish values against the project root.
    if resolve:
        for key, value in cfg.items():
            if key in {"paths", "dir", "output_dir", "root"} \
                    and isinstance(value, (str, Path)):
                p = Path(value)
                cfg[key] = str(p if p.is_absolute() else PROJECT_ROOT / p)

    cfg["_config_path"] = str(path)
    return cfg


def load_configs():
    """Convenience: load all three configs as (dataset, training, trust)."""
    return load_config("dataset"), load_config("training"), load_config("trust")
