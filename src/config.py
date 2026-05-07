"""
Configuration loader with YAML + CLI override support.

Usage:
    cfg = load_config("configs/baseline.yaml", cli_args=sys.argv[1:])
    print(cfg.model.backbone)   # "resnet18"
    print(cfg.training.epochs)  # 30
"""

import argparse
import copy
import os
import yaml


class DotDict(dict):
    """Dictionary subclass that supports attribute-style access."""

    def __getattr__(self, key):
        try:
            val = self[key]
            if isinstance(val, dict) and not isinstance(val, DotDict):
                val = DotDict(val)
                self[key] = val
            return val
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (in-place) and return base."""
    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], dict)
            and isinstance(value, dict)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Flatten nested dict for CLI override matching."""
    items: list[tuple[str, object]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def _set_nested(d: dict, dotted_key: str, value: object) -> None:
    """Set a value in a nested dict using a dotted key like 'model.backbone'."""
    keys = dotted_key.split(".")
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    # Try to cast to the original type
    old = d.get(keys[-1])
    if old is not None:
        target_type = type(old)
        try:
            if target_type is bool:
                value = value.lower() in ("true", "1", "yes")
            else:
                value = target_type(value)
        except (ValueError, TypeError):
            pass
    d[keys[-1]] = value


def load_config(
    config_path: str,
    default_path: str = "configs/default.yaml",
    cli_args: list[str] | None = None,
) -> DotDict:
    """
    Load configuration with three-layer priority:
        default.yaml < experiment.yaml < CLI arguments

    CLI arguments use dotted notation:
        --model.backbone mobilenetv2 --training.epochs 100
    """
    # 1. Load default config
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_full = os.path.join(project_root, default_path)

    with open(default_full, "r") as f:
        cfg = yaml.safe_load(f)

    # 2. Merge experiment-specific config
    if config_path and config_path != default_path:
        exp_full = config_path
        if not os.path.isabs(exp_full):
            exp_full = os.path.join(project_root, exp_full)
        if os.path.exists(exp_full):
            with open(exp_full, "r") as f:
                overrides = yaml.safe_load(f) or {}
            cfg = _deep_merge(cfg, overrides)

    # 3. Parse CLI overrides
    if cli_args:
        parser = argparse.ArgumentParser(add_help=False)
        # Discover all possible keys from config
        flat = _flatten(cfg)
        for key in flat:
            parser.add_argument(f"--{key}", type=str, default=None)

        # Also add common shorthand aliases
        parser.add_argument("--config", type=str, default=None)
        parser.add_argument("--resume", type=str, default=None)

        known, _ = parser.parse_known_args(cli_args)
        for key, value in vars(known).items():
            if value is not None and key not in ("config", "resume"):
                _set_nested(cfg, key, value)

        # Store resume path in config
        if known.resume:
            cfg.setdefault("resume", known.resume)

    # Store the project root
    cfg["project_root"] = project_root

    return DotDict(cfg)


def build_cli_parser() -> argparse.ArgumentParser:
    """Build the base CLI parser for training scripts."""
    parser = argparse.ArgumentParser(
        description="Deep Plant Disease Detection - Training"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to experiment YAML config",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    return parser
