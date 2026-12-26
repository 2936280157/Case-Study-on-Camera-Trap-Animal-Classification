"""YAML configuration loading with inheritance and command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

# Directory that contains README.md, configs/, camtrapro/, etc.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """Raised for malformed configuration files or overrides."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating either argument.

    Lists are replaced wholesale rather than concatenated. This matters for
    controlled variables such as augmentation parameters and split lists.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"Configuration root must be a mapping: {path}")
    return loaded


def _load_recursive(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        chain = " -> ".join(str(item) for item in (*seen, resolved))
        raise ConfigError(f"Cyclic `extends` chain: {chain}")

    config = _load_yaml(resolved)
    parent = config.pop("extends", None)
    if parent:
        parent_path = (resolved.parent / str(parent)).resolve()
        base = _load_recursive(parent_path, (*seen, resolved))
        config = _deep_merge(base, config)
    return config


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict[str, Any]:
    """Load a YAML config, resolve `extends`, then apply dotted overrides."""
    config = _load_recursive(Path(path), ())
    if overrides:
        config = apply_overrides(config, overrides)
    return config


def _set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = [part for part in dotted_key.split(".") if part]
    if not keys:
        raise ConfigError(f"Empty override key in {dotted_key!r}")
    target = config
    for key in keys[:-1]:
        if key not in target or not isinstance(target[key], dict):
            target[key] = {}
        target = target[key]
    target[keys[-1]] = value


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply assignments such as ``train.epochs=5`` to a loaded config.

    Values are parsed as YAML, so booleans, numbers, null, and inline lists work
    as expected. Overrides are applied after inheritance, which makes one-off
    debug runs possible without editing model configs.
    """
    updated = copy.deepcopy(config)
    for expression in overrides:
        if "=" not in expression:
            raise ConfigError(f"Override must have the form key=value, received {expression!r}")
        dotted_key, raw_value = expression.split("=", 1)
        dotted_key = dotted_key.strip()
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML value in override {expression!r}") from exc
        _set_dotted(updated, dotted_key, value)
    return updated


def resolve_project_path(value: str | Path) -> Path:
    """Resolve a config path relative to the repository root.

    Paths written in YAML are deliberately relative to the repository, not to
    the current working directory. This makes the commands independent of where
    they are launched from.
    """
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def save_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
