"""Tiny YAML config loader with dotted CLI overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping, got {type(config).__name__}")
    return config


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``key.subkey=value`` overrides; values are parsed as YAML literals."""
    config = copy.deepcopy(config)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"override must look like key.subkey=value, got {override!r}")
        key, raw_value = override.split("=", 1)
        keys = key.strip().split(".")
        if not all(keys):
            raise ValueError(f"invalid override key: {key!r}")
        node: dict[str, Any] = config
        for part in keys[:-1]:
            if part not in node:
                node[part] = {}
            if not isinstance(node[part], dict):
                raise ValueError(f"cannot override through non-mapping key {part!r}")
            node = node[part]
        node[keys[-1]] = yaml.safe_load(raw_value)
    return config
