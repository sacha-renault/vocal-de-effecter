"""Model registry.

Contract: every model is an ``nn.Module`` mapping ``(B, 1, T)`` wet audio to ``(B, 1, T)``
dry audio of the same length. Register new architectures with ``@register_model("name")``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

_MODELS: dict[str, type[nn.Module]] = {}


def register_model(name: str):
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        if name in _MODELS:
            raise ValueError(f"model {name!r} is already registered")
        _MODELS[name] = cls
        return cls

    return decorator


def available_models() -> list[str]:
    return sorted(_MODELS)


def build_model(model_cfg: Mapping[str, Any]) -> nn.Module:
    cfg = dict(model_cfg)
    if "name" not in cfg:
        raise KeyError("model config must contain 'name'")
    name = cfg.pop("name")
    if name not in _MODELS:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(available_models())}")
    return _MODELS[name](**cfg)


# Import modules for registration side effects.
from vocal_de_effecter.models.stft_unet import STFTUNet  # noqa: E402, F401, RUF100
from vocal_de_effecter.models.wave_unet import IdentityModel, WaveUNet  # noqa: E402, F401, RUF100

__all__ = ["available_models", "build_model", "register_model"]
