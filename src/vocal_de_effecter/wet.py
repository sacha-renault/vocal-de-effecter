from __future__ import annotations

import functools
import random
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from pedalboard import Pedalboard, Plugin  # pyright: ignore[reportPrivateImportUsage]

from vocal_de_effecter.audio import Audio
from vocal_de_effecter.recipes import DEFAULT_CATEGORY_WEIGHTS, Recipe, builtin_recipes

Store = Mapping[str, Sequence[Recipe]]

_default_rng = random.Random()


@functools.lru_cache(maxsize=1)
def get_store() -> Store:
    """Load the local plugin store.

    Uses ``vocal_de_effecter.plugins.load_store()`` when that (git-ignored) file exists,
    otherwise falls back to the built-in recipes.
    """
    try:
        from vocal_de_effecter.plugins import load_store as _load_store
    except ModuleNotFoundError:
        store: Store = builtin_recipes()
    else:
        store = _load_store()
    return _validate_store(store)


def clear_store_cache() -> None:
    """Forget the cached store (useful after editing plugins.py in a notebook)."""
    get_store.cache_clear()


def _validate_store(store: Store) -> Store:
    if not isinstance(store, Mapping) or not store:
        raise ValueError("plugin store must be a non-empty mapping of category -> recipes")
    for category, recipes in store.items():
        if not isinstance(category, str):
            raise TypeError(f"category names must be strings, got {type(category).__name__}")
        if not isinstance(recipes, Sequence) or isinstance(recipes, (str, bytes)) or not recipes:
            raise ValueError(f"category {category!r} must map to a non-empty sequence of recipes")
        for recipe in recipes:
            if not isinstance(recipe, Plugin) and not callable(recipe):
                raise TypeError(
                    f"category {category!r} has invalid recipe {recipe!r}; "
                    "expected a pedalboard Plugin or a callable(rng) -> Plugin"
                )
    return store


def _resolve(recipe: Recipe, rng: random.Random) -> Plugin:
    # Plugin instances are themselves callable (they process audio), so check isinstance first.
    plugin = recipe if isinstance(recipe, Plugin) else recipe(rng)
    if not isinstance(plugin, Plugin):
        raise TypeError(f"recipe returned {type(plugin).__name__}, expected a pedalboard Plugin")
    return plugin


def _apply_plugin(audio: Audio, plugin: Plugin) -> Audio:
    if audio.num_samples == 0:
        return Audio(audio.data.clone(), audio.sr)

    original_device = audio.data.device
    original_dtype = audio.data.dtype if audio.data.is_floating_point() else torch.float32
    array = audio.data.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    processed = plugin(array, audio.sr)
    processed = np.ascontiguousarray(processed, dtype=np.float32)

    out = torch.from_numpy(processed.copy())
    if out.ndim != audio.data.ndim:
        raise ValueError(
            f"effect changed array rank from {audio.data.ndim}D to {out.ndim}D "
            f"(input shape {tuple(audio.data.shape)}, output shape {tuple(out.shape)})"
        )
    if out.shape[-1] != audio.num_samples:
        if out.shape[-1] > audio.num_samples:
            out = out[..., : audio.num_samples]
        else:
            pad = [0] * (2 * out.ndim)
            pad[-1] = audio.num_samples - out.shape[-1]
            out = torch.nn.functional.pad(out, pad)
    out = out.to(device=original_device, dtype=original_dtype)
    return Audio(out, audio.sr)


def sample_chain(
    store: Store,
    rng: random.Random,
    *,
    min_effects: int = 1,
    max_effects: int = 4,
    weights: Mapping[str, float] | None = DEFAULT_CATEGORY_WEIGHTS,
) -> list[str]:
    """Sample a random category chain (categories drawn with replacement).

    When ``weights`` is a mapping, each category's weight defaults to ``1.0`` if not listed;
    pass ``weights=None`` for uniform sampling.
    """
    if min_effects < 1:
        raise ValueError(f"min_effects must be >= 1, got {min_effects}")
    if max_effects < min_effects:
        raise ValueError(f"max_effects ({max_effects}) must be >= min_effects ({min_effects})")
    categories = list(store)
    n_effects = rng.randint(min_effects, max_effects)
    if weights is None:
        return [rng.choice(categories) for _ in range(n_effects)]
    cat_weights = [float(weights.get(cat, 1.0)) for cat in categories]
    if any(w < 0.0 for w in cat_weights) or sum(cat_weights) <= 0.0:
        raise ValueError(f"category weights must be non-negative with positive sum, got {cat_weights}")
    return rng.choices(categories, weights=cat_weights, k=n_effects)


def wet(
    audio: Audio,
    category: str | None = None,
    *,
    chain: Sequence[str] | None = None,
    min_effects: int = 1,
    max_effects: int = 4,
    weights: Mapping[str, float] | None = DEFAULT_CATEGORY_WEIGHTS,
    match_rms: bool = True,
    store: Store | None = None,
    rng: random.Random | None = None,
) -> Audio:
    """Apply an effect or chain of effects to ``audio`` on the fly.

    Modes:
    - ``category="reverb"``: apply one random recipe from that category.
    - ``chain=["reverb", "distortion", "reverb"]``: apply these categories in order, allowing
      repeated categories (each step picks a random recipe from its category).
    - neither: sample a random chain of ``min_effects``..``max_effects`` categories (with
      replacement) from the store, weighted by ``weights`` (pass ``weights=None`` for uniform).

    When ``match_rms=True`` (default), the output RMS is rescaled toward the input RMS (clamped
    to ``[0.25, 4.0]``x) so multi-effect chains don't introduce arbitrary loudness jumps.
    """
    if category is not None and chain is not None:
        raise ValueError("pass either category or chain, not both")

    store = get_store() if store is None else _validate_store(store)
    rng = _default_rng if rng is None else rng

    if chain is not None:
        categories = list(chain)
    elif category is not None:
        categories = [category]
    else:
        categories = sample_chain(
            store, rng, min_effects=min_effects, max_effects=max_effects, weights=weights
        )

    for cat in categories:
        if cat not in store:
            available = ", ".join(sorted(store))
            raise KeyError(f"unknown category {cat!r}; available: {available}")

    current = Audio(audio.data.clone(), audio.sr)
    for cat in categories:
        recipe = rng.choice(list(store[cat]))
        plugin = _resolve(recipe, rng)
        current = _apply_plugin(current, plugin)

    if match_rms and audio.num_samples > 0:
        dry_rms = audio.data.detach().float().pow(2).mean().sqrt()
        wet_rms = current.data.detach().float().pow(2).mean().sqrt()
        if dry_rms > 1e-5 and wet_rms > 1e-5:
            gain = float((dry_rms / wet_rms).clamp(0.25, 4.0).item())
            current = Audio(current.data * gain, current.sr)

    return current


__all__ = [
    "DEFAULT_CATEGORY_WEIGHTS",
    "Pedalboard",
    "Recipe",
    "Store",
    "clear_store_cache",
    "get_store",
    "sample_chain",
    "wet",
]
