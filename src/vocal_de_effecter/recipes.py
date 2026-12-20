"""Built-in randomized effect recipes for wetting vocal audio.

Each recipe is a callable taking a ``random.Random`` and returning a pedalboard ``Plugin``
(a single effect or a ``Pedalboard`` chain). Built-in params are cheap to construct per call;
external VST/AU plugins should be constructed once (e.g. with ``functools.lru_cache``) and
returned by the recipe, since loading them is slow.

Note: pure transposition (``PitchShift``) is intentionally excluded from the default vocal
de-effecting store because an arbitrary semitone shift on a solo singer is unidentifiable
without a reference pitch and introduces uncompensated RubberBand lookahead latency.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from pedalboard import (
    Bitcrush,
    Chorus,
    Compressor,
    Delay,
    Distortion,
    Gain,
    HighpassFilter,
    LowpassFilter,
    PeakFilter,
    Pedalboard,  # pyright: ignore[reportPrivateImportUsage]
    Phaser,
    Plugin,
    Reverb,
)

Recipe = Plugin | Callable[[random.Random], Plugin]

# Relative sampling weights for realistic vocal chains (custom user categories default to 1.0).
DEFAULT_CATEGORY_WEIGHTS: dict[str, float] = {
    "reverb": 3.0,
    "delay": 2.2,
    "compressor": 2.2,
    "filter": 2.0,
    "chorus": 1.8,
    "saturation": 1.8,
    "flanger": 0.8,
    "phaser": 0.8,
    "distortion": 0.7,
    "bitcrush": 0.4,
}


def _room_reverb(rng: random.Random) -> Plugin:
    # In JUCE FreeVerb, dry_level=0.5 corresponds to unity gain on the dry path.
    return Reverb(
        room_size=rng.uniform(0.15, 0.55),
        damping=rng.uniform(0.25, 0.75),
        wet_level=rng.uniform(0.10, 0.35),
        dry_level=rng.uniform(0.45, 0.55),
    )


def _hall_reverb(rng: random.Random) -> Plugin:
    return Reverb(
        room_size=rng.uniform(0.65, 0.92),
        damping=rng.uniform(0.15, 0.55),
        wet_level=rng.uniform(0.22, 0.48),
        dry_level=rng.uniform(0.40, 0.52),
    )


def _slapback(rng: random.Random) -> Plugin:
    return Delay(
        delay_seconds=rng.uniform(0.03, 0.12),
        feedback=rng.uniform(0.0, 0.22),
        mix=rng.uniform(0.15, 0.38),
    )


def _ping_delay(rng: random.Random) -> Plugin:
    return Delay(
        delay_seconds=rng.uniform(0.18, 0.45),
        feedback=rng.uniform(0.15, 0.50),
        mix=rng.uniform(0.15, 0.42),
    )


def _chorus(rng: random.Random) -> Plugin:
    return Chorus(
        rate_hz=rng.uniform(0.2, 2.0),
        depth=rng.uniform(0.1, 0.45),
        centre_delay_ms=rng.uniform(5.0, 14.0),
        feedback=rng.uniform(0.0, 0.2),
        mix=rng.uniform(0.2, 0.5),
    )


def _flanger(rng: random.Random) -> Plugin:
    return Chorus(
        rate_hz=rng.uniform(0.1, 1.0),
        depth=rng.uniform(0.25, 0.7),
        centre_delay_ms=rng.uniform(1.0, 4.0),
        feedback=rng.uniform(0.3, 0.7),
        mix=rng.uniform(0.2, 0.55),
    )


def _phaser(rng: random.Random) -> Plugin:
    return Phaser(
        rate_hz=rng.uniform(0.2, 1.8),
        depth=rng.uniform(0.25, 0.7),
        centre_frequency_hz=rng.uniform(500.0, 2400.0),
        feedback=rng.uniform(0.1, 0.5),
        mix=rng.uniform(0.2, 0.55),
    )


def _distortion(rng: random.Random) -> Plugin:
    drive_db = rng.uniform(6.0, 18.0)
    return Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=rng.uniform(70.0, 160.0)),
            Distortion(drive_db=drive_db),
            LowpassFilter(cutoff_frequency_hz=rng.uniform(3500.0, 10000.0)),
            Gain(gain_db=-0.75 * drive_db),
        ]
    )


def _saturation(rng: random.Random) -> Plugin:
    drive_db = rng.uniform(2.0, 9.0)
    return Pedalboard(
        [
            Distortion(drive_db=drive_db),
            Gain(gain_db=-0.8 * drive_db),
        ]
    )


def _bitcrush(rng: random.Random) -> Plugin:
    return Pedalboard(
        [
            Bitcrush(bit_depth=rng.uniform(5.0, 10.0)),
            LowpassFilter(cutoff_frequency_hz=rng.uniform(4000.0, 11000.0)),
        ]
    )


def _filter(rng: random.Random) -> Plugin:
    return Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=rng.uniform(50.0, 320.0)),
            PeakFilter(
                cutoff_frequency_hz=rng.uniform(350.0, 4000.0),
                gain_db=rng.uniform(-6.0, 6.0),
                q=rng.uniform(0.6, 3.0),
            ),
            LowpassFilter(cutoff_frequency_hz=rng.uniform(3200.0, 12000.0)),
        ]
    )


def _compressor(rng: random.Random) -> Plugin:
    threshold_db = rng.uniform(-28.0, -12.0)
    ratio = rng.uniform(2.0, 6.0)
    makeup_db = min(7.0, max(0.0, (-threshold_db - 10.0) * (1.0 - 1.0 / ratio) * 0.4))
    return Pedalboard(
        [
            Compressor(
                threshold_db=threshold_db,
                ratio=ratio,
                attack_ms=rng.uniform(1.5, 25.0),
                release_ms=rng.uniform(50.0, 280.0),
            ),
            Gain(gain_db=makeup_db),
        ]
    )


def builtin_recipes() -> dict[str, list[Recipe]]:
    """Default category -> recipes store using only pedalboard's built-in effects."""
    return {
        "reverb": [_room_reverb, _hall_reverb],
        "delay": [_slapback, _ping_delay],
        "chorus": [_chorus],
        "flanger": [_flanger],
        "phaser": [_phaser],
        "distortion": [_distortion],
        "saturation": [_saturation],
        "bitcrush": [_bitcrush],
        "filter": [_filter],
        "compressor": [_compressor],
    }
