"""Built-in randomized effect recipes for wetting audio.

Each recipe is a callable taking a ``random.Random`` and returning a pedalboard ``Plugin``
(a single effect or a ``Pedalboard`` chain). Built-in params are cheap to construct per call;
external VST/AU plugins should be constructed once (e.g. with ``functools.lru_cache``) and
returned by the recipe, since loading them is slow.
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
    HighpassFilter,
    LowpassFilter,
    PeakFilter,
    Pedalboard,
    Phaser,
    PitchShift,
    Plugin,
    Reverb,
)

Recipe = Plugin | Callable[[random.Random], Plugin]


def _room_reverb(rng: random.Random) -> Plugin:
    return Reverb(
        room_size=rng.uniform(0.15, 0.55),
        damping=rng.uniform(0.2, 0.7),
        wet_level=rng.uniform(0.15, 0.45),
        dry_level=rng.uniform(0.5, 0.85),
    )


def _hall_reverb(rng: random.Random) -> Plugin:
    return Reverb(
        room_size=rng.uniform(0.7, 0.95),
        damping=rng.uniform(0.1, 0.5),
        wet_level=rng.uniform(0.3, 0.6),
        dry_level=rng.uniform(0.3, 0.6),
    )


def _slapback(rng: random.Random) -> Plugin:
    return Delay(
        delay_seconds=rng.uniform(0.03, 0.12),
        feedback=rng.uniform(0.0, 0.2),
        mix=rng.uniform(0.15, 0.4),
    )


def _ping_delay(rng: random.Random) -> Plugin:
    return Delay(
        delay_seconds=rng.uniform(0.2, 0.5),
        feedback=rng.uniform(0.2, 0.55),
        mix=rng.uniform(0.2, 0.5),
    )


def _chorus(rng: random.Random) -> Plugin:
    return Chorus(
        rate_hz=rng.uniform(0.2, 2.0),
        depth=rng.uniform(0.1, 0.5),
        centre_delay_ms=rng.uniform(5.0, 15.0),
        feedback=rng.uniform(0.0, 0.2),
        mix=rng.uniform(0.2, 0.6),
    )


def _flanger(rng: random.Random) -> Plugin:
    return Chorus(
        rate_hz=rng.uniform(0.1, 1.0),
        depth=rng.uniform(0.3, 0.8),
        centre_delay_ms=rng.uniform(1.0, 4.0),
        feedback=rng.uniform(0.4, 0.8),
        mix=rng.uniform(0.3, 0.7),
    )


def _phaser(rng: random.Random) -> Plugin:
    return Phaser(
        rate_hz=rng.uniform(0.2, 2.0),
        depth=rng.uniform(0.3, 0.8),
        centre_frequency_hz=rng.uniform(500.0, 2500.0),
        feedback=rng.uniform(0.1, 0.6),
        mix=rng.uniform(0.3, 0.7),
    )


def _distortion(rng: random.Random) -> Plugin:
    return Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=rng.uniform(60.0, 150.0)),
            Distortion(drive_db=rng.uniform(8.0, 28.0)),
            LowpassFilter(cutoff_frequency_hz=rng.uniform(3000.0, 9000.0)),
        ]
    )


def _saturation(rng: random.Random) -> Plugin:
    return Distortion(drive_db=rng.uniform(2.0, 10.0))


def _bitcrush(rng: random.Random) -> Plugin:
    return Pedalboard(
        [
            Bitcrush(bit_depth=rng.uniform(3.0, 8.0)),
            LowpassFilter(cutoff_frequency_hz=rng.uniform(3000.0, 10000.0)),
        ]
    )


def _filter(rng: random.Random) -> Plugin:
    return Pedalboard(
        [
            HighpassFilter(cutoff_frequency_hz=rng.uniform(60.0, 600.0)),
            PeakFilter(
                cutoff_frequency_hz=rng.uniform(400.0, 4000.0),
                gain_db=rng.uniform(-9.0, 9.0),
                q=rng.uniform(0.5, 4.0),
            ),
            LowpassFilter(cutoff_frequency_hz=rng.uniform(1500.0, 9000.0)),
        ]
    )


def _pitch_shift(rng: random.Random) -> Plugin:
    semitones = rng.choice([-12.0, -5.0, -3.0, 3.0, 4.0, 5.0, 7.0, 12.0])
    return PitchShift(semitones=semitones)


def _compressor(rng: random.Random) -> Plugin:
    return Compressor(
        threshold_db=rng.uniform(-30.0, -10.0),
        ratio=rng.uniform(2.0, 8.0),
        attack_ms=rng.uniform(1.0, 20.0),
        release_ms=rng.uniform(50.0, 300.0),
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
        "pitch_shift": [_pitch_shift],
        "compressor": [_compressor],
    }
