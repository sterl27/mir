"""
master.py — DSP mastering chain using Spotify's pedalboard + pyloudnorm.

Signal chain:
  HighpassFilter → LowShelf → HighShelf (mid cut proxy) →
  HighShelf (presence) → HighShelf (air) →
  Compressor → Clipping (soft sat) → Limiter →
  Loudness normalise to target LUFS

All processing is done in stereo float32 at SR_MASTER (44100 Hz).
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pathlib import Path

from decide import MasteringParams

try:
    from pedalboard import (
        Pedalboard,
        HighpassFilter,
        LowShelfFilter,
        HighShelfFilter,
        PeakFilter,
        Compressor,
        Gain,
        Clipping,
        Limiter,
    )
    _HAS_PEDALBOARD = True
except ImportError:
    _HAS_PEDALBOARD = False


def apply(
    stereo: np.ndarray,
    sr: int,
    params: MasteringParams,
) -> np.ndarray:
    """
    Apply the mastering chain to a stereo [2, N] float32 array.

    Returns processed stereo float32 array at the same sample rate.
    """
    if _HAS_PEDALBOARD:
        audio = _pedalboard_chain(stereo, sr, params)
    else:
        print("[master] pedalboard not installed — skipping DSP, applying loudness only.")
        audio = stereo.copy()

    audio = _loudness_normalise(audio, sr, params.target_lufs)
    return audio


def render(
    stereo: np.ndarray,
    sr: int,
    params: MasteringParams,
    output_path: str,
    bit_depth: int = 24,
):
    """Process and write mastered audio to output_path (WAV, 24-bit by default)."""
    mastered = apply(stereo, sr, params)

    # Clamp to [-1, 1] safety net before write
    mastered = np.clip(mastered, -1.0, 1.0)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # soundfile expects [samples, channels]
    audio_T = mastered.T
    subtype = "PCM_24" if bit_depth == 24 else "PCM_16"
    sf.write(str(out), audio_T, sr, subtype=subtype)

    return str(out)


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _pedalboard_chain(stereo: np.ndarray, sr: int, p: MasteringParams) -> np.ndarray:
    board = Pedalboard([
        # Clean sub-bass rumble
        HighpassFilter(cutoff_frequency_hz=p.hpf_hz),

        # Low shelf (warmth / mud control)
        LowShelfFilter(
            cutoff_frequency_hz=120.0,
            gain_db=p.low_shelf_db,
            q=0.707,
        ),

        # Mud cut at 250 Hz via peak filter
        PeakFilter(
            cutoff_frequency_hz=p.mid_cut_hz,
            gain_db=p.mid_cut_db,
            q=1.0,
        ),

        # Presence boost
        PeakFilter(
            cutoff_frequency_hz=p.presence_hz,
            gain_db=p.presence_db,
            q=1.2,
        ),

        # Air shelf
        HighShelfFilter(
            cutoff_frequency_hz=p.air_hz,
            gain_db=p.air_db,
            q=0.707,
        ),

        # Compressor
        Compressor(
            threshold_db=p.comp_threshold_db,
            ratio=p.comp_ratio,
            attack_ms=p.comp_attack_ms,
            release_ms=p.comp_release_ms,
        ),
        Gain(gain_db=p.comp_makeup_db),

        # Soft saturation / analog clip character
        *(
            [Clipping(threshold_db=p.clip_threshold_db)]
            if p.soft_clip else []
        ),

        # Brickwall limiter
        Limiter(
            threshold_db=p.limiter_ceiling_db,
            release_ms=p.limiter_release_ms,
        ),
    ])

    # pedalboard expects [samples, channels]
    audio_T = stereo.T.astype(np.float32)
    processed_T = board(audio_T, sr)
    return processed_T.T  # back to [channels, samples]


def _loudness_normalise(
    stereo: np.ndarray,
    sr: int,
    target_lufs: float,
) -> np.ndarray:
    """
    Integrated loudness normalisation using pyloudnorm (EBU R128).
    Applies a linear gain then hard-clips at 0 dBFS as safety.
    """
    meter = pyln.Meter(sr)
    audio_T = stereo.T  # [samples, channels]

    try:
        loudness = meter.integrated_loudness(audio_T)
    except Exception:
        # Very short clips can fail loudness measurement
        return stereo

    if np.isinf(loudness) or np.isnan(loudness):
        return stereo

    gain_db = target_lufs - loudness
    gain_linear = 10 ** (gain_db / 20.0)

    normalised = stereo * gain_linear

    # Final hard clip safety net
    normalised = np.clip(normalised, -1.0, 1.0)
    return normalised
