"""
decide.py — Mastering decision engine.

Converts MIR features + optional reference track matches into
a MasteringParams dataclass that controls the DSP chain.

Decision logic:
  1. Rule-based defaults from MIR analysis
  2. Blend 50/50 with reference average if references found
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional


LUFS_TARGETS = {
    "streaming": -9.0,   # Spotify / Apple Music / YouTube
    "club":      -8.0,   # DJ / EDM releases
    "cinematic": -14.0,  # Film / sync
    "mastered":  -9.0,   # generic
}


@dataclass
class MasteringParams:
    # EQ
    hpf_hz: float = 20.0           # high-pass cutoff (Hz)
    low_shelf_db: float = 0.0      # shelf boost/cut at ~120 Hz
    mid_cut_hz: float = 250.0      # mud cut centre (Hz)
    mid_cut_db: float = -1.5       # mud cut gain (dB, negative = cut)
    presence_hz: float = 5000.0    # presence boost centre (Hz)
    presence_db: float = 1.0       # presence boost (dB)
    air_hz: float = 12000.0        # air shelf (Hz)
    air_db: float = 2.0            # air shelf boost (dB)

    # Compressor
    comp_threshold_db: float = -18.0
    comp_ratio: float = 2.0
    comp_attack_ms: float = 30.0
    comp_release_ms: float = 150.0
    comp_makeup_db: float = 2.0

    # Saturation / soft clip
    soft_clip: bool = True
    clip_threshold_db: float = -0.3

    # Limiter
    limiter_ceiling_db: float = -0.8
    limiter_release_ms: float = 50.0

    # Loudness target
    target_lufs: float = -9.0

    # Metadata (not used by DSP)
    target_name: str = "streaming"
    source: str = "rules"  # "rules" | "reference" | "blend"


def from_analysis(
    features: dict,
    references: list[dict] | None = None,
    target: str = "streaming",
) -> MasteringParams:
    """
    Derive mastering parameters from MIR features + optional references.

    Args:
        features:   output of analyze.extract()
        references: list of metadata dicts from search.query()
        target:     loudness preset key (streaming | club | cinematic)
    """
    target_lufs = LUFS_TARGETS.get(target, -9.0)
    params = _rule_params(features, target_lufs, target)

    if references:
        ref_params = _reference_params(references, target_lufs, target)
        params = _blend(params, ref_params, alpha=0.5)
        params.source = "blend"

    return params


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rule_params(f: dict, target_lufs: float, target_name: str) -> MasteringParams:
    """Pure rule-based mastering decisions."""
    p = MasteringParams(target_lufs=target_lufs, target_name=target_name)

    centroid = f.get("spectral_centroid", 3000.0)
    rolloff  = f.get("spectral_rolloff", 8000.0)
    rms      = f.get("rms", 0.05)
    dyn      = f.get("dynamic_range", 12.0)
    low_ratio = f.get("low_energy_ratio", 0.3)
    energy   = f.get("energy", 0.5)

    # --- HPF ---
    # Bump up for very low bass content tracks
    if low_ratio < 0.15:
        p.hpf_hz = 30.0
    else:
        p.hpf_hz = 20.0

    # --- Low shelf ---
    if low_ratio > 0.45:
        p.low_shelf_db = -1.5   # too much bass, cut gently
    elif low_ratio < 0.20:
        p.low_shelf_db = 1.0    # thin mix, add low-end warmth

    # --- Mud cut ---
    if centroid < 2000:
        p.mid_cut_db = -3.0     # boxy/muddy mix
    elif centroid > 4000:
        p.mid_cut_db = -0.5     # already bright, minimal cut

    # --- Presence ---
    if centroid < 2500:
        p.presence_db = 2.0     # dull mix needs punch
    elif centroid > 4500:
        p.presence_db = 0.5     # already forward

    # --- Air boost ---
    if rolloff < 6000:
        p.air_db = 4.0          # dark mix, open it up
    elif rolloff > 10000:
        p.air_db = 1.0          # already bright

    # --- Compression ---
    if dyn > 20.0:
        p.comp_ratio = 3.0      # very dynamic, tame more
        p.comp_threshold_db = -20.0
    elif dyn < 8.0:
        p.comp_ratio = 1.5      # already compressed, be gentle
        p.comp_threshold_db = -14.0
    else:
        p.comp_ratio = 2.0
        p.comp_threshold_db = -18.0

    # --- Makeup gain ---
    if rms < 0.03:
        p.comp_makeup_db = 4.0  # quiet mix
    elif rms > 0.15:
        p.comp_makeup_db = 1.0  # hot mix

    return p


def _reference_params(refs: list[dict], target_lufs: float, target_name: str) -> MasteringParams:
    """Average mastering params stored in reference metadata."""
    p = MasteringParams(target_lufs=target_lufs, target_name=target_name)

    def avg(key, default):
        vals = [r[key] for r in refs if key in r]
        return float(sum(vals) / len(vals)) if vals else default

    p.air_db         = avg("air_db", p.air_db)
    p.presence_db    = avg("presence_db", p.presence_db)
    p.mid_cut_db     = avg("mid_cut_db", p.mid_cut_db)
    p.low_shelf_db   = avg("low_shelf_db", p.low_shelf_db)
    p.comp_ratio     = avg("comp_ratio", p.comp_ratio)
    p.comp_threshold_db = avg("comp_threshold_db", p.comp_threshold_db)
    p.comp_makeup_db = avg("comp_makeup_db", p.comp_makeup_db)
    p.source = "reference"
    return p


def _blend(a: MasteringParams, b: MasteringParams, alpha: float) -> MasteringParams:
    """Linear interpolation between two MasteringParams. alpha=0 → all a, 1 → all b."""
    def lerp(va, vb):
        if isinstance(va, float):
            return va * (1 - alpha) + vb * alpha
        return va  # non-numeric fields keep a's value

    p = MasteringParams()
    for fld in (f.name for f in dataclasses.fields(p)):
        va = getattr(a, fld)
        vb = getattr(b, fld)
        setattr(p, fld, lerp(va, vb))

    p.soft_clip = a.soft_clip
    p.target_lufs = a.target_lufs
    p.target_name = a.target_name
    return p
