"""
embed.py — CLAP audio embeddings for similarity search.

Uses laion/clap-htsat-unfused from HuggingFace to generate
512-dimensional audio embeddings. The model is downloaded on
first use and cached in ~/.cache/huggingface.

Falls back to a lightweight MIR-based pseudo-embedding if
torch / transformers are not available (no GPU required for fallback).
"""

from __future__ import annotations

import numpy as np
from typing import Optional


def _mir_fallback_embedding(mono: np.ndarray, sr: int) -> np.ndarray:
    """
    Lightweight 64-dim pseudo-embedding from MIR features.
    Used when CLAP is not available.
    """
    import librosa

    feats = []

    # MFCCs (13 x mean + 13 x std = 26)
    mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13)
    feats.extend(mfcc.mean(axis=1).tolist())
    feats.extend(mfcc.std(axis=1).tolist())

    # Spectral (6)
    feats.append(float(librosa.feature.spectral_centroid(y=mono, sr=sr).mean()))
    feats.append(float(librosa.feature.spectral_rolloff(y=mono, sr=sr).mean()))
    feats.append(float(librosa.feature.spectral_bandwidth(y=mono, sr=sr).mean()))
    feats.append(float(librosa.feature.spectral_flatness(y=mono).mean()))
    feats.append(float(librosa.feature.zero_crossing_rate(mono).mean()))
    feats.append(float(librosa.feature.rms(y=mono).mean()))

    # Chroma (12)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr)
    feats.extend(chroma.mean(axis=1).tolist())

    # Tempo + rhythm (2)
    tempo, _ = librosa.beat.beat_track(y=mono, sr=sr)
    feats.append(float(np.atleast_1d(tempo)[0]))
    onset = librosa.onset.onset_strength(y=mono, sr=sr)
    feats.append(float(np.std(onset) / (np.mean(onset) + 1e-6)))

    vec = np.array(feats, dtype=np.float32)

    # L2 normalise
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    # Pad or truncate to 64 dims
    target = 64
    if len(vec) < target:
        vec = np.pad(vec, (0, target - len(vec)))
    else:
        vec = vec[:target]

    return vec


def generate(
    mono: np.ndarray,
    sr: int,
    use_clap: bool = True,
) -> np.ndarray:
    """
    Generate an audio embedding.

    Args:
        mono:     mono audio signal (float32 numpy array)
        sr:       sample rate of mono
        use_clap: if True, attempt CLAP model first

    Returns:
        numpy float32 array, shape (512,) for CLAP or (64,) for fallback
    """
    if use_clap:
        try:
            return _clap_embedding(mono, sr)
        except Exception as e:
            print(f"[embed] CLAP unavailable ({e}), using MIR fallback.")

    return _mir_fallback_embedding(mono, sr)


# Module-level cache so the model loads once per process
_clap_model = None
_clap_processor = None


def _clap_embedding(mono: np.ndarray, sr: int) -> np.ndarray:
    global _clap_model, _clap_processor

    import torch
    from transformers import ClapModel, ClapProcessor
    import librosa as _librosa

    if _clap_model is None:
        print("[embed] Loading CLAP model (first run — downloads ~1 GB)...")
        _clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        _clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused")
        _clap_model.eval()

    # CLAP expects 48 kHz
    if sr != 48000:
        audio_48k = _librosa.resample(mono, orig_sr=sr, target_sr=48000)
    else:
        audio_48k = mono

    inputs = _clap_processor(
        audios=[audio_48k],
        sampling_rate=48000,
        return_tensors="pt",
    )

    with torch.no_grad():
        embedding = _clap_model.get_audio_features(**inputs)

    vec = embedding[0].cpu().numpy().astype(np.float32)

    # L2 normalise
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    return vec
