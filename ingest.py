"""
ingest.py — Audio loading and preprocessing.

Loads any format (wav, mp3, flac, aiff, ogg) and returns:
  - stereo float32 numpy array at 44100 Hz for DSP
  - mono float32 numpy array at 22050 Hz for MIR analysis
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path

SUPPORTED = {".wav", ".mp3", ".flac", ".aiff", ".aif", ".ogg", ".m4a"}
SR_MASTER = 44100   # mastering sample rate
SR_ANALYSIS = 22050 # MIR analysis sample rate


def load(path: str) -> dict:
    """
    Load an audio file and return both stereo (mastering) and mono (analysis) arrays.

    Returns:
        {
            "stereo": np.ndarray [2, samples] float32 at SR_MASTER,
            "mono":   np.ndarray [samples]    float32 at SR_ANALYSIS,
            "sr_master":   int,
            "sr_analysis": int,
            "duration":    float,   # seconds
            "path":        str,
        }
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported format '{path.suffix}'. Supported: {SUPPORTED}")

    # Load stereo at mastering rate
    stereo, _ = librosa.load(str(path), sr=SR_MASTER, mono=False)
    if stereo.ndim == 1:
        stereo = np.stack([stereo, stereo])  # ensure shape [2, N]

    # Mono downmix at analysis rate
    mono, _ = librosa.load(str(path), sr=SR_ANALYSIS, mono=True)

    duration = stereo.shape[1] / SR_MASTER

    return {
        "stereo": stereo,
        "mono": mono,
        "sr_master": SR_MASTER,
        "sr_analysis": SR_ANALYSIS,
        "duration": duration,
        "path": str(path),
    }
