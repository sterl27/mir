"""
analyze.py — MIR feature extraction using librosa.

Takes a mono audio array and returns a flat dict of floats
used by the mastering decision engine.
"""

import numpy as np
import librosa

KEYS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def extract(mono: np.ndarray, sr: int = 22050) -> dict:
    """
    Extract MIR features from a mono audio array.

    Returns a flat dict of floats ready for decide.py.
    All values are Python floats (JSON-serialisable).
    """
    y = mono

    # --- Tempo / beat ---
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])

    # --- Key / mode ---
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_sum = np.sum(chroma, axis=1)
    key_index = int(np.argmax(chroma_sum))
    _maj = np.corrcoef(chroma_sum, np.roll(MAJOR_PROFILE, key_index))[0, 1]
    _min = np.corrcoef(chroma_sum, np.roll(MINOR_PROFILE, key_index))[0, 1]
    major_corr = float(_maj) if not np.isnan(_maj) else 0.0
    minor_corr = float(_min) if not np.isnan(_min) else 0.0
    mode = "major" if major_corr > minor_corr else "minor"
    key_name = f"{KEYS[key_index]} {mode}"

    # --- Spectral ---
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rolloff  = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    flatness  = librosa.feature.spectral_flatness(y=y)[0]
    zcr       = librosa.feature.zero_crossing_rate(y)[0]
    contrast  = librosa.feature.spectral_contrast(y=y, sr=sr)

    spectral_centroid = float(np.mean(centroid))
    spectral_rolloff  = float(np.mean(rolloff))
    spectral_bandwidth = float(np.mean(bandwidth))
    spectral_flatness  = float(np.mean(flatness))
    zcr_mean           = float(np.mean(zcr))
    spectral_contrast  = float(np.mean(contrast))

    # --- RMS / loudness ---
    rms_frames = librosa.feature.rms(y=y)[0]
    rms_mean   = float(np.mean(rms_frames))
    rms_max    = float(np.max(rms_frames))
    rms_min    = float(np.min(rms_frames + 1e-9))

    rms_db_frames = librosa.amplitude_to_db(rms_frames + 1e-9)
    loudness_db   = float(librosa.amplitude_to_db(np.array([rms_mean]))[0])
    dynamic_range = float(np.max(rms_db_frames) - np.min(rms_db_frames))

    # Normalised energy 0-1
    energy = float(min(1.0, rms_mean * 10))

    # --- MFCC ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1).tolist()  # list[float] len 13

    # --- Onset / rhythm ---
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    rhythm_complexity = float(np.std(onset_env) / (np.mean(onset_env) + 1e-6))

    # --- Duration ---
    duration = float(librosa.get_duration(y=y, sr=sr))

    # --- Low-frequency energy proxy ---
    # Power below 200 Hz as fraction of total power
    D = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    low_mask = freqs < 200
    low_energy = float(np.mean(D[low_mask, :]))
    total_energy = float(np.mean(D))
    low_energy_ratio = float(low_energy / (total_energy + 1e-9))

    return {
        # timing
        "tempo": tempo,
        "duration": duration,
        # key
        "key": key_name,
        "key_index": key_index,
        "mode": mode,
        # spectral
        "spectral_centroid": spectral_centroid,
        "spectral_rolloff": spectral_rolloff,
        "spectral_bandwidth": spectral_bandwidth,
        "spectral_flatness": spectral_flatness,
        "spectral_contrast": spectral_contrast,
        "zcr": zcr_mean,
        # loudness / dynamics
        "rms": rms_mean,
        "rms_max": rms_max,
        "loudness_db": loudness_db,
        "dynamic_range": dynamic_range,
        "energy": energy,
        # frequency balance
        "low_energy_ratio": low_energy_ratio,
        # rhythm
        "rhythm_complexity": rhythm_complexity,
        # mfcc
        "mfcc": mfcc_mean,
    }
