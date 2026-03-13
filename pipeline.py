"""
pipeline.py — End-to-end mastering orchestrator.

Single entry point:

    result = run(
        input_path  = "track.wav",
        output_path = "track_mastered.wav",
        target      = "streaming",   # streaming | club | cinematic
        use_clap    = True,          # False = MIR fallback embedding
        store       = True,          # save to SQLite db
    )

    result = {
        "output_path": str,
        "track_id":    str,
        "lufs":        float,
        "params":      MasteringParams,
        "features":    dict,
        "references":  list[dict],
    }
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

import ingest
import analyze
import embed as embed_mod
import search as search_mod
import decide
import master
import db


def run(
    input_path: str,
    output_path: Optional[str] = None,
    target: str = "streaming",
    use_clap: bool = True,
    store: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Full mastering pipeline for a single track.

    Args:
        input_path:  Path to raw audio file.
        output_path: Where to write mastered WAV. Defaults to
                     <input_stem>_mastered.wav in same dir.
        target:      Loudness preset — streaming | club | cinematic.
        use_clap:    Use CLAP embeddings. Falls back to MIR on failure.
        store:       Persist results to SQLite.
        verbose:     Print progress steps.

    Returns:
        dict with output_path, track_id, lufs, params, features, references.
    """
    input_path = str(input_path)
    if output_path is None:
        p = Path(input_path)
        output_path = str(p.parent / f"{p.stem}_mastered.wav")

    def log(msg):
        if verbose:
            print(f"[pipeline] {msg}")

    # 1. Load audio
    log(f"Loading: {input_path}")
    audio = ingest.load(input_path)

    # 2. MIR feature extraction
    log("Extracting MIR features...")
    features = analyze.extract(audio["mono"], audio["sr_analysis"])

    # 3. Audio embedding
    log("Generating audio embedding...")
    embedding = embed_mod.generate(audio["mono"], audio["sr_analysis"], use_clap=use_clap)

    # 4. Reference search
    log("Searching reference library...")
    ref_index = search_mod.ReferenceIndex(dim=len(embedding))
    references = ref_index.query(embedding, k=5)
    log(f"Found {len(references)} reference(s).")

    # 5. Mastering decisions
    log("Computing mastering parameters...")
    params = decide.from_analysis(features, references=references or None, target=target)
    log(f"Source: {params.source} | target: {params.target_lufs} LUFS")

    # 6. DSP mastering chain
    log("Applying mastering chain...")
    mastered = master.apply(audio["stereo"], audio["sr_master"], params)

    # 7. Measure final loudness
    meter = pyln.Meter(audio["sr_master"])
    try:
        lufs = float(meter.integrated_loudness(mastered.T))
    except Exception:
        lufs = float("nan")
    log(f"Output LUFS: {lufs:.1f}")

    # 8. Render
    log(f"Writing: {output_path}")
    master.render(audio["stereo"], audio["sr_master"], params, output_path)

    # 9. Store in DB
    track_id = None
    if store:
        track_id = db.insert(
            input_path=input_path,
            output_path=output_path,
            features=features,
            embedding=embedding,
            lufs=lufs,
            target=target,
            source=params.source,
        )
        log(f"Saved to DB: {track_id}")

    result = {
        "input_path": input_path,
        "output_path": output_path,
        "track_id": track_id,
        "lufs": lufs,
        "params": params,
        "features": features,
        "references": references,
    }

    # Optional: sync result to Google Stitch cloud
    try:
        import stitch as stitch_mod
        stitch_mod.sync_result_to_stitch(result)
    except Exception:
        pass  # Stitch is optional — never block the pipeline

    log("Done.")
    return result


def add_reference(
    mastered_path: str,
    params_override: Optional[dict] = None,
    use_clap: bool = True,
    verbose: bool = True,
) -> int:
    """
    Add a professionally mastered track to the reference library.

    The mastering parameters of this track will be learned and used
    to guide future mastering decisions.

    Args:
        mastered_path:   Path to a mastered audio file.
        params_override: Optional dict of known mastering params to store
                         (e.g. {"air_db": 3.0, "comp_ratio": 2.5}).
        use_clap:        Use CLAP for embedding.
        verbose:         Print progress.

    Returns:
        Index ID of the new reference entry.
    """

    def log(msg):
        if verbose:
            print(f"[ref] {msg}")

    log(f"Loading reference: {mastered_path}")
    audio = ingest.load(mastered_path)

    log("Extracting features...")
    features = analyze.extract(audio["mono"], audio["sr_analysis"])

    log("Generating embedding...")
    embedding = embed_mod.generate(audio["mono"], audio["sr_analysis"], use_clap=use_clap)

    # Measure loudness
    meter = pyln.Meter(audio["sr_master"])
    try:
        lufs = float(meter.integrated_loudness(audio["stereo"].T))
    except Exception:
        lufs = float("nan")

    # Build metadata for the reference entry
    metadata = {
        "path": mastered_path,
        "lufs": lufs,
        "spectral_centroid": features["spectral_centroid"],
        "dynamic_range": features["dynamic_range"],
        # default mastering param estimates from the mastered track's own features
        "air_db": 2.0 + max(0, (8000 - features["spectral_rolloff"]) / 1000),
        "presence_db": 1.0,
        "mid_cut_db": -1.5,
        "low_shelf_db": 0.0,
        "comp_ratio": 2.0,
        "comp_threshold_db": -18.0,
        "comp_makeup_db": 2.0,
    }
    if params_override:
        metadata.update(params_override)

    ref_index = search_mod.ReferenceIndex(dim=len(embedding))
    entry_id = ref_index.add(embedding, metadata)
    log(f"Reference added at index {entry_id}. Library size: {len(ref_index)}")
    return entry_id


def batch(
    input_dir: str,
    output_dir: str,
    target: str = "streaming",
    use_clap: bool = True,
    extensions: tuple = (".wav", ".mp3", ".flac", ".aiff", ".aif"),
    verbose: bool = True,
) -> list[dict]:
    """
    Batch master all audio files in input_dir → output_dir.

    Returns list of result dicts (one per file).
    """
    from tqdm import tqdm

    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = [f for f in input_dir.iterdir() if f.suffix.lower() in extensions]
    if not files:
        print(f"[batch] No audio files found in {input_dir}")
        return []

    results = []
    for f in tqdm(files, desc="Mastering", unit="track"):
        out = output_dir / f"{f.stem}_mastered.wav"
        try:
            result = run(
                input_path=str(f),
                output_path=str(out),
                target=target,
                use_clap=use_clap,
                store=True,
                verbose=verbose,
            )
            results.append(result)
        except Exception as e:
            print(f"[batch] FAILED {f.name}: {e}")
            results.append({"input": str(f), "error": str(e)})

    return results
