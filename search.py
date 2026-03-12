"""
search.py — FAISS vector index for reference track similarity search.

Usage:
    index = ReferenceIndex()
    index.add(embedding, metadata)   # add a mastered reference track
    results = index.query(embedding, k=5)  # find 5 nearest references
    index.save()   # persist to disk
    index.load()   # restore from disk
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

INDEX_DIR = Path(__file__).parent / "data"
INDEX_FILE = INDEX_DIR / "index.faiss"
META_FILE  = INDEX_DIR / "index_meta.pkl"


class ReferenceIndex:
    """
    Wraps a FAISS flat L2 index + parallel metadata list.
    Thread-safe for read; single-writer.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self._meta: list[dict] = []
        self._index = None  # lazy — import faiss only when needed
        self._load_or_create()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, embedding: np.ndarray, metadata: dict) -> int:
        """
        Add an embedding + metadata dict to the index.
        metadata should contain mastering parameters relevant for blending.

        Returns the new entry's integer ID.
        """
        import faiss

        vec = self._normalise(embedding)
        self._index.add(vec.reshape(1, -1))
        self._meta.append(metadata)
        entry_id = len(self._meta) - 1
        self.save()
        return entry_id

    def query(self, embedding: np.ndarray, k: int = 5) -> list[dict]:
        """
        Return up to k nearest reference track metadata dicts.
        Each dict has an extra key 'distance' (L2 dist, lower = closer).
        Returns [] if the index is empty.
        """
        import faiss

        n = self._index.ntotal
        if n == 0:
            return []

        k = min(k, n)
        vec = self._normalise(embedding).reshape(1, -1)
        distances, indices = self._index.search(vec, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            entry = dict(self._meta[idx])
            entry["distance"] = float(dist)
            results.append(entry)
        return results

    def save(self):
        import faiss

        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(INDEX_FILE))
        with open(META_FILE, "wb") as f:
            pickle.dump(self._meta, f)

    def __len__(self) -> int:
        return self._index.ntotal if self._index else 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_or_create(self):
        import faiss

        if INDEX_FILE.exists() and META_FILE.exists():
            try:
                self._index = faiss.read_index(str(INDEX_FILE))
                with open(META_FILE, "rb") as f:
                    self._meta = pickle.load(f)
                # Rebuild with correct dim if stored dim differs
                if self._index.d != self.dim:
                    print(
                        f"[search] Index dim mismatch ({self._index.d} vs {self.dim}), rebuilding."
                    )
                    self._create_empty()
                return
            except Exception as e:
                print(f"[search] Could not load index ({e}), creating fresh.")

        self._create_empty()

    def _create_empty(self):
        import faiss

        self._index = faiss.IndexFlatL2(self.dim)
        self._meta = []

    @staticmethod
    def _normalise(vec: np.ndarray) -> np.ndarray:
        vec = np.array(vec, dtype=np.float32).flatten()
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec
