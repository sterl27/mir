"""
db.py — SQLite metadata store for mastered tracks.

Schema:
    tracks(
        id          TEXT PRIMARY KEY,   -- UUID
        input_path  TEXT,
        output_path TEXT,
        features    TEXT,               -- JSON blob
        embedding   BLOB,               -- numpy float32 bytes
        lufs        REAL,
        target      TEXT,
        source      TEXT,               -- 'rules' | 'reference' | 'blend'
        created_at  TEXT
    )
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

DB_PATH = Path(__file__).parent / "data" / "mir.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _init():
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tracks (
            id          TEXT PRIMARY KEY,
            input_path  TEXT NOT NULL,
            output_path TEXT,
            features    TEXT,
            embedding   BLOB,
            lufs        REAL,
            target      TEXT,
            source      TEXT,
            created_at  TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


_init()


def insert(
    input_path: str,
    output_path: Optional[str],
    features: dict,
    embedding: Optional[np.ndarray],
    lufs: Optional[float],
    target: str = "streaming",
    source: str = "rules",
) -> str:
    """Insert a mastered track record. Returns the new UUID."""
    track_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    emb_bytes = embedding.astype(np.float32).tobytes() if embedding is not None else None
    features_json = json.dumps(features)

    conn = _connect()
    conn.execute(
        """
        INSERT INTO tracks
            (id, input_path, output_path, features, embedding, lufs, target, source, created_at)
        VALUES (?,?,?,?,?,?,?,?,?)
        """,
        (track_id, input_path, output_path, features_json, emb_bytes, lufs, target, source, now),
    )
    conn.commit()
    conn.close()
    return track_id


def get(track_id: str) -> Optional[dict]:
    conn = _connect()
    row = conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
    conn.close()
    if row is None:
        return None
    return _row_to_dict(row)


def list_all(limit: int = 100) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM tracks ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [_row_to_dict(r) for r in rows]


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    if d.get("features"):
        d["features"] = json.loads(d["features"])
    if d.get("embedding") and isinstance(d["embedding"], (bytes, bytearray)):
        d["embedding"] = np.frombuffer(d["embedding"], dtype=np.float32).copy()
    return d
