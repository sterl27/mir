"""
stitch.py — Google Stitch MCP integration for the mastering pipeline.

Provides push/pull of mastering results and reference data to/from
Google Stitch, enabling cloud sync, multi-device access, and team
collaboration on the reference library.

Usage:
    from stitch import StitchClient

    client = StitchClient()
    client.push_result(track_id, features, params, lufs)
    refs = client.pull_references(limit=50)

The client uses the Stitch MCP API key configured in .mcp.json.
Set STITCH_API_KEY env var to override.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Optional

import urllib.request
import urllib.error

STITCH_API_KEY = os.environ.get(
    "STITCH_API_KEY",
    "AQ.Ab8RN6Ie77M5Qwk9Um2gchhfffe8xV_w4MrugR3d2_T6DSjk9A",
)
STITCH_BASE_URL = "https://stitch.googleapis.com"


class StitchClient:
    """
    Thin HTTP client for Google Stitch MCP endpoints.

    Automatically discovers available tools from the MCP server on first use.
    Falls back gracefully if the server is unreachable.
    """

    def __init__(self, api_key: str = STITCH_API_KEY):
        self.api_key = api_key
        self._tools: Optional[list] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def tools(self) -> list:
        """List available MCP tools from the Stitch server."""
        if self._tools is None:
            response = self._request("GET", "/mcp")
            self._tools = response.get("tools", [])
        return self._tools

    def push_result(
        self,
        track_id: str,
        input_path: str,
        features: dict,
        params,           # MasteringParams dataclass
        lufs: float,
        target: str = "streaming",
    ) -> dict:
        """
        Push a mastering result to Stitch cloud storage.
        Returns the Stitch response (usually an inserted record ID).
        """
        payload = {
            "track_id": track_id,
            "input_path": input_path,
            "lufs": lufs,
            "target": target,
            "features": {
                k: v for k, v in features.items() if k != "mfcc"
            },
            "params": {
                "air_db": params.air_db,
                "presence_db": params.presence_db,
                "mid_cut_db": params.mid_cut_db,
                "low_shelf_db": params.low_shelf_db,
                "comp_ratio": params.comp_ratio,
                "comp_threshold_db": params.comp_threshold_db,
                "comp_makeup_db": params.comp_makeup_db,
                "target_lufs": params.target_lufs,
                "source": params.source,
            },
        }
        return self._mcp_call("push_mastering_result", payload)

    def pull_references(self, limit: int = 50) -> list[dict]:
        """
        Pull mastered reference tracks from Stitch.
        Returns a list of metadata dicts usable as reference entries.
        """
        result = self._mcp_call("list_mastering_results", {"limit": limit})
        return result.get("items", [])

    def push_reference(self, metadata: dict) -> dict:
        """Push a local reference entry to Stitch for sharing."""
        return self._mcp_call("add_reference_track", metadata)

    def health(self) -> dict:
        """Check Stitch server health."""
        return self._request("GET", "/mcp/health")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _mcp_call(self, tool_name: str, arguments: dict) -> dict:
        """Call a named MCP tool via HTTP POST."""
        body = json.dumps({
            "tool": tool_name,
            "arguments": arguments,
        }).encode()
        return self._request("POST", "/mcp/call", body)

    def _request(self, method: str, path: str, body: bytes = None) -> dict:
        url = STITCH_BASE_URL + path
        headers = {
            "X-Goog-Api-Key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body_text = e.read().decode(errors="replace")
            raise RuntimeError(f"Stitch HTTP {e.code}: {body_text}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Stitch unreachable: {e.reason}") from e


# ---------------------------------------------------------------------------
# Pipeline integration helpers
# ---------------------------------------------------------------------------

def sync_result_to_stitch(pipeline_result: dict) -> bool:
    """
    Sync a pipeline.run() result dict to Stitch.
    Safe to call — returns False and prints a warning on failure.
    """
    client = StitchClient()
    try:
        client.push_result(
            track_id=pipeline_result.get("track_id", "unknown"),
            input_path=pipeline_result.get("output_path", ""),
            features=pipeline_result.get("features", {}),
            params=pipeline_result["params"],
            lufs=pipeline_result.get("lufs", 0.0),
        )
        print("[stitch] Result synced to cloud.")
        return True
    except Exception as e:
        print(f"[stitch] Sync failed (non-fatal): {e}")
        return False


def import_references_from_stitch(index) -> int:
    """
    Download reference tracks from Stitch and add them to a local FAISS index.

    Args:
        index: ReferenceIndex instance from search.py

    Returns:
        Number of new references added.
    """
    import embed as embed_mod
    import ingest as ingest_mod

    client = StitchClient()
    try:
        refs = client.pull_references(limit=200)
    except Exception as e:
        print(f"[stitch] Could not pull references: {e}")
        return 0

    added = 0
    for ref in refs:
        try:
            path = ref.get("input_path") or ref.get("path")
            if not path:
                continue
            audio = ingest_mod.load(path)
            emb = embed_mod.generate(audio["mono"], audio["sr_analysis"], use_clap=False)
            meta = {k: v for k, v in ref.items() if k not in ("embedding",)}
            index.add(emb, meta)
            added += 1
        except Exception as e:
            print(f"[stitch] Skipped ref {ref.get('track_id', '?')}: {e}")

    print(f"[stitch] Imported {added} references from cloud.")
    return added
