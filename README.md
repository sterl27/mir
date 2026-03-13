# MIR — Smart Mastering Pipeline

Automated mastering for any genre. Drop a track in, get a streaming-ready master out.

Analyzes audio with MIR features, finds similar reference masters via vector search, and applies an adaptive DSP chain targeting professional loudness standards.

---

## How It Works

```
Audio File
    ↓
Ingest (44.1kHz stereo + 22kHz mono)
    ↓
MIR Analysis (BPM, key, spectral, dynamics)
    ↓
CLAP Embedding (512-dim audio fingerprint)
    ↓
FAISS Reference Search (top-5 nearest masters)
    ↓
Decision Engine (rules + reference blend)
    ↓
DSP Chain (EQ → Compress → Saturate → Limit)
    ↓
Loudness Normalize (EBU R128)
    ↓
Mastered WAV (24-bit)
    ↓
Sync to Google Stitch (cloud)
```

---

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.9+. CLAP model (~1 GB) downloads automatically on first run via HuggingFace. Use `--no-clap` to skip it.

---

## CLI Usage

### Master a single track

```bash
python cli.py master track.wav
python cli.py master track.wav --output mastered.wav --target streaming
python cli.py master track.wav --target club
python cli.py master track.wav --no-clap   # faster, skips embedding model
```

**Loudness targets:**

| Target     | LUFS  | Use case                  |
|------------|-------|---------------------------|
| `streaming`| -9    | Spotify, Apple Music, YouTube |
| `club`     | -8    | DJ / EDM releases         |
| `cinematic`| -14   | Film, sync licensing      |

### Batch master a folder

```bash
python cli.py batch ./raw/ ./mastered/
python cli.py batch ./raw/ ./mastered/ --target club
```

### Add a reference track

Teach the system what a good master sounds like. The more references you add, the smarter the decisions get.

```bash
python cli.py add-reference pro_master.wav
python cli.py add-reference ref.wav --params '{"air_db": 4.0, "comp_ratio": 2.5}'
```

### Analyze a track (no mastering)

```bash
python cli.py analyze track.wav
```

Prints BPM, key, spectral centroid, dynamic range, low-energy ratio, and more.

### List mastered tracks

```bash
python cli.py list
python cli.py list -n 50
```

### Google Stitch sync

```bash
python cli.py stitch                # check connection, list tools
python cli.py stitch --import-refs  # pull reference library from cloud
```

---

## DSP Chain

Applied in order on every master:

| Stage | Device | Key Settings |
|---|---|---|
| 1 | High-pass filter | 20 Hz cutoff |
| 2 | Low shelf | ±2 dB @ 120 Hz (adaptive) |
| 3 | Mid cut | ~-2 dB @ 250 Hz (mud removal) |
| 4 | Presence boost | +1 dB @ 5 kHz |
| 5 | Air shelf | +2–4 dB @ 12 kHz (adaptive) |
| 6 | Compressor | 2:1 ratio, 30ms attack (adaptive) |
| 7 | Soft clip | -0.3 dBFS threshold (saturation) |
| 8 | Limiter | -0.8 dBTP ceiling |
| 9 | Loudness normalise | EBU R128 to target LUFS |

All parameters adapt to the track's MIR features and reference matches.

---

## Decision Engine

Parameters are set in two passes:

1. **Rules** — derived directly from MIR analysis:
   - High low-energy ratio → cut low shelf
   - Dark spectral rolloff → boost air EQ
   - High dynamic range → stronger compression
   - Quiet RMS → more limiter gain

2. **Reference blend** — if similar masters exist in the index, their stored parameters are averaged with the rule output (50/50). More references = more accurate decisions.

---

## File Structure

```
mir/
├── ingest.py       Load any audio format → stereo + mono arrays
├── analyze.py      Librosa MIR feature extraction
├── embed.py        CLAP embeddings (HuggingFace) + MIR fallback
├── search.py       FAISS IndexFlatL2 reference library
├── decide.py       Mastering decision engine + MasteringParams
├── master.py       Pedalboard DSP chain + pyloudnorm
├── pipeline.py     End-to-end orchestrator
├── cli.py          Click CLI
├── db.py           SQLite track history
├── stitch.py       Google Stitch cloud sync
├── .mcp.json       MCP server config (Claude Code)
├── requirements.txt
└── data/           Auto-created
    ├── mir.db          SQLite database
    ├── index.faiss     FAISS vector index
    └── index_meta.pkl  Reference metadata
```

---

## Python API

```python
from pipeline import run, add_reference, batch

# Master one track
result = run("vocal.wav", target="streaming")
print(result["lufs"])           # -9.1
print(result["params"].source)  # "blend" | "rules"

# Add a reference
add_reference("great_master.wav")

# Batch
results = batch("./raw/", "./mastered/", target="streaming")
```

---

## Google Stitch Integration

Mastering results auto-sync to Stitch after every run. This enables:

- Access your track history and reference library from any machine
- Share reference libraries across a team
- Feed mastered data into the Musaix AI pipeline for training

Configure your API key:

```bash
export STITCH_API_KEY="your-key-here"
```

Or edit `.mcp.json` directly. The key in `.mcp.json` also enables Stitch MCP tools inside Claude Code sessions.

---

## Musaix Pro Architecture (Agentic AI Music OS)

Musaix Pro is designed as a multi-layered, agentic production pipeline covering ideation → generation → production → mastering → distribution.

### 1) Core Operating Layers

- **Lyric & Prompt Layer**
  - Persona Engine + Lyric Generator for thematic identity, songwriting direction, and model-ready prompts.
- **Generation Layer**
  - Model orchestration for draft and alternate renders (e.g., Suno/Udio workflows).
- **Ingest & Production Layer**
  - Stem separation, segmentation, and DAW handoff (including Ableton template-driven sessions).
- **Analysis Layer (MIR)**
  - Tempo, key, timbre, spectral profile, dynamics, and structure detection.
- **Intelligence Layer**
  - Style Evolution Engine with feedback loops to tune future prompt/model parameters from prior performance outcomes.

### 2) Multi-Agent System

- **Router Agent** — routes work across lyric, generation, MIR, mix/master, and publishing subsystems.
- **Lyric/Hook Agents** — optimize verse quality and melodic recall.
- **Beat Analyst Agent** — interprets MIR outputs and proposes structural improvements.
- **Mix/Master Coaches** — provide adaptive EQ, dynamics, saturation, and loudness strategy guidance.
- **Recall Agent** — retrieves high-performing historical prompts/tracks from memory stores.

### 3) Data & Storage Infrastructure

- **Supabase (PostgreSQL)** — track metadata, lyrics, sessions, and analytics.
- **Pinecone (Vector DB)** — CLAP/text embeddings for similarity, retrieval, and RAG-style context.
- **Object Storage** — source WAVs, stems, exports, and rendered media assets.

### 4) Technical Stack

- **Frontend** — Next.js + Tailwind CSS + shadcn/ui ("Liquid Noir" 2026 visual system).
- **Backend** — FastAPI services or Next.js route handlers.
- **Processing** — Python workers (Librosa/Essentia MIR), DSP chain execution, and FFmpeg rendering.
- **Automation** — YouTube API integration for scheduled publishing and analytics ingestion.

### Where this repository fits

This repository implements the MIR/mastering intelligence layer in that larger architecture:

```
Musaix Upload
    ↓
MIR Worker (analyze.py)
    ↓
Embedding Worker (embed.py)
    ↓
Reference Search (search.py + FAISS / Stitch)
    ↓
Mastering Decision Agent (decide.py)
    ↓
DSP Render Worker (master.py)
    ↓
Track History + Sync (db.py + stitch.py)
```

`pipeline.run()` can be called directly from the Musaix backend as a background mastering task.
