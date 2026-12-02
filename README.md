# Drone Security Analyst Agent

An autonomous **Drone Security Analyst Agent** prototype for a docked property-monitoring drone. It fuses live drone telemetry with video frame analysis, tracks cross-frame daily context, triggers real-time security alerts, indexes every frame in a searchable SQLite + FTS5 + TF-IDF database, and exposes a LangChain-powered conversational analyst with **1-sentence video summarization** and **interactive follow-up Q&A**.

---

## 1. Key Features

- **Telemetry & Video Fusion (`simulator.py`, `vlm_analyzer.py`)**
  - Synchronizes drone telemetry (`timestamp`, `location`, `altitude_m`, `battery_pct`, `flight_mode`) with video frames.
  - Supports **Simulated VLM** (fast deterministic stream + OpenCV/Pillow synthetic HUD surveillance frames & MP4 generation), **OpenCV Video Extraction** (`extract_video_frames_opencv`), **Hugging Face BLIP** (`Salesforce/blip-image-captioning-base`), and **Hugging Face CLIP** (`openai/clip-vit-base-patch32`).
- **Context-Aware Security & Alert Engine (`context_manager.py`, `alert_engine.py`)**
  - Tracks daily entity appearances across zones (e.g., *"Blue Ford F150 spotted 2 times today (08:15, 12:00)"*).
  - Detects consecutive-frame loitering and curfew violations (`22:00–05:59`), triggering `CRITICAL` alerts such as `"Person loitering at main gate, 00:01."`.
  - Flags restricted zone intrusions (`Restricted Storage`) and low drone battery (`< 20%`).
- **Cross-Domain Frame-by-Frame Indexing (`indexer.py`)**
  - Stores structured frame records, normalized object attributes, SQLite **FTS5** full-text index, and **TF-IDF cosine similarity** ranking for natural-language queries (e.g., *"show all truck events"*, *"00:00 to 01:00"*).
- **LangChain Security Analyst Agent + Bonus Features (`agent.py`)**
  - Exposes LangChain `@tool` wrappers over the frame index and context ledger.
  - **Bonus 1:** 1-sentence executive video summary + structured patrol digest.
  - **Bonus 2:** Conversational follow-up Q&A (*"What objects were in the video?"*, *"How many times did the blue Ford F150 enter today?"*).

---

## 2. Project Structure

```text
drone-security-analyst-agent/
├── docs/
│   ├── ARCHITECTURE.md               # Pipeline diagrams (Mermaid) & VLM/indexing trade-offs
│   ├── FEATURE_SPEC.md               # Property owner value proposition & core requirements
│   ├── TESTING.md                    # QA test matrix & execution guide
│   ├── DEMO_VOICEOVER_SCRIPT.md      # Step-by-step narration script for demo video
│   └── Drone_Security_Analyst_Report.pdf
├── scripts/
│   └── generate_report.py            # Generates the PDF evaluation report from live run outputs
├── src/drone_security/
│   ├── models.py                     # Pydantic schemas (TelemetryRecord, VideoFrame, SecurityAlert)
│   ├── simulator.py                  # 24h patrol simulator, OpenCV synthetic frames & MP4 builder
│   ├── vlm_analyzer.py               # Pluggable FrameAnalyzer (Simulated, BLIP, CLIP, OpenCV)
│   ├── context_manager.py            # Daily entity ledger & zone loitering dwell tracker
│   ├── alert_engine.py               # Real-time rule engine (Curfew, Repeat Vehicle, Restricted, Battery)
│   ├── indexer.py                    # SQLite + FTS5 + TF-IDF semantic frame-by-frame indexer
│   ├── agent.py                      # LangChain @tool Security Analyst (Summary + Follow-up Q&A)
│   ├── pipeline.py                   # End-to-end DroneSecurityPipeline orchestrator
│   └── cli.py                        # Rich CLI (`demo`, `benchmark`, `video`)
├── tests/
│   ├── test_indexer.py
│   ├── test_alerts.py
│   └── test_pipeline_and_agent.py
├── pyproject.toml
├── requirements.txt
└── requirements-vlm.txt
```

---

## 3. Setup & Installation

### Prerequisites
- Python **3.10+** (tested on Python 3.12)

### Environment Setup (Windows PowerShell)

```powershell
cd drone-security-analyst-agent
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

*(Optional)* To enable local Hugging Face **BLIP/CLIP** VLM inference or cloud LangChain LLMs:

```powershell
.\.venv\Scripts\pip.exe install -r requirements-vlm.txt
```

---

## 4. Running the Prototype

Run the full 24-hour patrol demo (generates synthetic surveillance frames, compiles `artifacts/patrol_demo.mp4`, runs telemetry+frame fusion, prints alerts, summary, and Q&A):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m drone_security.cli demo
```

Run with interactive follow-up Q&A prompt:

```powershell
.\.venv\Scripts\python.exe -m drone_security.cli demo --interactive
```

Run the 1,000-frame indexing & query scalability benchmark:

```powershell
.\.venv\Scripts\python.exe -m drone_security.cli benchmark --frames 1000
```

Process an `.mp4` video file via OpenCV frame extraction (use `--backend blip` or `--backend clip` after installing `requirements-vlm.txt`):

```powershell
.\.venv\Scripts\python.exe -m drone_security.cli video artifacts/patrol_demo.mp4 --backend simulated --zone "Main Gate" --interactive
```

Regenerate the PDF evaluation report (optionally embedding your uploaded demo video link):

```powershell
.\.venv\Scripts\python.exe scripts/generate_report.py --video-url "https://drive.google.com/..."
```

Run automated QA tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 5. Design Decisions & AI-Assisted Workflow

- **Why Pluggable VLM (`Simulated` / `CLIP` / `BLIP`):** CLIP offers fast zero-shot classification against security labels, whereas BLIP provides open-ended descriptive captions for unknown scenes. Separating `FrameAnalyzer` behind a clean interface allows seamless swapping and deterministic offline testing.
- **Why SQLite + FTS5 + TF-IDF:** Combines exact temporal/object SQL filtering, BM25 full-text search, and lightweight semantic cosine ranking in a single zero-dependency embedded database.
- **AI Tools Used:** Antigravity AI coding assistant accelerated scaffolding of the Pydantic schemas, SQLite FTS5 indexing layer, LangChain `@tool` bindings, and `pytest` cases; architecture trade-offs, security rule thresholds (curfew hours, loitering dwell streak, battery cutoff), and verification scenarios were explicitly reviewed and customized for property security workflows.
