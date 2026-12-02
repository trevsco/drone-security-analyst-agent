# System Architecture: Drone Security Analyst Agent

## 1. High-Level Pipeline Overview

The Drone Security Analyst Agent uses a **modular event-driven pipeline** that ingests synchronized telemetry and video frames, extracts structured semantic observations via a pluggable VLM layer, tracks temporal context across the day, indexes every frame for sub-second retrieval, triggers real-time security alerts, and exposes a LangChain-powered conversational analyst.

```mermaid
flowchart LR
    subgraph Ingestion["1. Ingestion & Simulation Layer"]
        T["Telemetry Stream<br/>(Timestamp, Zone, Alt, Battery)"]
        V["Video Frame Stream<br/>(OpenCV MP4 / Synthetic Frames / Text)"]
    end

    subgraph Analysis["2. Visual Analysis Layer (Pluggable VLM)"]
        VLM["FrameAnalyzer Interface<br/>- SimulatedVLMAnalyzer<br/>- BLIPCaptionAnalyzer<br/>- CLIPZeroShotAnalyzer"]
    end

    subgraph StateAndRules["3. Context & Security Engine"]
        CTX["PatrolContextManager<br/>(Daily Entity Counts, Loitering Window)"]
        ALERT["SecurityAlertEngine<br/>(Curfew Loitering, Repeat Entry,<br/>Restricted Zone, Low Battery)"]
    end

    subgraph Indexing["4. Cross-Domain Indexing Layer"]
        DB[("SQLite + FTS5 + Vector/TF-IDF Index<br/>- frames<br/>- frame_objects<br/>- frames_fts<br/>- alerts")]
    end

    subgraph AgentLayer["5. LangChain Security Analyst & Outputs"]
        LC["LangChain Tool-Calling Agent<br/>(Rule/Local Fallback + Optional LLM)"]
        SUM["1-Sentence & Detailed<br/>Video Summarizer"]
        QA["Interactive Follow-up Q&A"]
        CLI["CLI / Demo / Reports"]
    end

    T --> VLM
    V --> VLM
    VLM --> CTX
    CTX --> ALERT
    VLM --> DB
    CTX --> DB
    ALERT --> DB
    DB --> LC
    LC --> SUM
    LC --> QA
    ALERT --> CLI
    SUM --> CLI
    QA --> CLI
```

---

## 2. Frame-by-Frame Sequence Flow

```mermaid
sequenceDiagram
    participant Sim as Telemetry & Frame Source
    participant VLM as VLM / Frame Analyzer
    participant Ctx as PatrolContextManager
    participant Rules as SecurityAlertEngine
    participant Idx as FrameIndexStore (SQLite+FTS5)
    participant Agent as LangChain Analyst Agent

    Sim->>VLM: TelemetryRecord + VideoFrame (frame_id, timestamp, zone)
    VLM-->>Ctx: FrameAnalysis (caption, detected_objects, confidence)
    Ctx->>Ctx: Update daily entity sighting counts & dwell window
    Ctx-->>Rules: Enriched Context (repeat_count, dwell_frames, hour)
    Rules->>Rules: Evaluate security & drone-health rules
    Rules-->>Idx: Persist SecurityAlert(s) if triggered
    VLM-->>Idx: Persist Frame + Normalized Objects + FTS5 Token Entry
    Note over Agent,Idx: Operator / Automated Digest Queries
    Agent->>Idx: query_by_object / query_by_time / semantic_search / get_alerts
    Idx-->>Agent: Matching Frames + Citations
    Agent-->>Agent: Synthesize 1-sentence summary or Q&A response
```

---

## 3. Component Design & Justifications

### A. Pluggable VLM Analysis (`vlm_analyzer.py`)
We define an abstract `FrameAnalyzer` interface with three concrete adapters:
1. **`SimulatedVLMAnalyzer` (Default for deterministic testing/CI):** Parses synthetic/annotated frames and generates realistic security captions and object records with zero GPU/network overhead.
2. **`CLIPZeroShotAnalyzer` (`openai/clip-vit-base-patch32`):** Best suited for **fast zero-shot classification** against fixed security labels (`"person loitering"`, `"blue pickup truck"`, `"delivery van"`, `"empty gate"`).
3. **`BLIPCaptionAnalyzer` (`Salesforce/blip-image-captioning-base`):** Best suited for **open-ended descriptive captioning** when unexpected objects appear.

**Why support both BLIP and CLIP (plus simulation)?**
- **CLIP** excels at high-throughput classification and image-text similarity scoring, making it ideal for filtering and semantic frame indexing, but it cannot invent free-form object descriptions outside its candidate prompts.
- **BLIP** produces rich natural-language captions (`"a blue pickup truck parked near a garage"`) that feed directly into text indexing and LLM reasoning, at slightly higher compute cost.
- Having a unified `FrameAnalyzer` abstraction lets the pipeline combine or swap them (and run offline via `SimulatedVLMAnalyzer` or OpenCV synthetic frames) without changing downstream indexing or agent logic.

### B. Cross-Domain Frame-by-Frame Indexing (`indexer.py`)
We chose **SQLite (`frames`, `frame_objects`, `alerts`) + SQLite FTS5 (`frames_fts`) + Lightweight TF-IDF Cosine Ranking**:
- **Structured SQL queries:** Exact filtering by time window (`00:00`–`01:00`), object label (`truck`), color (`blue`), or zone (`Main Gate`).
- **FTS5 full-text search:** Sub-millisecond lexical search across captions and object attributes (`"Ford F150"`, `"loitering"`).
- **Semantic similarity scoring:** Computes TF-IDF vector cosine similarity across indexed frame documents so natural-language queries (e.g., `"suspicious activity near entrance at night"`) rank relevant frames even without exact keyword matches—with zero external vector DB server required.

### C. Stateful Context Manager (`context_manager.py`) & Alert Engine (`alert_engine.py`)
Single-frame VLM detections miss temporal patterns. `PatrolContextManager` maintains:
- **Daily Entity Ledger:** Normalizes entity signatures (e.g., `"blue ford f150"`) and records every entry timestamp and zone, enabling alerts like *"Blue Ford F150 entered twice today (08:15, 12:00)"*.
- **Zone Dwell Window:** Tracks consecutive sightings of a person in sensitive zones to distinguish brief pass-throughs from **loitering** (`>= 2` consecutive frames or curfew presence).

### D. LangChain Security Analyst Agent (`agent.py`)
Built with `langchain_core.tools` (`@tool`) wrapping the `FrameIndexStore` and `PatrolContextManager`:
- **Tool-Calling Mode (Optional LLM):** Uses any configured LangChain chat model (OpenAI / Gemini / Ollama) to dynamically invoke index tools.
- **Deterministic Local Analyst Mode (Default when no API key is set):** Inspects user intent, calls the exact same LangChain `@tool` instances (`query_frames_by_object`, `query_frames_by_time`, `search_frames_semantic`, `get_security_alerts`, `summarize_patrol_video`), and synthesizes grounded answers with exact frame citations—ensuring 100% reliability during offline evaluation.
