# Engineering Report: Drone Security Analyst Agent

## 1. Problem Statement & Approach
Fixed properties using docked autonomous drones need continuous monitoring across synchronized **telemetry streams** (timestamp, zone, altitude, battery) and **video feeds** without constant human supervision. This prototype implements an end-to-end **Drone Security Analyst Agent** featuring:
1. **Synchronized Telemetry & Video Ingestion** (`simulator.py`, `vlm_analyzer.py`)
2. **Stateful Cross-Frame Context Tracking** (`context_manager.py`)
3. **Real-Time Rule & Context Alerting** (`alert_engine.py`)
4. **Cross-Domain Frame-by-Frame Indexing** (`indexer.py`)
5. **LangChain Security Analyst Agent with 1-Sentence Video Summarization & Follow-up Q&A** (`agent.py`)

---

## 2. Key Assumptions & Design Choices

### A. VLM Selection: BLIP vs. CLIP vs. Simulated VLM
- **CLIP (`openai/clip-vit-base-patch32`):** Excels at fast zero-shot classification against predefined security prompts (e.g., `"person loitering near a gate"`, `"blue Ford F150 pickup truck"`), making it well suited for alert gating and embedding-based search. However, CLIP cannot generate open-ended descriptions for unexpected objects.
- **BLIP (`Salesforce/blip-image-captioning-base`):** Generates free-form natural-language image captions that enrich full-text indexing and conversational Q&A, at slightly higher inference cost.
- **Unified `FrameAnalyzer` Abstraction:** Our `vlm_analyzer.py` exposes `SimulatedVLMAnalyzer`, `BLIPCaptionAnalyzer`, and `CLIPZeroShotAnalyzer` behind a single interface (`analyze(frame) -> FrameAnalysis`), plus `extract_video_frames_opencv()` for `.mp4` ingestion. This ensures deterministic, zero-GPU execution during testing while allowing drop-in Hugging Face VLM inference on GPU hosts.

### B. Cross-Domain Indexing: SQLite + FTS5 + TF-IDF Cosine Ranking
Rather than adding an external vector database dependency, `FrameIndexStore` combines:
- Normalized relational tables (`frames`, `frame_objects`, `alerts`) for exact temporal (`00:00`–`01:00`) and attribute (`truck`, `Ford F150`, `blue`) queries.
- **SQLite FTS5** with BM25 ranking for fast lexical search.
- **TF-IDF cosine similarity** for natural-language semantic ranking across frame captions and object metadata.

### C. LangChain Agent Design
`build_langchain_tools()` registers six LangChain `@tool` functions (`query_frames_by_object`, `query_frames_by_time`, `search_frames_semantic`, `get_security_alerts`, `get_entity_history`, `summarize_patrol_video`). When an `OPENAI_API_KEY` or `GOOGLE_API_KEY` is present and `use_llm=True`, the agent binds these tools to an LLM; otherwise, it routes queries deterministically through the exact same LangChain tools so answers are fast, reproducible, and hallucination-free.

---

## 3. Verification & Scalability
See `docs/TESTING.md` and `docs/Drone_Security_Analyst_Report.pdf` for the full test matrix, live CLI outputs, and 1,000-frame benchmark results.

---

## 4. AI Tools Used & Human Customization
- **AI-Assisted Acceleration:** Used AI coding assistance to scaffold Pydantic data models, SQLite FTS5 schema SQL, LangChain `@tool` wrappers, ReportLab PDF generation, and `pytest` cases.
- **Engineering Review & Customization:** Refined the curfew window (`22:00–05:59`), multi-frame dwell loitering threshold, vehicle entity-key normalization (`Blue Ford F150` across separate zones), and offline-safe fallback paths across both VLM and LangChain layers.

---

## 5. Future Improvements (Without Time Constraints)
1. **Multimodal Video-Native VLMs:** Upgrade to Qwen2.5-VL or Gemini Vision for multi-frame temporal reasoning and license-plate OCR directly from video clips.
2. **Dense Vector Embeddings:** Store CLIP/SigLIP image embeddings in `sqlite-vec` or FAISS for visual similarity search (*"find frames visually similar to this suspicious vehicle"*).
3. **Live RTSP + WebSocket SOC Dashboard:** Stream real-time drone RTSP feeds and push alerts to a web dashboard with annotated bounding boxes.

---

## 6. Demo Video References
- **Voiceover Walkthrough Video:** `[Insert Google Drive Voiceover Demo Video Link Here]`
- **Demo Script:** `docs/DEMO_VOICEOVER_SCRIPT.md` (covers architecture, live 24h patrol + `artifacts/patrol_demo.mp4`, bonus 1-sentence summary & interactive Q&A, and 1,000-frame scalability benchmark + `pytest`).
- **To embed your link into the PDF:** Run `.\.venv\Scripts\python.exe scripts/generate_report.py --video-url "<YOUR_DRIVE_URL>"`.
