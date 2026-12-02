# Demo Video & Voiceover Script

Record your screen with your microphone enabled while walking through the sections below (approx. 3–5 minutes).

---

## Scene 1: Problem & Architecture Overview (45s)
- **Screen:** Open `docs/ARCHITECTURE.md` and `docs/FEATURE_SPEC.md`.
- **Voiceover:**
  > "Hi, I'm presenting my Drone Security Analyst Agent prototype. Fixed properties using docked autonomous drones need automated 24/7 monitoring instead of raw video feeds. Here is the architecture: synchronized drone telemetry and video frames flow into a pluggable VLM layer supporting BLIP, CLIP, and a simulated/OpenCV stream. Observations update a stateful context manager that tracks repeat vehicles and loitering windows, triggering real-time security alerts while indexing every frame into SQLite with FTS5 and TF-IDF semantic search."

## Scene 2: Live 24-Hour Patrol Demo & Generated Video Frames (90s)
- **Command to run:**
  ```powershell
  $env:PYTHONPATH = "src"
  .\.venv\Scripts\python.exe -m drone_security.cli demo
  ```
- **Screen:** Show the Rich terminal tables (Frame Logs, Alerts, 1-Sentence Video Summary, Q&A) and briefly open `artifacts/patrol_demo.mp4` or `artifacts/frames/frame_001.png` and `frame_006.png`.
- **Voiceover:**
  > "Running `cli demo` generates synthetic HUD-annotated surveillance frames and compiles an MP4 patrol video. Look at the output: Frame 1 at 00:01 detects a person loitering at the Main Gate and immediately fires a CRITICAL `NIGHT_LOITERING` alert. Frame 4 at 08:15 logs a Blue Ford F150 entering the Main Gate, and when the same truck appears at the Garage at 12:00, our context manager detects the repeat sighting and fires a `REPEAT_VEHICLE_ENTRY` alert."

## Scene 3: Bonus Features — Summarization & Follow-Up Q&A (45s)
- **Command to run:**
  ```powershell
  .\.venv\Scripts\python.exe -m drone_security.cli demo --no-media --interactive
  ```
- **Ask live questions:**
  - `What objects were in the video?`
  - `Show all truck events`
  - `How many times did the blue Ford F150 enter today?`
- **Voiceover:**
  > "For the bonus features, the LangChain tool-calling agent generates a concise 1-sentence executive summary of the entire patrol and answers ad-hoc follow-up questions grounded directly in the indexed frame database."

## Scene 4: Scalability Benchmark & Automated QA Tests (45s)
- **Commands to run:**
  ```powershell
  .\.venv\Scripts\python.exe -m drone_security.cli benchmark --frames 1000
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Voiceover:**
  > "Finally, I benchmarked the frame-by-frame indexer with 1,000 frames—ingesting in well under a second and answering object and semantic queries in milliseconds—and verified all requirements with our automated `pytest` suite."
