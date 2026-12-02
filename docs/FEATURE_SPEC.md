# Feature Specification: Drone Security Analyst Agent

## 1. Overview & Value to Property Owners
Fixed properties (warehouses, residential estates, commercial campuses, and solar/industrial sites) rely on docked autonomous drones for scheduled and event-driven perimeter patrols. However, raw telemetry streams and continuous video feeds overwhelm human operators and leave historical footage unsearchable.

The **Drone Security Analyst Agent** transforms raw drone patrols into actionable intelligence:
- **Automated 24/7 Perimeter Monitoring:** Continuously correlates live drone telemetry (timestamp, zone/location, altitude, battery) with visual frame analysis to detect people, vehicles, and suspicious behaviors without constant human attention.
- **Proactive Real-Time Alerting:** Immediately flags high-risk anomalies—such as midnight loitering near entry gates, unauthorized access to restricted zones, or repeat vehicle appearances—reducing response time from hours to seconds.
- **Searchable Visual Audit Trail & Conversational Q&A:** Indexes every frame with structured object metadata and timestamps, enabling property managers to query historical events in seconds (e.g., *"show all truck events"*, *"how many times did the blue Ford F150 enter today?"*) and receive instant patrol summaries.

---

## 2. Target Users
- **Property Owners / Facility Managers:** Want daily security digests, instant critical alerts, and simple Q&A access to site activity.
- **Security Operations Center (SOC) Analysts:** Need frame-accurate evidence logs, object-level filtering, and multi-frame context (dwell time, repeat visits) to verify threats.

---

## 3. Core Functional Requirements

### Requirement 1: Synchronized Telemetry & Video Frame Processing
- Ingest time-aligned drone telemetry (`timestamp`, `location`, `altitude_m`, `coordinates`, `battery_pct`, `flight_mode`) alongside video frames (from live/recorded `.mp4` feeds via OpenCV + VLM or simulated patrol streams).
- Extract structured observations per frame: caption, detected objects (category, color, make/model, activity, confidence), and patrol zone context.

### Requirement 2: Context-Aware Security Logging & Real-Time Alerting
- Maintain temporal and cross-frame patrol state (tracking repeat entity sightings within a day and consecutive-frame loitering).
- Evaluate deterministic + context-aware security rules to emit prioritized alerts (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`), such as:
  - **Night Loitering:** Person lingering near sensitive entry points during curfew hours (`22:00–05:00`).
  - **Repeat Vehicle Tracking:** Same vehicle entering the property multiple times in a single day (e.g., *"Blue Ford F150 entered twice today"*).
  - **Restricted Zone Intrusion:** Unauthorized person or vehicle detected in restricted zones.
  - **Drone Health / Telemetry Warning:** Low battery during patrol requiring return-to-dock.

### Requirement 3: Cross-Domain Frame-by-Frame Indexing & Conversational Analyst Agent
- Store every analyzed frame, telemetry snapshot, and extracted object in a persistent, queryable index (SQLite + FTS5 + semantic similarity ranking).
- Support fast queries by **time range**, **object type/attributes**, **location**, or **natural language**.
- **Bonus Capabilities:**
  - Generate a concise **1-sentence video patrol summary** (plus detailed breakdown).
  - Answer **follow-up questions** via a LangChain-powered Security Analyst Agent (e.g., *"What objects were in the video?"*, *"What happened at the main gate after midnight?"*).

---

## 4. Non-Functional Requirements
- **Modularity & Offline Resilience:** Pluggable VLM and LLM backends—supports local Hugging Face models (BLIP/CLIP), API LLMs, and a fast deterministic simulation/local mode so tests and demos run reliably without external API dependencies.
- **Low-Latency Indexing:** Sub-second query response across 1,000+ indexed frames.
- **Verifiability:** Every alert and agent answer cites exact frame IDs, timestamps, and locations.
