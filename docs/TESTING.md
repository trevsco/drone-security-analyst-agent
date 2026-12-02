# Testing & QA Documentation

## 1. Validation Strategy

The Drone Security Analyst Agent is verified using an automated `pytest` suite covering unit-level indexing, stateful context tracking, real-time rule alerting, OpenCV MP4 frame extraction, LangChain tool routing, and 1,000-frame scalability benchmarks.

---

## 2. Test Matrix

| Test File | Test Case | Scenario / Assertion |
| :--- | :--- | :--- |
| `tests/test_indexer.py` | `test_truck_logged_and_queried_by_object` | Verifies log `"Blue Ford F150 spotted at garage, 12:00."` and object query (`"truck"`, `"Ford F150"`). |
| `tests/test_indexer.py` | `test_query_by_time_window_and_semantic_search` | Verifies `00:00`–`01:00` range filtering, SQLite FTS5 match, and TF-IDF semantic ranking. |
| `tests/test_indexer.py` | `test_scalability_1000_frames_indexing_and_query` | Batch-indexes 1,000 frames in SQLite+FTS5 in `< 5s` and verifies all 250 truck events are retrieved. |
| `tests/test_alerts.py` | `test_midnight_loitering_triggers_critical_alert` | Verifies `00:01` Main Gate person triggers `CRITICAL` `NIGHT_LOITERING` alert. |
| `tests/test_alerts.py` | `test_repeat_vehicle_entry_detected_twice_today` | Verifies `Blue Ford F150` at `08:15` and `12:00` triggers `REPEAT_VEHICLE_ENTRY` (`2 times today`). |
| `tests/test_alerts.py` | `test_restricted_zone_and_low_battery_alerts` | Verifies `Restricted Storage` triggers `RESTRICTED_ZONE_INTRUSION` and `battery < 20%` triggers `LOW_BATTERY_PATROL`. |
| `tests/test_alerts.py` | `test_clear_daytime_patrol_emits_no_alerts` | Confirms zero false positives on normal daytime clear perimeter frames. |
| `tests/test_pipeline_and_agent.py` | `test_full_patrol_scenario_summary_and_qa` | Runs full 10-frame daily patrol, checks 1-sentence video summary and all 4 follow-up Q&A queries. |
| `tests/test_pipeline_and_agent.py` | `test_raw_text_parsing_without_ground_truth_annotations` | Verifies NLP regex extraction fallback when frames have only raw text captions. |
| `tests/test_pipeline_and_agent.py` | `test_opencv_mp4_generation_and_frame_extraction` | Generates synthetic MP4 with OpenCV, extracts sampled frames, and runs full pipeline ingestion. |

---

## 3. Running the Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

For live CLI demonstration and 1,000-frame latency benchmark:

```powershell
.\.venv\Scripts\python.exe -m drone_security.cli demo
.\.venv\Scripts\python.exe -m drone_security.cli benchmark --frames 1000
```
