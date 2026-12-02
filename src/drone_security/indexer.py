"""Cross-domain frame-by-frame indexing store using SQLite, FTS5, and TF-IDF semantic ranking."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import sqlite3

from drone_security.models import DetectedObject, FrameAnalysis, SecurityAlert, TelemetryRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class FrameIndexStore:
    """Persistent frame-by-frame index supporting structured, FTS5, and semantic search."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS frames (
                frame_id INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                location TEXT NOT NULL,
                caption TEXT NOT NULL,
                log_entry TEXT NOT NULL,
                analyzer_backend TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                image_path TEXT
            );

            CREATE TABLE IF NOT EXISTS frame_objects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                label TEXT NOT NULL,
                color TEXT,
                attributes TEXT,
                activity TEXT,
                confidence REAL NOT NULL,
                FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(timestamp);
            CREATE INDEX IF NOT EXISTS idx_frames_loc ON frames(location);
            CREATE INDEX IF NOT EXISTS idx_objects_cat ON frame_objects(category);
            CREATE INDEX IF NOT EXISTS idx_objects_label ON frame_objects(label);

            CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                frame_id UNINDEXED,
                timestamp,
                location,
                caption,
                object_text
            );

            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                severity TEXT NOT NULL,
                location TEXT NOT NULL,
                message TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                frame_ids_json TEXT NOT NULL,
                context_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def clear(self) -> None:
        """Reset all indexed frames, objects, FTS entries, and alerts."""
        cur = self._conn.cursor()
        cur.executescript(
            """
            DELETE FROM frame_objects;
            DELETE FROM frames_fts;
            DELETE FROM frames;
            DELETE FROM alerts;
            """
        )
        self._conn.commit()

    def index_frame(self, analysis: FrameAnalysis) -> None:
        """Index a single analyzed frame and its detected objects."""
        self.index_frames([analysis])

    def index_frames(self, analyses: list[FrameAnalysis]) -> None:
        """Batch-index multiple analyzed frames in a single transaction."""
        if not analyses:
            return
        cur = self._conn.cursor()
        for analysis in analyses:
            cur.execute("DELETE FROM frame_objects WHERE frame_id = ?", (analysis.frame_id,))
            cur.execute("DELETE FROM frames_fts WHERE frame_id = ?", (analysis.frame_id,))
            cur.execute(
                """
                INSERT OR REPLACE INTO frames
                (frame_id, timestamp, location, caption, log_entry, analyzer_backend, telemetry_json, image_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis.frame_id,
                    analysis.timestamp,
                    analysis.location,
                    analysis.caption,
                    analysis.log_entry,
                    analysis.analyzer_backend,
                    analysis.telemetry.model_dump_json(),
                    analysis.image_path,
                ),
            )
            obj_terms: list[str] = []
            for obj in analysis.detected_objects:
                cur.execute(
                    """
                    INSERT INTO frame_objects
                    (frame_id, category, label, color, attributes, activity, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        analysis.frame_id,
                        obj.category,
                        obj.label,
                        obj.color,
                        obj.attributes,
                        obj.activity,
                        obj.confidence,
                    ),
                )
                obj_terms.extend(
                    part for part in (obj.category, obj.label, obj.color, obj.attributes, obj.activity) if part
                )
            cur.execute(
                """
                INSERT INTO frames_fts (frame_id, timestamp, location, caption, object_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    analysis.frame_id,
                    analysis.timestamp,
                    analysis.location,
                    analysis.caption,
                    " ".join(obj_terms),
                ),
            )
        self._conn.commit()

    def save_alerts(self, alerts: list[SecurityAlert]) -> None:
        """Persist generated security alerts."""
        if not alerts:
            return
        cur = self._conn.cursor()
        for alert in alerts:
            cur.execute(
                """
                INSERT OR REPLACE INTO alerts
                (alert_id, timestamp, rule_name, severity, location, message, recommendation, frame_ids_json, context_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.timestamp,
                    alert.rule_name,
                    alert.severity.value,
                    alert.location,
                    alert.message,
                    alert.recommendation,
                    json.dumps(alert.frame_ids),
                    json.dumps(alert.context),
                ),
            )
        self._conn.commit()

    def _hydrate_frames(self, frame_rows: list[sqlite3.Row]) -> list[FrameAnalysis]:
        if not frame_rows:
            return []
        frame_ids = [row["frame_id"] for row in frame_rows]
        placeholders = ",".join("?" for _ in frame_ids)
        obj_rows = self._conn.execute(
            f"SELECT * FROM frame_objects WHERE frame_id IN ({placeholders}) ORDER BY id ASC",
            frame_ids,
        ).fetchall()

        objs_by_frame: dict[int, list[DetectedObject]] = {fid: [] for fid in frame_ids}
        for orow in obj_rows:
            objs_by_frame[orow["frame_id"]].append(
                DetectedObject(
                    category=orow["category"],
                    label=orow["label"],
                    color=orow["color"],
                    attributes=orow["attributes"],
                    activity=orow["activity"],
                    confidence=orow["confidence"],
                )
            )

        results: list[FrameAnalysis] = []
        for row in frame_rows:
            tel = TelemetryRecord.model_validate_json(row["telemetry_json"])
            results.append(
                FrameAnalysis(
                    frame_id=row["frame_id"],
                    timestamp=row["timestamp"],
                    location=row["location"],
                    caption=row["caption"],
                    log_entry=row["log_entry"],
                    analyzer_backend=row["analyzer_backend"],
                    detected_objects=objs_by_frame.get(row["frame_id"], []),
                    telemetry=tel,
                    image_path=row["image_path"],
                )
            )
        return results

    def count_frames(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM frames").fetchone()
        return int(row["cnt"])

    def get_all_frames(self) -> list[FrameAnalysis]:
        rows = self._conn.execute("SELECT * FROM frames ORDER BY timestamp ASC, frame_id ASC").fetchall()
        return self._hydrate_frames(rows)

    def query_by_object(self, object_query: str) -> list[FrameAnalysis]:
        """Query frames containing objects matching `object_query` (e.g., 'truck', 'Ford F150')."""
        pattern = f"%{object_query.strip().lower()}%"
        rows = self._conn.execute(
            """
            SELECT DISTINCT f.*
            FROM frames f
            LEFT JOIN frame_objects o ON f.frame_id = o.frame_id
            WHERE lower(COALESCE(o.category, '')) LIKE ?
               OR lower(COALESCE(o.label, '')) LIKE ?
               OR lower(COALESCE(o.attributes, '')) LIKE ?
               OR lower(COALESCE(o.color, '')) LIKE ?
               OR lower(f.caption) LIKE ?
            ORDER BY f.timestamp ASC, f.frame_id ASC
            """,
            (pattern, pattern, pattern, pattern, pattern),
        ).fetchall()
        return self._hydrate_frames(rows)

    def query_by_time(self, start_time: str, end_time: str) -> list[FrameAnalysis]:
        """Query frames within inclusive [start_time, end_time] (HH:MM)."""
        rows = self._conn.execute(
            """
            SELECT * FROM frames
            WHERE timestamp >= ? AND timestamp <= ?
            ORDER BY timestamp ASC, frame_id ASC
            """,
            (start_time, end_time),
        ).fetchall()
        return self._hydrate_frames(rows)

    def query_by_location(self, location: str) -> list[FrameAnalysis]:
        """Query frames captured at a given zone or location substring."""
        pattern = f"%{location.strip().lower()}%"
        rows = self._conn.execute(
            "SELECT * FROM frames WHERE lower(location) LIKE ? ORDER BY timestamp ASC, frame_id ASC",
            (pattern,),
        ).fetchall()
        return self._hydrate_frames(rows)

    def search_fts(self, query: str, limit: int = 10) -> list[FrameAnalysis]:
        """Full-text search using SQLite FTS5 across captions, locations, and objects."""
        tokens = _tokenize(query)
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{tok}"*' for tok in tokens)
        rows = self._conn.execute(
            """
            SELECT f.*
            FROM frames_fts fts
            JOIN frames f ON f.frame_id = fts.frame_id
            WHERE frames_fts MATCH ?
            ORDER BY bm25(frames_fts), f.frame_id ASC
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()
        return self._hydrate_frames(rows)

    def search_semantic(self, query: str, limit: int = 5) -> list[tuple[FrameAnalysis, float]]:
        """Rank frames using TF-IDF cosine similarity over captions, locations, and objects."""
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        frames = self.get_all_frames()
        if not frames:
            return []

        docs: list[list[str]] = []
        df: Counter[str] = Counter()
        for frame in frames:
            obj_text = " ".join(
                f"{o.category} {o.label} {o.color or ''} {o.attributes or ''} {o.activity or ''}"
                for o in frame.detected_objects
            )
            tokens = _tokenize(f"{frame.timestamp} {frame.location} {frame.caption} {obj_text}")
            docs.append(tokens)
            for uniq in set(tokens):
                df[uniq] += 1

        n_docs = len(frames)
        q_tf = Counter(q_tokens)
        q_vec = {
            tok: (cnt / len(q_tokens)) * (math.log((1 + n_docs) / (1 + df.get(tok, 0))) + 1.0)
            for tok, cnt in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[tuple[FrameAnalysis, float]] = []
        for frame, doc_tokens in zip(frames, docs):
            if not doc_tokens:
                continue
            d_tf = Counter(doc_tokens)
            d_vec = {
                tok: (cnt / len(doc_tokens)) * (math.log((1 + n_docs) / (1 + df[tok])) + 1.0)
                for tok, cnt in d_tf.items()
            }
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            score = dot / (q_norm * d_norm)
            if score > 0.0:
                scored.append((frame, round(score, 4)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    def get_alerts(self, severity: str | None = None) -> list[SecurityAlert]:
        """Return persisted alerts, optionally filtered by severity."""
        if severity:
            rows = self._conn.execute(
                "SELECT * FROM alerts WHERE upper(severity) = upper(?) ORDER BY alert_id ASC",
                (severity,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM alerts ORDER BY alert_id ASC").fetchall()

        return [
            SecurityAlert(
                alert_id=row["alert_id"],
                timestamp=row["timestamp"],
                rule_name=row["rule_name"],
                severity=row["severity"],
                location=row["location"],
                message=row["message"],
                recommendation=row["recommendation"],
                frame_ids=json.loads(row["frame_ids_json"]),
                context=json.loads(row["context_json"]),
            )
            for row in rows
        ]

    def get_object_summary(self) -> dict[str, int]:
        """Return sighting counts grouped by object label."""
        rows = self._conn.execute(
            "SELECT label, COUNT(*) AS cnt FROM frame_objects GROUP BY label ORDER BY cnt DESC, label ASC"
        ).fetchall()
        return {row["label"]: int(row["cnt"]) for row in rows}

    def close(self) -> None:
        self._conn.close()
