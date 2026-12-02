"""LangChain-powered Drone Security Analyst Agent with summarization and follow-up Q&A."""

from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.tools import tool

from drone_security.context_manager import PatrolContextManager
from drone_security.indexer import FrameIndexStore
from drone_security.models import FrameAnalysis, SecurityAlert


def build_langchain_tools(store: FrameIndexStore, context_manager: PatrolContextManager) -> list[Any]:
    """Build LangChain @tool functions bound to the FrameIndexStore and PatrolContextManager."""

    @tool
    def query_frames_by_object(object_name: str) -> str:
        """Find all indexed video frames containing a specific object (e.g., 'truck', 'Ford F150', 'person', 'van')."""
        matches = store.query_by_object(object_name)
        if not matches:
            return f"No frames found matching object '{object_name}'."
        lines = [f"[Frame {f.frame_id} | {f.timestamp} | {f.location}] {f.log_entry}" for f in matches]
        return "\n".join(lines)

    @tool
    def query_frames_by_time(start_time: str, end_time: str) -> str:
        """Find all indexed frames captured between start_time and end_time (inclusive, HH:MM format)."""
        matches = store.query_by_time(start_time, end_time)
        if not matches:
            return f"No frames recorded between {start_time} and {end_time}."
        lines = [f"[Frame {f.frame_id} | {f.timestamp} | {f.location}] {f.caption}" for f in matches]
        return "\n".join(lines)

    @tool
    def search_frames_semantic(query: str) -> str:
        """Search indexed frames using semantic TF-IDF similarity for natural language security queries."""
        ranked = store.search_semantic(query, limit=5)
        if not ranked:
            return f"No relevant frames found for '{query}'."
        lines = [
            f"[Frame {f.frame_id} | {f.timestamp} | {f.location} | score={score:.3f}] {f.caption}"
            for f, score in ranked
        ]
        return "\n".join(lines)

    @tool
    def get_security_alerts(severity: str = "") -> str:
        """Retrieve security alerts triggered during patrol, optionally filtered by severity (CRITICAL, HIGH, MEDIUM, LOW)."""
        alerts = store.get_alerts(severity=severity or None)
        if not alerts:
            return "No security alerts were triggered."
        lines = [
            f"[{a.alert_id} | {a.severity.value} | {a.rule_name} | {a.timestamp} | {a.location}] {a.message} -> Action: {a.recommendation}"
            for a in alerts
        ]
        return "\n".join(lines)

    @tool
    def get_entity_history(entity_query: str) -> str:
        """Look up how many times a specific entity (e.g., 'Blue Ford F150') appeared today with timestamps."""
        histories = context_manager.get_entity_history(entity_query)
        if not histories:
            return f"No entity history recorded for '{entity_query}'."
        lines = []
        for hist in histories:
            sightings_str = ", ".join(f"{ts} at {loc} (Frame {fid})" for fid, ts, loc in hist.sightings)
            lines.append(f"{hist.display_label}: {hist.count} sighting(s) -> {sightings_str}")
        return "\n".join(lines)

    @tool
    def summarize_patrol_video() -> str:
        """Return a 1-sentence executive summary of the entire patrol feed plus object breakdown."""
        return generate_patrol_summary(store, context_manager)["one_sentence_summary"]

    return [
        query_frames_by_object,
        query_frames_by_time,
        search_frames_semantic,
        get_security_alerts,
        get_entity_history,
        summarize_patrol_video,
    ]


def generate_patrol_summary(
    store: FrameIndexStore,
    context_manager: PatrolContextManager,
) -> dict[str, Any]:
    """Generate a 1-sentence executive summary and structured patrol digest."""
    frames: list[FrameAnalysis] = store.get_all_frames()
    alerts: list[SecurityAlert] = store.get_alerts()
    obj_summary = store.get_object_summary()

    if not frames:
        return {
            "one_sentence_summary": "No video frames have been processed yet.",
            "detailed_summary": "No frames available.",
            "total_frames": 0,
            "total_alerts": 0,
            "objects_detected": {},
        }

    start_ts, end_ts = frames[0].timestamp, frames[-1].timestamp
    total_sightings = sum(obj_summary.values())
    top_objects = ", ".join(f"{label} ({cnt}x)" for label, cnt in list(obj_summary.items())[:4]) or "no objects"

    critical_or_high = [a for a in alerts if a.severity.value in {"CRITICAL", "HIGH"}]
    if critical_or_high:
        lead_alert = critical_or_high[0]
        alert_clause = (
            f"triggering {len(alerts)} alert(s), led by a {lead_alert.severity.value} alert: "
            f"{lead_alert.message.rstrip('.')}"
        )
    elif alerts:
        alert_clause = f"triggering {len(alerts)} advisory alert(s)"
    else:
        alert_clause = "with zero security anomalies"

    one_sentence = (
        f"Across {len(frames)} patrol frames ({start_ts}–{end_ts}), the drone logged {total_sightings} "
        f"object sighting(s) ({top_objects}), {alert_clause}."
    )

    repeat_notes = [
        f"- {hist.display_label} appeared {hist.count} times ({', '.join(ts for _, ts, _ in hist.sightings)})"
        for hist in context_manager._entities.values()
        if hist.count >= 2
    ]
    detailed_lines = [
        f"Patrol Window: {start_ts} to {end_ts} ({len(frames)} frames)",
        f"Objects Logged: {top_objects}",
        f"Alerts Triggered: {len(alerts)}",
    ]
    if repeat_notes:
        detailed_lines.append("Repeat Activity:")
        detailed_lines.extend(repeat_notes)

    return {
        "one_sentence_summary": one_sentence,
        "detailed_summary": "\n".join(detailed_lines),
        "total_frames": len(frames),
        "total_alerts": len(alerts),
        "objects_detected": obj_summary,
    }


class DroneSecurityAgent:
    """Conversational Security Analyst Agent powered by LangChain tools."""

    def __init__(
        self,
        store: FrameIndexStore,
        context_manager: PatrolContextManager,
        use_llm: bool = False,
    ) -> None:
        self.store = store
        self.context_manager = context_manager
        self.tools = build_langchain_tools(store, context_manager)
        self._tool_map = {t.name: t for t in self.tools}
        self._llm = self._try_init_llm() if use_llm else None

    def _try_init_llm(self) -> Any | None:
        """Optionally initialize a LangChain chat model if an API key is configured."""
        if os.getenv("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI

                return ChatOpenAI(model="gpt-4o-mini", temperature=0)
            except ImportError:
                return None
        if os.getenv("GOOGLE_API_KEY"):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
            except ImportError:
                return None
        return None

    def summarize(self) -> dict[str, Any]:
        """Return 1-sentence and detailed summaries of the indexed patrol video."""
        return generate_patrol_summary(self.store, self.context_manager)

    def ask(self, question: str) -> str:
        """Answer a follow-up security question using LangChain tools and optional LLM synthesis."""
        q = question.strip()
        q_lower = q.lower()

        if self._llm is not None:
            try:
                bound = self._llm.bind_tools(self.tools)
                ai_msg = bound.invoke(
                    f"You are a Drone Security Analyst. Answer concisely using tool results for: {q}"
                )
                if getattr(ai_msg, "tool_calls", None):
                    tool_outputs = []
                    for call in ai_msg.tool_calls:
                        fn = self._tool_map.get(call["name"])
                        if fn:
                            tool_outputs.append(fn.invoke(call["args"]))
                    if tool_outputs:
                        return "\n".join(str(out) for out in tool_outputs)
                if getattr(ai_msg, "content", None):
                    return str(ai_msg.content)
            except Exception:
                # Fall back cleanly to deterministic tool routing
                pass

        return self._route_locally(q, q_lower)

    def _route_locally(self, question: str, q_lower: str) -> str:
        """Deterministic LangChain-tool orchestrator for reliable offline Q&A."""
        if any(kw in q_lower for kw in ("summary", "summarize", "overview", "recap")):
            digest = self.summarize()
            return f"{digest['one_sentence_summary']}\n\n{digest['detailed_summary']}"

        if "what objects" in q_lower or "list objects" in q_lower or "all objects" in q_lower:
            counts = self.store.get_object_summary()
            if not counts:
                return "No objects were detected in the analyzed video."
            items = ", ".join(f"{label} ({cnt}x)" for label, cnt in counts.items())
            return f"Objects detected across the patrol video: {items}."

        # Explicit time range e.g. "between 00:00 and 01:00"
        time_matches = re.findall(r"\b(\d{2}:\d{2})\b", q_lower)
        if len(time_matches) >= 2:
            return str(
                self._tool_map["query_frames_by_time"].invoke(
                    {"start_time": time_matches[0], "end_time": time_matches[1]}
                )
            )

        if "midnight" in q_lower:
            frames = self._tool_map["query_frames_by_time"].invoke({"start_time": "00:00", "end_time": "00:59"})
            alerts = self._tool_map["get_security_alerts"].invoke({"severity": "CRITICAL"})
            return f"Midnight activity (00:00–00:59):\n{frames}\n\nRelated Alerts:\n{alerts}"

        if any(kw in q_lower for kw in ("alert", "threat", "suspicious", "warning", "recommend")):
            return str(self._tool_map["get_security_alerts"].invoke({"severity": ""}))

        if any(kw in q_lower for kw in ("how many times", "repeat", "entered twice", "f150", "ford")):
            entity_term = "ford f150" if ("f150" in q_lower or "ford" in q_lower) else "truck"
            history = self._tool_map["get_entity_history"].invoke({"entity_query": entity_term})
            if "No entity history" not in history:
                return str(history)

        # Direct object keywords
        for obj_kw in ("truck", "van", "car", "sedan", "person", "worker"):
            if obj_kw in q_lower:
                return str(self._tool_map["query_frames_by_object"].invoke({"object_name": obj_kw}))

        # Fallback: FTS5 then semantic search
        fts_hits = self.store.search_fts(question, limit=5)
        if fts_hits:
            return "\n".join(f"[Frame {f.frame_id} | {f.timestamp} | {f.location}] {f.log_entry}" for f in fts_hits)

        return str(self._tool_map["search_frames_semantic"].invoke({"query": question}))
