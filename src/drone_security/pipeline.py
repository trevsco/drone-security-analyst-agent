"""End-to-end Drone Security Analyst pipeline orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drone_security.agent import DroneSecurityAgent
from drone_security.alert_engine import SecurityAlertEngine
from drone_security.context_manager import PatrolContextManager
from drone_security.indexer import FrameIndexStore
from drone_security.models import FrameAnalysis, SecurityAlert, VideoFrame
from drone_security.vlm_analyzer import FrameAnalyzer, create_analyzer


@dataclass
class PipelineRunResult:
    """Container holding all artifacts produced by processing a patrol stream."""

    analyses: list[FrameAnalysis]
    alerts: list[SecurityAlert]
    summary: dict[str, Any]


class DroneSecurityPipeline:
    """Coordinates frame analysis, context tracking, indexing, alerting, and Q&A."""

    def __init__(
        self,
        analyzer: FrameAnalyzer | None = None,
        db_path: str | Path = ":memory:",
        use_llm: bool = False,
    ) -> None:
        self.analyzer = analyzer or create_analyzer("simulated")
        self.store = FrameIndexStore(db_path=db_path)
        self.context_manager = PatrolContextManager()
        self.alert_engine = SecurityAlertEngine()
        self.agent = DroneSecurityAgent(self.store, self.context_manager, use_llm=use_llm)

    def process_frame(self, frame: VideoFrame) -> tuple[FrameAnalysis, list[SecurityAlert]]:
        """Process a single telemetry-paired video frame in real time."""
        analysis = self.analyzer.analyze(frame)
        ctx_snapshot = self.context_manager.update(analysis)
        alerts = self.alert_engine.evaluate(analysis, ctx_snapshot)
        self.store.index_frame(analysis)
        if alerts:
            self.store.save_alerts(alerts)
        return analysis, alerts

    def process_stream(self, frames: list[VideoFrame]) -> PipelineRunResult:
        """Process an ordered stream of frames and return analyses, alerts, and summary."""
        all_analyses: list[FrameAnalysis] = []
        all_alerts: list[SecurityAlert] = []
        for frame in frames:
            analysis, alerts = self.process_frame(frame)
            all_analyses.append(analysis)
            all_alerts.extend(alerts)
        summary = self.agent.summarize()
        return PipelineRunResult(analyses=all_analyses, alerts=all_alerts, summary=summary)

    def query_by_object(self, object_query: str) -> list[FrameAnalysis]:
        return self.store.query_by_object(object_query)

    def query_by_time(self, start_time: str, end_time: str) -> list[FrameAnalysis]:
        return self.store.query_by_time(start_time, end_time)

    def search_semantic(self, query: str, limit: int = 5) -> list[tuple[FrameAnalysis, float]]:
        return self.store.search_semantic(query, limit=limit)

    def ask(self, question: str) -> str:
        return self.agent.ask(question)

    def close(self) -> None:
        self.store.close()
