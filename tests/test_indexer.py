"""Unit and scalability tests for the cross-domain FrameIndexStore."""

from __future__ import annotations

import time

from drone_security.models import DetectedObject, TelemetryRecord, VideoFrame
from drone_security.pipeline import DroneSecurityPipeline
from drone_security.simulator import generate_scalability_frames
from drone_security.vlm_analyzer import SimulatedVLMAnalyzer


def test_truck_logged_and_queried_by_object() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frame = VideoFrame(
            frame_id=1,
            telemetry=TelemetryRecord(timestamp="12:00", location="Garage", altitude_m=11.0, battery_pct=82.0),
            raw_description="Blue Ford F150 spotted parked at garage",
            ground_truth_objects=[
                DetectedObject(
                    category="truck",
                    label="Blue Ford F150",
                    color="blue",
                    attributes="Ford F150",
                    activity="parked",
                )
            ],
        )
        analysis, _ = pipeline.process_frame(frame)

        assert analysis.log_entry == "Blue Ford F150 spotted at garage, 12:00."
        truck_hits = pipeline.query_by_object("truck")
        f150_hits = pipeline.query_by_object("Ford F150")
        assert len(truck_hits) == 1
        assert len(f150_hits) == 1
        assert truck_hits[0].frame_id == 1
    finally:
        pipeline.close()


def test_query_by_time_window_and_semantic_search() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frames = [
            VideoFrame(
                frame_id=1,
                telemetry=TelemetryRecord(timestamp="00:01", location="Main Gate"),
                raw_description="Person loitering near main gate at midnight",
            ),
            VideoFrame(
                frame_id=2,
                telemetry=TelemetryRecord(timestamp="12:00", location="Garage"),
                raw_description="Blue Ford F150 parked at garage",
            ),
        ]
        pipeline.process_stream(frames)

        midnight_hits = pipeline.query_by_time("00:00", "01:00")
        assert [f.frame_id for f in midnight_hits] == [1]

        fts_hits = pipeline.store.search_fts("Ford F150")
        assert [f.frame_id for f in fts_hits] == [2]

        sem_hits = pipeline.search_semantic("loitering main gate")
        assert len(sem_hits) >= 1
        assert sem_hits[0][0].frame_id == 1
    finally:
        pipeline.close()


def test_scalability_1000_frames_indexing_and_query() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frames = generate_scalability_frames(1000)
        analyzer = SimulatedVLMAnalyzer()
        t0 = time.perf_counter()
        analyses = [analyzer.analyze(f) for f in frames]
        pipeline.store.index_frames(analyses)
        elapsed = time.perf_counter() - t0

        assert pipeline.store.count_frames() == 1000
        assert elapsed < 5.0  # Batch indexing 1000 frames should stay well under 5 seconds

        truck_hits = pipeline.query_by_object("truck")
        assert len(truck_hits) == 250  # Every 4th frame in generator is Blue Ford F150
    finally:
        pipeline.close()
