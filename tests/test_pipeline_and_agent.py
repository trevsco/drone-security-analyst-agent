"""End-to-end tests for the DroneSecurityPipeline, OpenCV video roundtrip, and LangChain Q&A agent."""

from __future__ import annotations

from pathlib import Path

from drone_security.models import TelemetryRecord, VideoFrame
from drone_security.pipeline import DroneSecurityPipeline
from drone_security.simulator import build_sample_mp4, generate_daily_patrol_scenario
from drone_security.vlm_analyzer import extract_video_frames_opencv


def test_full_patrol_scenario_summary_and_qa() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frames = generate_daily_patrol_scenario(render_images=False)
        result = pipeline.process_stream(frames)

        assert len(result.analyses) == 10
        assert any(a.log_entry == "Blue Ford F150 spotted at garage, 12:00." for a in result.analyses)
        assert any(al.rule_name == "NIGHT_LOITERING" for al in result.alerts)
        assert any(al.rule_name == "REPEAT_VEHICLE_ENTRY" for al in result.alerts)

        # Bonus 1: 1-sentence video summary
        summary_sentence = result.summary["one_sentence_summary"]
        assert "10 patrol frames" in summary_sentence
        assert "Blue Ford F150" in summary_sentence

        # Bonus 2: Follow-up Q&A
        objects_answer = pipeline.ask("What objects were in the video?")
        assert "Blue Ford F150" in objects_answer
        assert "White Delivery Van" in objects_answer

        f150_answer = pipeline.ask("How many times did the blue Ford F150 enter today?")
        assert "2 sighting(s)" in f150_answer

        midnight_answer = pipeline.ask("What happened at midnight?")
        assert "00:01" in midnight_answer
        assert "NIGHT_LOITERING" in midnight_answer

        truck_answer = pipeline.ask("Show all truck events")
        assert "08:15" in truck_answer and "12:00" in truck_answer
    finally:
        pipeline.close()


def test_raw_text_parsing_without_ground_truth_annotations() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frames = [
            VideoFrame(
                frame_id=1,
                telemetry=TelemetryRecord(timestamp="01:10", location="Main Gate"),
                raw_description="Person loitering near main gate entrance",
            ),
            VideoFrame(
                frame_id=2,
                telemetry=TelemetryRecord(timestamp="10:00", location="Loading Dock"),
                raw_description="White delivery van unloading cargo",
            ),
        ]
        result = pipeline.process_stream(frames)
        assert len(result.analyses[0].detected_objects) == 1
        assert result.analyses[0].detected_objects[0].category == "person"
        assert result.analyses[1].detected_objects[0].category == "van"
        assert any(a.rule_name == "NIGHT_LOITERING" for a in result.alerts)
    finally:
        pipeline.close()


def test_opencv_mp4_generation_and_frame_extraction(tmp_path: Path) -> None:
    frames = generate_daily_patrol_scenario(render_images=True, output_dir=tmp_path / "rendered")[:3]
    mp4_path = build_sample_mp4(frames, tmp_path / "patrol.mp4", fps=2)
    assert mp4_path.exists()

    extracted = extract_video_frames_opencv(mp4_path, tmp_path / "extracted", sample_every_n_frames=2)
    assert len(extracted) >= 3
    assert all(f.image_path and Path(f.image_path).exists() for f in extracted)

    pipeline = DroneSecurityPipeline(db_path=tmp_path / "video.db")
    try:
        res = pipeline.process_stream(extracted)
        assert len(res.analyses) == len(extracted)
    finally:
        pipeline.close()
