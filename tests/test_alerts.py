"""Tests for real-time security and drone telemetry alert rules."""

from __future__ import annotations

from drone_security.models import AlertSeverity, DetectedObject, TelemetryRecord, VideoFrame
from drone_security.pipeline import DroneSecurityPipeline


def test_midnight_loitering_triggers_critical_alert() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frame = VideoFrame(
            frame_id=1,
            telemetry=TelemetryRecord(timestamp="00:01", location="Main Gate", battery_pct=90.0),
            raw_description="Person loitering near main gate",
            ground_truth_objects=[
                DetectedObject(category="person", label="Person", activity="loitering")
            ],
        )
        _, alerts = pipeline.process_frame(frame)
        assert len(alerts) == 1
        assert alerts[0].rule_name == "NIGHT_LOITERING"
        assert alerts[0].severity == AlertSeverity.CRITICAL
        assert alerts[0].message == "Person loitering at main gate, 00:01."
    finally:
        pipeline.close()


def test_repeat_vehicle_entry_detected_twice_today() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        f1 = VideoFrame(
            frame_id=1,
            telemetry=TelemetryRecord(timestamp="08:15", location="Main Gate"),
            raw_description="Blue Ford F150 entering main gate",
            ground_truth_objects=[
                DetectedObject(
                    category="truck",
                    label="Blue Ford F150",
                    color="blue",
                    attributes="Ford F150",
                    activity="entering",
                )
            ],
        )
        f2 = VideoFrame(
            frame_id=2,
            telemetry=TelemetryRecord(timestamp="12:00", location="Garage"),
            raw_description="Blue Ford F150 parked at garage",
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
        _, alerts_1 = pipeline.process_frame(f1)
        _, alerts_2 = pipeline.process_frame(f2)

        assert alerts_1 == []
        assert len(alerts_2) == 1
        assert alerts_2[0].rule_name == "REPEAT_VEHICLE_ENTRY"
        assert "2 times today" in alerts_2[0].message
        assert "08:15, 12:00" in alerts_2[0].message
    finally:
        pipeline.close()


def test_restricted_zone_and_low_battery_alerts() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frame = VideoFrame(
            frame_id=1,
            telemetry=TelemetryRecord(timestamp="14:00", location="Restricted Storage", battery_pct=15.0),
            raw_description="Unidentified person near restricted storage",
            ground_truth_objects=[
                DetectedObject(category="person", label="Unidentified Person", activity="approaching")
            ],
        )
        _, alerts = pipeline.process_frame(frame)
        rules = {a.rule_name for a in alerts}
        assert "RESTRICTED_ZONE_INTRUSION" in rules
        assert "LOW_BATTERY_PATROL" in rules
    finally:
        pipeline.close()


def test_clear_daytime_patrol_emits_no_alerts() -> None:
    pipeline = DroneSecurityPipeline(db_path=":memory:")
    try:
        frame = VideoFrame(
            frame_id=1,
            telemetry=TelemetryRecord(timestamp="11:30", location="Courtyard", battery_pct=85.0),
            raw_description="Clear courtyard with normal daylight",
            ground_truth_objects=[],
        )
        _, alerts = pipeline.process_frame(frame)
        assert alerts == []
    finally:
        pipeline.close()
