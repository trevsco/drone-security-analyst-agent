"""Domain data models for the Drone Security Analyst Agent."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AlertSeverity(str, Enum):
    """Severity levels for security and drone telemetry alerts."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TelemetryRecord(BaseModel):
    """Live telemetry snapshot emitted by the docked patrol drone."""

    timestamp: str = Field(..., description="Timestamp in HH:MM or ISO-8601 format.")
    location: str = Field(..., description="Named property zone (e.g., Main Gate, Garage).")
    altitude_m: float = Field(default=15.0, ge=0.0, description="Altitude in meters.")
    latitude: float = Field(default=37.4220, description="GPS latitude.")
    longitude: float = Field(default=-122.0841, description="GPS longitude.")
    battery_pct: float = Field(default=92.0, ge=0.0, le=100.0, description="Battery percentage.")
    flight_mode: str = Field(default="PATROL", description="Drone operational state.")


class DetectedObject(BaseModel):
    """Structured object or entity detected in a video frame."""

    category: str = Field(..., description="Normalized category (e.g., truck, person, car, van).")
    label: str = Field(..., description="Descriptive label (e.g., Blue Ford F150, Person).")
    color: str | None = Field(default=None, description="Observed primary color if applicable.")
    attributes: str | None = Field(default=None, description="Make/model or clothing details.")
    activity: str | None = Field(default=None, description="Observed action (e.g., entering, loitering).")
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)

    def entity_key(self) -> str:
        """Return a normalized key used to track repeat sightings across frames."""
        parts = [self.color or "", self.attributes or "", self.category]
        cleaned = " ".join(part.strip().lower() for part in parts if part and part.strip())
        return cleaned or self.label.strip().lower()


class VideoFrame(BaseModel):
    """Input video frame coupled with optional image path and simulated text feed."""

    frame_id: int = Field(..., ge=1)
    telemetry: TelemetryRecord
    raw_description: str = Field(
        default="",
        description="Optional text description for simulated VLM streams.",
    )
    image_path: str | None = Field(
        default=None,
        description="Optional path to an image frame on disk for OpenCV/VLM inference.",
    )
    ground_truth_objects: list[DetectedObject] = Field(
        default_factory=list,
        description="Optional annotated objects emitted by the simulator.",
    )


class FrameAnalysis(BaseModel):
    """Structured VLM + telemetry fusion output for a single analyzed frame."""

    frame_id: int
    timestamp: str
    location: str
    caption: str
    log_entry: str
    analyzer_backend: str
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    telemetry: TelemetryRecord
    image_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SecurityAlert(BaseModel):
    """Real-time security or operational alert emitted by the rule engine."""

    alert_id: str
    timestamp: str
    rule_name: str
    severity: AlertSeverity
    location: str
    message: str
    recommendation: str
    frame_ids: list[int] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
