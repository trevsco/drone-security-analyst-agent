"""Real-time security and telemetry alert rule engine."""

from __future__ import annotations

from drone_security.context_manager import FrameContextSnapshot
from drone_security.models import AlertSeverity, FrameAnalysis, SecurityAlert


def _parse_hour(timestamp: str) -> int:
    """Extract hour (0-23) from HH:MM or ISO timestamp string."""
    if "T" in timestamp:
        time_part = timestamp.split("T", maxsplit=1)[1]
    else:
        time_part = timestamp
    try:
        return int(time_part.split(":", maxsplit=1)[0])
    except ValueError:
        return 12


def is_curfew_hour(timestamp: str, start_hour: int = 22, end_hour: int = 5) -> bool:
    """Return True if timestamp falls within night curfew hours [22:00..05:59]."""
    hour = _parse_hour(timestamp)
    return hour >= start_hour or hour <= end_hour


class SecurityAlertEngine:
    """Evaluates deterministic and context-aware rules on each analyzed frame."""

    SENSITIVE_ZONES = {"main gate", "perimeter fence", "restricted storage", "server annex", "warehouse"}
    RESTRICTED_ZONES = {"restricted storage", "server annex"}

    def __init__(self, low_battery_threshold: float = 20.0, loitering_streak_threshold: int = 2) -> None:
        self.low_battery_threshold = low_battery_threshold
        self.loitering_streak_threshold = loitering_streak_threshold
        self._alert_seq = 0

    def _next_id(self) -> str:
        self._alert_seq += 1
        return f"ALT-{self._alert_seq:04d}"

    def evaluate(self, analysis: FrameAnalysis, context: FrameContextSnapshot) -> list[SecurityAlert]:
        """Evaluate all security rules and return newly triggered alerts."""
        alerts: list[SecurityAlert] = []
        zone_lower = analysis.location.strip().lower()
        curfew = is_curfew_hour(analysis.timestamp)

        for obj in analysis.detected_objects:
            cat = obj.category.lower()
            activity = (obj.activity or "").lower()

            # Rule 1: Night loitering or multi-frame loitering near sensitive zones
            if cat == "person" and (
                (curfew and (activity == "loitering" or zone_lower in self.SENSITIVE_ZONES))
                or context.consecutive_person_frames_in_zone >= self.loitering_streak_threshold
            ):
                severity = AlertSeverity.CRITICAL if curfew else AlertSeverity.HIGH
                alerts.append(
                    SecurityAlert(
                        alert_id=self._next_id(),
                        timestamp=analysis.timestamp,
                        rule_name="NIGHT_LOITERING" if curfew else "DWELL_LOITERING",
                        severity=severity,
                        location=analysis.location,
                        message=f"Person loitering at {analysis.location.lower()}, {analysis.timestamp}.",
                        recommendation="Dispatch perimeter spotlight, verify identity via intercom, and notify on-call guard.",
                        frame_ids=[analysis.frame_id],
                        context={
                            "curfew_active": curfew,
                            "consecutive_frames": context.consecutive_person_frames_in_zone,
                            "activity": obj.activity,
                        },
                    )
                )

            # Rule 2: Restricted zone intrusion (at any hour)
            if zone_lower in self.RESTRICTED_ZONES:
                alerts.append(
                    SecurityAlert(
                        alert_id=self._next_id(),
                        timestamp=analysis.timestamp,
                        rule_name="RESTRICTED_ZONE_INTRUSION",
                        severity=AlertSeverity.HIGH,
                        location=analysis.location,
                        message=f"Unauthorized {obj.label.lower()} detected at {analysis.location.lower()}, {analysis.timestamp}.",
                        recommendation="Lock down access doors and review live feed immediately.",
                        frame_ids=[analysis.frame_id],
                        context={"zone": analysis.location, "entity": obj.label},
                    )
                )

            # Rule 3: Repeat vehicle entry tracking across the day
            if cat in {"truck", "van", "car", "vehicle"}:
                key = obj.entity_key()
                count = context.repeat_counts.get(key, 1)
                if count >= 2:
                    hist = context.entity_histories[key]
                    prior_times = [ts for _, ts, _ in hist.sightings]
                    alerts.append(
                        SecurityAlert(
                            alert_id=self._next_id(),
                            timestamp=analysis.timestamp,
                            rule_name="REPEAT_VEHICLE_ENTRY",
                            severity=AlertSeverity.MEDIUM,
                            location=analysis.location,
                            message=(
                                f"{obj.label} spotted {count} times today "
                                f"(times: {', '.join(prior_times)}) — latest at {analysis.location.lower()}."
                            ),
                            recommendation="Verify whether vehicle is on today's authorized visitor or contractor log.",
                            frame_ids=[fid for fid, _, _ in hist.sightings],
                            context={"entity": obj.label, "count": count, "timestamps": prior_times},
                        )
                    )

        # Rule 4: Drone telemetry battery safety check
        if analysis.telemetry.battery_pct < self.low_battery_threshold:
            alerts.append(
                SecurityAlert(
                    alert_id=self._next_id(),
                    timestamp=analysis.timestamp,
                    rule_name="LOW_BATTERY_PATROL",
                    severity=AlertSeverity.MEDIUM,
                    location=analysis.location,
                    message=(
                        f"Drone battery critically low ({analysis.telemetry.battery_pct:.0f}%) "
                        f"at {analysis.location.lower()}, {analysis.timestamp}."
                    ),
                    recommendation="Initiate Return-to-Dock (RTD) charging sequence immediately.",
                    frame_ids=[analysis.frame_id],
                    context={"battery_pct": analysis.telemetry.battery_pct},
                )
            )

        return alerts
