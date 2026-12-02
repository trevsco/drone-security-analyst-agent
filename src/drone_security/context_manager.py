"""Stateful patrol context manager tracking daily entities and loitering windows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from drone_security.models import FrameAnalysis


@dataclass
class EntityHistory:
    """Tracks sightings of a normalized entity across a patrol day."""

    entity_key: str
    display_label: str
    category: str
    sightings: list[tuple[int, str, str]] = field(default_factory=list)  # (frame_id, timestamp, location)

    @property
    def count(self) -> int:
        return len(self.sightings)


@dataclass
class FrameContextSnapshot:
    """Temporal context computed for the current frame."""

    repeat_counts: dict[str, int]
    consecutive_person_frames_in_zone: int
    entity_histories: dict[str, EntityHistory]


class PatrolContextManager:
    """Maintains cross-frame memory during continuous drone patrol processing."""

    def __init__(self) -> None:
        self._entities: dict[str, EntityHistory] = {}
        self._zone_person_streak: dict[str, int] = defaultdict(int)

    def update(self, analysis: FrameAnalysis) -> FrameContextSnapshot:
        """Update temporal patrol state with observations from `analysis`."""
        repeat_counts: dict[str, int] = {}
        has_person = False

        for obj in analysis.detected_objects:
            key = obj.entity_key()
            if key not in self._entities:
                self._entities[key] = EntityHistory(
                    entity_key=key,
                    display_label=obj.label,
                    category=obj.category,
                )
            self._entities[key].sightings.append(
                (analysis.frame_id, analysis.timestamp, analysis.location)
            )
            repeat_counts[key] = self._entities[key].count
            if obj.category.lower() == "person":
                has_person = True

        zone_key = analysis.location.strip().lower()
        if has_person:
            self._zone_person_streak[zone_key] += 1
        else:
            self._zone_person_streak[zone_key] = 0

        return FrameContextSnapshot(
            repeat_counts=repeat_counts,
            consecutive_person_frames_in_zone=self._zone_person_streak[zone_key],
            entity_histories=dict(self._entities),
        )

    def get_entity_history(self, query: str) -> list[EntityHistory]:
        """Return all tracked entities matching a substring query."""
        q = query.strip().lower()
        return [
            hist
            for hist in self._entities.values()
            if q in hist.entity_key or q in hist.display_label.lower()
        ]

    def summary_stats(self) -> dict[str, int]:
        """Return aggregate counts across all tracked entities."""
        return {hist.display_label: hist.count for hist in self._entities.values()}
