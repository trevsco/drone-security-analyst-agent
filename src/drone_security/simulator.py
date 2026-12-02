"""Simulated drone telemetry, text-described frames, and synthetic OpenCV video feeds."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from drone_security.models import DetectedObject, TelemetryRecord, VideoFrame


def _render_synthetic_frame_image(frame: VideoFrame, output_path: Path) -> str:
    """Render a synthetic aerial surveillance frame with telemetry HUD overlay."""
    width, height = 640, 360
    img = Image.new("RGB", (width, height), color=(24, 30, 38))
    draw = ImageDraw.Draw(img)

    # Ground grid / road layout
    draw.rectangle([(0, 210), (width, height)], fill=(42, 48, 56))
    draw.line([(0, 250), (width, 250)], fill=(180, 170, 90), width=2)

    # Draw simple silhouettes based on detected object categories
    x_cursor = 140
    for obj in frame.ground_truth_objects:
        cat = obj.category.lower()
        color_map = {
            "blue": (55, 125, 220),
            "white": (235, 238, 242),
            "silver": (175, 182, 190),
            "dark": (70, 75, 85),
        }
        fill_color = color_map.get((obj.color or "").lower(), (210, 140, 60))
        if cat in {"truck", "van", "car", "vehicle"}:
            draw.rectangle([(x_cursor, 215), (x_cursor + 115, 265)], fill=fill_color, outline=(255, 255, 255))
            draw.ellipse([(x_cursor + 12, 257), (x_cursor + 34, 279)], fill=(20, 20, 20))
            draw.ellipse([(x_cursor + 80, 257), (x_cursor + 102, 279)], fill=(20, 20, 20))
            draw.text((x_cursor, 198), obj.label, fill=(140, 230, 170))
            x_cursor += 150
        elif cat == "person":
            draw.ellipse([(x_cursor + 12, 195), (x_cursor + 28, 211)], fill=(230, 195, 165))
            draw.rectangle([(x_cursor + 10, 213), (x_cursor + 30, 252)], fill=fill_color, outline=(255, 120, 120))
            draw.text((x_cursor - 10, 178), obj.label, fill=(255, 160, 140))
            x_cursor += 90

    # Telemetry HUD header bar
    draw.rectangle([(0, 0), (width, 54)], fill=(12, 16, 22))
    tel = frame.telemetry
    hud_top = (
        f"DRONE-01 | TIME: {tel.timestamp} | ZONE: {tel.location.upper()} | "
        f"ALT: {tel.altitude_m:.1f}m | BAT: {tel.battery_pct:.0f}%"
    )
    draw.text((12, 10), hud_top, fill=(110, 240, 190))
    draw.text((12, 30), f"FRAME #{frame.frame_id:03d}: {frame.raw_description[:72]}", fill=(225, 230, 235))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)
    return str(output_path)


def build_sample_mp4(frames: list[VideoFrame], video_path: Path, fps: int = 2) -> Path:
    """Compile rendered synthetic frames into an MP4 patrol video for OpenCV demos."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = video_path.parent / "_tmp_frames"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (640, 360))
    try:
        for frame in frames:
            img_path = Path(frame.image_path) if frame.image_path else temp_dir / f"frame_{frame.frame_id:04d}.png"
            if not img_path.exists():
                _render_synthetic_frame_image(frame, img_path)
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                for _ in range(fps):
                    writer.write(bgr)
    finally:
        writer.release()
    return video_path


def generate_daily_patrol_scenario(
    render_images: bool = False,
    output_dir: Path | None = None,
) -> list[VideoFrame]:
    """Generate a realistic 24-hour fixed-property drone patrol scenario.

    Includes midnight loitering, repeat vehicle entries (blue Ford F150 twice),
    scheduled deliveries, maintenance, restricted zone approach, and low battery.
    """
    raw_events: list[tuple[str, str, float, float, str, list[DetectedObject]]] = [
        (
            "00:01",
            "Main Gate",
            12.0,
            96.0,
            "Person in dark hoodie loitering near main gate keypad",
            [
                DetectedObject(
                    category="person",
                    label="Person",
                    color="dark",
                    attributes="dark hoodie",
                    activity="loitering",
                    confidence=0.94,
                )
            ],
        ),
        (
            "00:03",
            "Main Gate",
            12.0,
            95.0,
            "Same person in dark hoodie still loitering at main gate",
            [
                DetectedObject(
                    category="person",
                    label="Person",
                    color="dark",
                    attributes="dark hoodie",
                    activity="loitering",
                    confidence=0.96,
                )
            ],
        ),
        (
            "03:15",
            "Perimeter Fence",
            18.0,
            91.0,
            "Clear perimeter fence under floodlights with no activity",
            [],
        ),
        (
            "08:15",
            "Main Gate",
            14.0,
            88.0,
            "Blue Ford F150 pickup truck entering main gate",
            [
                DetectedObject(
                    category="truck",
                    label="Blue Ford F150",
                    color="blue",
                    attributes="Ford F150",
                    activity="entering",
                    confidence=0.97,
                )
            ],
        ),
        (
            "09:30",
            "Loading Dock",
            16.0,
            84.0,
            "White delivery van parked at loading dock unloading packages",
            [
                DetectedObject(
                    category="van",
                    label="White Delivery Van",
                    color="white",
                    attributes="Delivery Van",
                    activity="parked",
                    confidence=0.93,
                )
            ],
        ),
        (
            "12:00",
            "Garage",
            11.0,
            78.0,
            "Blue Ford F150 spotted parked at garage",
            [
                DetectedObject(
                    category="truck",
                    label="Blue Ford F150",
                    color="blue",
                    attributes="Ford F150",
                    activity="parked",
                    confidence=0.98,
                )
            ],
        ),
        (
            "14:20",
            "Courtyard",
            15.0,
            72.0,
            "Maintenance worker in high-vis vest inspecting courtyard",
            [
                DetectedObject(
                    category="person",
                    label="Maintenance Worker",
                    color="yellow",
                    attributes="high-vis vest",
                    activity="inspecting",
                    confidence=0.91,
                )
            ],
        ),
        (
            "17:45",
            "Garage",
            13.0,
            65.0,
            "Silver sedan car exiting garage driveway",
            [
                DetectedObject(
                    category="car",
                    label="Silver Sedan",
                    color="silver",
                    attributes="Sedan",
                    activity="exiting",
                    confidence=0.92,
                )
            ],
        ),
        (
            "21:10",
            "Restricted Storage",
            10.0,
            58.0,
            "Unidentified person approaching restricted storage door",
            [
                DetectedObject(
                    category="person",
                    label="Unidentified Person",
                    color="dark",
                    attributes="unbadged visitor",
                    activity="approaching",
                    confidence=0.90,
                )
            ],
        ),
        (
            "23:50",
            "Perimeter Fence",
            17.0,
            16.0,
            "Empty south perimeter fence at night; drone battery low",
            [],
        ),
    ]

    frames: list[VideoFrame] = []
    for idx, (ts, loc, alt, bat, desc, objs) in enumerate(raw_events, start=1):
        tel = TelemetryRecord(
            timestamp=ts,
            location=loc,
            altitude_m=alt,
            battery_pct=bat,
            flight_mode="PATROL" if bat >= 20.0 else "RTL_WARNING",
        )
        frame = VideoFrame(
            frame_id=idx,
            telemetry=tel,
            raw_description=desc,
            ground_truth_objects=objs,
        )
        if render_images:
            target_dir = output_dir or Path("artifacts/frames")
            frame.image_path = _render_synthetic_frame_image(frame, target_dir / f"frame_{idx:03d}.png")
        frames.append(frame)

    return frames


def generate_scalability_frames(count: int = 1000) -> list[VideoFrame]:
    """Generate `count` synthetic frames for indexing and query scalability tests."""
    zones = ["Main Gate", "Garage", "Perimeter Fence", "Loading Dock", "Courtyard"]
    templates = [
        (
            "Blue Ford F150 driving near {zone}",
            [DetectedObject(category="truck", label="Blue Ford F150", color="blue", attributes="Ford F150", activity="moving")],
        ),
        (
            "White delivery van passing {zone}",
            [DetectedObject(category="van", label="White Delivery Van", color="white", attributes="Delivery Van", activity="moving")],
        ),
        (
            "Security guard patrolling {zone}",
            [DetectedObject(category="person", label="Security Guard", color="blue", attributes="uniform", activity="walking")],
        ),
        ("Clear {zone} with normal perimeter lighting", []),
    ]

    frames: list[VideoFrame] = []
    for idx in range(1, count + 1):
        total_minutes = (idx * 7) % (24 * 60)
        ts = f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"
        zone = zones[idx % len(zones)]
        tmpl_text, tmpl_objs = templates[idx % len(templates)]
        tel = TelemetryRecord(
            timestamp=ts,
            location=zone,
            altitude_m=12.0 + (idx % 10),
            battery_pct=max(25.0, 100.0 - (idx % 70)),
        )
        frames.append(
            VideoFrame(
                frame_id=idx,
                telemetry=tel,
                raw_description=tmpl_text.format(zone=zone.lower()),
                ground_truth_objects=[obj.model_copy() for obj in tmpl_objs],
            )
        )
    return frames
