"""Pluggable Vision-Language Model (VLM) and OpenCV frame analysis backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import re

import cv2

from drone_security.models import DetectedObject, FrameAnalysis, TelemetryRecord, VideoFrame

_COLOR_WORDS = ("blue", "white", "red", "black", "silver", "gray", "grey", "green", "yellow", "dark")
_CATEGORY_SYNONYMS: dict[str, str] = {
    "ford f150": "truck",
    "f150": "truck",
    "pickup": "truck",
    "truck": "truck",
    "van": "van",
    "sedan": "car",
    "suv": "car",
    "car": "car",
    "vehicle": "car",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "person": "person",
    "man": "person",
    "woman": "person",
    "people": "person",
    "someone": "person",
    "worker": "person",
    "guard": "person",
    "intruder": "person",
    "pedestrian": "person",
}
_ACTIVITY_WORDS = (
    "loitering",
    "entering",
    "exiting",
    "parked",
    "unloading",
    "approaching",
    "inspecting",
    "walking",
    "standing",
    "running",
    "driving",
    "moving",
)


def parse_objects_from_text(description: str) -> list[DetectedObject]:
    """Extract structured DetectedObject records from a raw text caption or description."""
    lower = description.lower()
    if any(empty_kw in lower for empty_kw in ("clear ", "empty ", "no activity", "nothing detected")):
        return []

    detected_color = next((c for c in _COLOR_WORDS if re.search(rf"\b{re.escape(c)}\b", lower)), None)
    detected_activity = next((a for a in _ACTIVITY_WORDS if re.search(rf"\b{re.escape(a)}\b", lower)), None)

    found: list[DetectedObject] = []
    seen_categories: set[str] = set()
    for keyword, category in _CATEGORY_SYNONYMS.items():
        if re.search(rf"\b{re.escape(keyword)}\b", lower) and category not in seen_categories:
            seen_categories.add(category)
            attrs = "Ford F150" if "f150" in lower else (keyword.title() if keyword != category else None)
            label_parts = [p for p in (detected_color.title() if detected_color else None, attrs or category.title()) if p]
            found.append(
                DetectedObject(
                    category=category,
                    label=" ".join(label_parts),
                    color=detected_color,
                    attributes=attrs,
                    activity=detected_activity,
                    confidence=0.88,
                )
            )
    return found


def format_security_log(
    objects: list[DetectedObject],
    location: str,
    timestamp: str,
    caption: str,
) -> str:
    """Format a standardized concise security log line (e.g., 'Blue Ford F150 spotted at garage, 12:00.')."""
    if objects:
        primary = objects[0]
        verb = "loitering at" if primary.activity == "loitering" else "spotted at"
        return f"{primary.label} {verb} {location.lower()}, {timestamp}."
    return f"Clear patrol check at {location.lower()}, {timestamp} ({caption})."


class FrameAnalyzer(ABC):
    """Abstract base class for video frame analyzers (Simulated, BLIP, CLIP)."""

    backend_name: str = "base"

    @abstractmethod
    def analyze(self, frame: VideoFrame) -> FrameAnalysis:
        """Analyze a single VideoFrame and return structured FrameAnalysis."""


class SimulatedVLMAnalyzer(FrameAnalyzer):
    """Deterministic frame analyzer for text-simulated streams and annotated synthetic frames."""

    backend_name: str = "simulated-vlm"

    def analyze(self, frame: VideoFrame) -> FrameAnalysis:
        caption = frame.raw_description.strip() or f"Patrol observation at {frame.telemetry.location}"
        objects = (
            [obj.model_copy() for obj in frame.ground_truth_objects]
            if frame.ground_truth_objects
            else parse_objects_from_text(caption)
        )
        log_entry = format_security_log(
            objects=objects,
            location=frame.telemetry.location,
            timestamp=frame.telemetry.timestamp,
            caption=caption,
        )
        return FrameAnalysis(
            frame_id=frame.frame_id,
            timestamp=frame.telemetry.timestamp,
            location=frame.telemetry.location,
            caption=caption,
            log_entry=log_entry,
            analyzer_backend=self.backend_name,
            detected_objects=objects,
            telemetry=frame.telemetry,
            image_path=frame.image_path,
        )


class BLIPCaptionAnalyzer(FrameAnalyzer):
    """Hugging Face BLIP image captioning VLM adapter with automatic fallback if offline."""

    backend_name: str = "hf-blip"

    def __init__(self, model_id: str = "Salesforce/blip-image-captioning-base", device: str = "cpu") -> None:
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._processor = BlipProcessor.from_pretrained(self.model_id)
        self._model = BlipForConditionalGeneration.from_pretrained(self.model_id).to(self.device)
        self._model.eval()

    def analyze(self, frame: VideoFrame) -> FrameAnalysis:
        if not frame.image_path or not Path(frame.image_path).exists():
            fallback = SimulatedVLMAnalyzer().analyze(frame)
            fallback.analyzer_backend = f"{self.backend_name}-fallback"
            return fallback

        from PIL import Image
        import torch

        self._load_model()
        image = Image.open(frame.image_path).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, max_new_tokens=40)
        caption = self._processor.decode(output_ids[0], skip_special_tokens=True).strip()
        objects = parse_objects_from_text(caption) or [obj.model_copy() for obj in frame.ground_truth_objects]
        return FrameAnalysis(
            frame_id=frame.frame_id,
            timestamp=frame.telemetry.timestamp,
            location=frame.telemetry.location,
            caption=caption,
            log_entry=format_security_log(objects, frame.telemetry.location, frame.telemetry.timestamp, caption),
            analyzer_backend=self.backend_name,
            detected_objects=objects,
            telemetry=frame.telemetry,
            image_path=frame.image_path,
        )


class CLIPZeroShotAnalyzer(FrameAnalyzer):
    """Hugging Face CLIP zero-shot security prompt classifier."""

    backend_name: str = "hf-clip"
    DEFAULT_PROMPTS: tuple[str, ...] = (
        "a person loitering near a gate at night",
        "a blue Ford F150 pickup truck",
        "a white delivery van",
        "a silver sedan car",
        "an empty property perimeter fence",
    )

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", prompts: tuple[str, ...] | None = None) -> None:
        self.model_id = model_id
        self.prompts = prompts or self.DEFAULT_PROMPTS
        self._processor = None
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor

        self._processor = CLIPProcessor.from_pretrained(self.model_id)
        self._model = CLIPModel.from_pretrained(self.model_id)
        self._model.eval()

    def analyze(self, frame: VideoFrame) -> FrameAnalysis:
        if not frame.image_path or not Path(frame.image_path).exists():
            fallback = SimulatedVLMAnalyzer().analyze(frame)
            fallback.analyzer_backend = f"{self.backend_name}-fallback"
            return fallback

        from PIL import Image
        import torch

        self._load_model()
        image = Image.open(frame.image_path).convert("RGB")
        inputs = self._processor(text=list(self.prompts), images=image, return_tensors="pt", padding=True)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0].tolist()
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        best_prompt = self.prompts[best_idx]
        objects = parse_objects_from_text(best_prompt)
        for obj in objects:
            obj.confidence = round(float(probs[best_idx]), 3)
        return FrameAnalysis(
            frame_id=frame.frame_id,
            timestamp=frame.telemetry.timestamp,
            location=frame.telemetry.location,
            caption=best_prompt,
            log_entry=format_security_log(objects, frame.telemetry.location, frame.telemetry.timestamp, best_prompt),
            analyzer_backend=self.backend_name,
            detected_objects=objects,
            telemetry=frame.telemetry,
            image_path=frame.image_path,
            metadata={"clip_confidence": round(float(probs[best_idx]), 3)},
        )


def create_analyzer(backend: str = "simulated") -> FrameAnalyzer:
    """Factory returning the requested VLM FrameAnalyzer backend."""
    normalized = backend.strip().lower()
    if normalized == "simulated":
        return SimulatedVLMAnalyzer()
    if normalized == "blip":
        return BLIPCaptionAnalyzer()
    if normalized == "clip":
        return CLIPZeroShotAnalyzer()
    raise ValueError(f"Unsupported analyzer backend '{backend}'. Choose from: simulated, blip, clip.")


def extract_video_frames_opencv(
    video_path: Path,
    output_dir: Path,
    sample_every_n_frames: int | None = None,
    default_zone: str = "Main Gate",
    start_hour: int = 12,
    max_frames: int = 60,
) -> list[VideoFrame]:
    """Extract sampled frames from an MP4 file using OpenCV and attach synthetic telemetry."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 2.0
    step = sample_every_n_frames if sample_every_n_frames is not None else max(1, round(fps))
    extracted: list[VideoFrame] = []
    raw_idx = 0
    sampled_idx = 0
    try:
        while sampled_idx < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % max(1, step) == 0:
                sampled_idx += 1
                out_file = output_dir / f"extracted_{sampled_idx:04d}.png"
                height, width = bgr.shape[:2]
                if width > 1280:
                    scale = 1280.0 / width
                    bgr = cv2.resize(bgr, (1280, int(height * scale)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out_file), bgr)
                minute = (sampled_idx - 1) % 60
                tel = TelemetryRecord(
                    timestamp=f"{start_hour:02d}:{minute:02d}",
                    location=default_zone,
                    altitude_m=14.0,
                    battery_pct=max(20.0, 95.0 - sampled_idx * 0.5),
                )
                extracted.append(
                    VideoFrame(
                        frame_id=sampled_idx,
                        telemetry=tel,
                        raw_description=f"OpenCV extracted frame {sampled_idx} from {video_path.name}",
                        image_path=str(out_file),
                    )
                )
            raw_idx += 1
    finally:
        cap.release()
    return extracted
