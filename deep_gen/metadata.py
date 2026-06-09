"""CelebV-HQ metadata parsing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep_gen.bbox import BBoxFeatures, compute_bbox_features
from deep_gen.utils import read_json


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    video_path: Path
    start_sec: float
    end_sec: float
    bbox: BBoxFeatures
    appearance: list[int]
    action: list[int]
    emotion: str
    frame_sec: float

    @property
    def duration(self) -> float:
        """Duration in seconds."""

        return self.end_sec - self.start_sec


@dataclass(frozen=True)
class MetadataBundle:
    appearance_mapping: list[str]
    action_mapping: list[str]
    clips: dict[str, dict[str, Any]]


def load_metadata(path: Path) -> MetadataBundle:
    """Load CelebV-HQ metadata and validate its top-level structure."""

    raw = read_json(path)
    meta_info = raw.get("meta_info")
    clips = raw.get("clips")
    if not isinstance(meta_info, dict) or not isinstance(clips, dict):
        raise ValueError("Expected celebvhq_info.json with meta_info and clips objects")
    appearance_mapping = meta_info.get("appearance_mapping")
    action_mapping = meta_info.get("action_mapping")
    if not isinstance(appearance_mapping, list) or not isinstance(action_mapping, list):
        raise ValueError("Missing appearance_mapping or action_mapping in meta_info")
    return MetadataBundle(
        appearance_mapping=[str(item) for item in appearance_mapping],
        action_mapping=[str(item) for item in action_mapping],
        clips=clips,
    )


def deterministic_frame_times(start_sec: float, end_sec: float, frames_per_clip: int) -> list[float]:
    """Return deterministic timestamps inside the labeled clip duration."""

    if frames_per_clip <= 0:
        raise ValueError("frames_per_clip must be positive")
    duration = end_sec - start_sec
    if duration <= 0:
        return []
    step = duration / (frames_per_clip + 1)
    return [start_sec + step * (index + 1) for index in range(frames_per_clip)]


def emotion_at_time(emotion_payload: Any, relative_sec: float) -> str:
    """Resolve segmented or clip-level emotion labels at a relative timestamp."""

    if isinstance(emotion_payload, str):
        return emotion_payload
    if not isinstance(emotion_payload, list):
        return "unknown"
    for segment in emotion_payload:
        if not isinstance(segment, dict):
            continue
        start = float(segment.get("start_sec", 0.0))
        end = float(segment.get("end_sec", 0.0))
        if start <= relative_sec <= end:
            return str(segment.get("emotion", "unknown"))
    if emotion_payload:
        first = emotion_payload[0]
        if isinstance(first, dict):
            return str(first.get("emotion", "unknown"))
    return "unknown"


def iter_clip_records(
    metadata: MetadataBundle,
    video_dir: Path,
    frames_per_clip: int,
) -> list[ClipRecord]:
    """Expand clip metadata into one record per sampled frame."""

    records: list[ClipRecord] = []
    for clip_id, clip in metadata.clips.items():
        duration = clip["duration"]
        start_sec = float(duration["start_sec"])
        end_sec = float(duration["end_sec"])
        for frame_sec in deterministic_frame_times(start_sec, end_sec, frames_per_clip):
            attributes = clip["attributes"]
            emotion = emotion_at_time(attributes["emotion"]["labels"], frame_sec - start_sec)
            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    video_path=video_dir / f"{clip_id}.mp4",
                    start_sec=start_sec,
                    end_sec=end_sec,
                    bbox=compute_bbox_features(clip["bbox"]),
                    appearance=[int(value) for value in attributes["appearance"]],
                    action=[int(value) for value in attributes["action"]],
                    emotion=emotion,
                    frame_sec=frame_sec,
                )
            )
    return records

