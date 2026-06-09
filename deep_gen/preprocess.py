"""Preprocess CelebV-HQ videos into deterministic 256x256 full-frame images."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from deep_gen.bbox import is_valid_bbox
from deep_gen.config import PreprocessConfig, load_config
from deep_gen.metadata import ClipRecord, iter_clip_records, load_metadata
from deep_gen.utils import set_global_seed, write_json, write_jsonl


def _active_count(values: list[int]) -> int:
    return int(sum(1 for value in values if value))


def _sharpness(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _passes_metadata_filters(record: ClipRecord, config: PreprocessConfig) -> tuple[bool, str]:
    bbox = record.bbox
    if record.duration <= config.min_duration:
        return False, "short_duration"
    if not record.video_path.exists():
        return False, "missing_video"
    if not is_valid_bbox(bbox):
        return False, "invalid_bbox"
    if bbox.area < config.min_bbox_area or bbox.area > config.max_bbox_area:
        return False, "bbox_area"
    if bbox.aspect_ratio < config.min_bbox_aspect or bbox.aspect_ratio > config.max_bbox_aspect:
        return False, "bbox_aspect"
    if _active_count(record.action) > config.max_active_actions:
        return False, "too_many_actions"
    if _active_count(record.appearance) > config.max_active_appearances:
        return False, "too_many_appearances"
    return True, "ok"


def _read_frame(video_path: Path, timestamp_sec: float) -> np.ndarray | None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return None
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
        success, bgr = capture.read()
        if not success or bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def _resize_square(rgb: np.ndarray, image_size: int) -> Image.Image:
    image = Image.fromarray(rgb)
    return image.resize((image_size, image_size), Image.Resampling.LANCZOS)


def _manifest_row(record: ClipRecord, image_path: Path, sharpness: float, image_size: int) -> dict:
    bbox = record.bbox
    return {
        "clip_id": record.clip_id,
        "image_path": str(image_path),
        "video_path": str(record.video_path),
        "frame_sec": record.frame_sec,
        "relative_frame_sec": record.frame_sec - record.start_sec,
        "start_sec": record.start_sec,
        "end_sec": record.end_sec,
        "emotion": record.emotion,
        "appearance": record.appearance,
        "action": record.action,
        "sharpness": sharpness,
        "bbox": {
            "top": bbox.top,
            "bottom": bbox.bottom,
            "left": bbox.left,
            "right": bbox.right,
            "cx": bbox.cx,
            "cy": bbox.cy,
            "width": bbox.width,
            "height": bbox.height,
            "area": bbox.area,
            "aspect_ratio": bbox.aspect_ratio,
            "cropped_top": bbox.cropped_top,
            "cropped_bottom": bbox.cropped_bottom,
            "cropped_left": bbox.cropped_left,
            "cropped_right": bbox.cropped_right,
            "top_px": int(round(bbox.top * image_size)),
            "bottom_px": int(round(bbox.bottom * image_size)),
            "left_px": int(round(bbox.left * image_size)),
            "right_px": int(round(bbox.right * image_size)),
        },
    }


def preprocess_dataset(config: PreprocessConfig) -> dict[str, int]:
    """Decode videos and write a filtered image dataset plus manifest."""

    set_global_seed(config.seed)
    metadata = load_metadata(config.metadata_path)
    records = iter_clip_records(metadata, config.video_dir, config.frames_per_clip)
    if config.max_clips is not None:
        records = records[: config.max_clips]

    image_dir = config.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    filter_counts: dict[str, int] = {}

    for record in tqdm(records, desc="Processing clips"):
        passed, reason = _passes_metadata_filters(record, config)
        if not passed:
            filter_counts[reason] = filter_counts.get(reason, 0) + 1
            continue
        frame = _read_frame(record.video_path, record.frame_sec - record.start_sec)
        if frame is None:
            filter_counts["unreadable_frame"] = filter_counts.get("unreadable_frame", 0) + 1
            continue
        sharpness = _sharpness(frame)
        if sharpness < config.min_sharpness:
            filter_counts["low_sharpness"] = filter_counts.get("low_sharpness", 0) + 1
            continue
        image_path = image_dir / f"{record.clip_id}_{int(round(record.frame_sec * 1000)):08d}.png"
        _resize_square(frame, config.image_size).save(image_path)
        rows.append(_manifest_row(record, image_path, sharpness, config.image_size))

    write_jsonl(config.output_dir / "manifest.jsonl", rows)
    write_json(
        config.output_dir / "metadata.json",
        {
            "appearance_mapping": metadata.appearance_mapping,
            "action_mapping": metadata.action_mapping,
            "config": asdict(config),
            "num_records": len(rows),
            "filter_counts": filter_counts,
        },
    )
    return {"kept": len(rows), "seen": len(records), **filter_counts}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-clips", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config).preprocess
    if args.max_clips is not None:
        config = PreprocessConfig(**{**asdict(config), "max_clips": args.max_clips})
    summary = preprocess_dataset(config)
    print(summary)


if __name__ == "__main__":
    main()
