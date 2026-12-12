"""Configuration schema, YAML loading, and ROI resolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


RegionSpec = list[float]  # [x, y, w, h] either normalized [0..1] or pixels


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    whisper_model: str = "mlx-community/whisper-large-v3-turbo"
    language: str | None = None
    task: str = "transcribe"
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    hallucination_silence_threshold: float | None = 1.5
    collapse_repetitions: bool = True


@dataclass
class VideoConfig:
    sample_fps: float = 2.0
    analysis_max_width: int = 1280
    crop_region: RegionSpec | None = None
    exclude_regions: list[RegionSpec] = field(default_factory=list)
    auto_suppress_pip: bool = True
    pip_corner_max_fraction: float = 0.24
    pip_activity_ratio_threshold: float = 0.65
    clock_corner_width_fraction: float = 0.16
    clock_corner_height_fraction: float = 0.09


@dataclass
class DetectionConfig:
    slide_change_ssim: float = 0.85
    slide_change_phash_dist: int = 10
    slide_change_block_ratio: float = 0.25
    pixel_diff_threshold: int = 22
    detail_blur_ksize: int = 21
    detail_threshold: int = 14
    grid_rows: int = 12
    grid_cols: int = 16
    block_change_ratio_threshold: float = 0.03
    min_note_area_px: int = 220
    min_note_bbox_size: int = 24
    note_add_min_blocks: int = 1
    erase_min_removed_detail: float = 0.00075
    erase_block_loss_ratio: float = 0.30
    erase_min_blocks: int = 1
    settle_frames: int = 2
    max_unsettle_seconds: float = 10.0
    min_scene_duration: float = 0.5


@dataclass
class DedupConfig:
    same_slide_keep_mode: str = "most_complete"  # "most_complete" | "all_milestones"
    ssim_threshold: float = 0.985
    phash_threshold: int = 4
    local_max_block_diff_ratio: float = 0.025
    local_min_component_area_px: int = 200
    same_slide_ssim: float = 0.86
    filter_blank_frames: bool = True
    min_slide_detail_score: float = 0.0015
    blank_max_detail_score: float = 0.006
    blank_max_gray_std: float = 12.0
    dedup_non_adjacent: bool = True


@dataclass
class OcrConfig:
    enabled: bool = False
    backend: str = "auto"  # "auto" | "vision" | "tesseract" | "none"
    languages: list[str] = field(default_factory=lambda: ["en-US", "zh-Hans"])


@dataclass
class OutputConfig:
    image_format: str = "png"
    pdf_page_margin_pt: float = 24.0
    pdf_title_font_size: int = 13
    pdf_body_font_size: int = 10
    include_timestamps_in_lecture_pdf: bool = True


@dataclass
class RuntimeConfig:
    resume: bool = True
    max_retries: int = 3
    retry_delay_seconds: float = 2.0
    progress: bool = True
    recursive: bool = False
    keep_cache: bool = True
    max_workers: int = 0

@dataclass
class ExtractorConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.video.sample_fps <= 0:
            raise ValueError("video.sample_fps must be > 0")
        if self.video.analysis_max_width < 160:
            raise ValueError("video.analysis_max_width must be >= 160")
        if self.audio.task != "transcribe":
            raise ValueError("audio.task must be 'transcribe' to preserve original language")
        if self.dedup.same_slide_keep_mode not in {"most_complete", "all_milestones"}:
            raise ValueError("dedup.same_slide_keep_mode must be 'most_complete' or 'all_milestones'")
        if self.ocr.backend not in {"auto", "vision", "tesseract", "none"}:
            raise ValueError("ocr.backend must be auto|vision|tesseract|none")
        if self.runtime.max_workers < 0:
            raise ValueError("runtime.max_workers must be >= 0")
        if self.dedup.min_slide_detail_score < 0 or self.dedup.blank_max_detail_score < 0:
            raise ValueError("dedup blank detail thresholds must be >= 0")
        if not (0.0 < self.video.clock_corner_width_fraction <= 0.5) or not (
            0.0 < self.video.clock_corner_height_fraction <= 0.5
        ):
            raise ValueError("video clock corner fractions must be in (0, 0.5]")
        if self.video.crop_region is not None:
            _validate_region_spec(self.video.crop_region, "video.crop_region")
        for idx, reg in enumerate(self.video.exclude_regions):
            _validate_region_spec(reg, f"video.exclude_regions[{idx}]")


def _validate_region_spec(reg: RegionSpec, name: str) -> None:
    if len(reg) != 4:
        raise ValueError(f"{name} must have 4 elements [x, y, w, h]")
    x, y, w, h = reg
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"{name} must have non-negative x,y and positive w,h")


def resolve_region_to_pixels(
    region: RegionSpec, frame_width: int, frame_height: int
) -> tuple[int, int, int, int]:
    """Convert normalized [0..1] or pixel [x, y, w, h] into clamped integer pixel box (x, y, w, h)."""
    x, y, w, h = [float(v) for v in region]
    is_normalized = max(x, y, w, h) <= 1.0 and (x + w) <= 1.001 and (y + h) <= 1.001
    if is_normalized:
        px = int(round(x * frame_width))
        py = int(round(y * frame_height))
        pw = int(round(w * frame_width))
        ph = int(round(h * frame_height))
    else:
        px, py, pw, ph = int(round(x)), int(round(y)), int(round(w)), int(round(h))

    px = max(0, min(px, frame_width - 1))
    py = max(0, min(py, frame_height - 1))
    pw = max(1, min(pw, frame_width - px))
    ph = max(1, min(ph, frame_height - py))
    return px, py, pw, ph


def _merge_dataclass(instance: Any, overrides: dict[str, Any]) -> None:
    for key, val in overrides.items():
        if not hasattr(instance, key):
            raise ValueError(f"Unknown config key: {key}")
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(val, dict):
            _merge_dataclass(current, val)
        else:
            setattr(instance, key, val)


def load_config(config_path: str | Path | None = None) -> ExtractorConfig:
    cfg = ExtractorConfig()
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("Config file root must be a YAML mapping")
        _merge_dataclass(cfg, raw)
    cfg.validate()
    return cfg
