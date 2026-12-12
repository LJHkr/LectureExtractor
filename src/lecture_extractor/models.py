"""Core data models for LectureExtractor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


DetectionType = Literal[
    "initial",
    "slide_change",
    "board_change",
    "note_add",
    "note_modify",
    "before_erase",
    "post_erase",
    "milestone",
]


@dataclass
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        return cls(
            id=int(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
            words=list(data.get("words") or []),
        )


@dataclass
class TranscriptResult:
    language: str
    duration: float
    segments: list[TranscriptSegment]
    full_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "duration": self.duration,
            "segments": [s.to_dict() for s in self.segments],
            "full_text": self.full_text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptResult:
        return cls(
            language=str(data.get("language", "unknown")),
            duration=float(data.get("duration", 0.0)),
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments", [])],
            full_text=str(data.get("full_text", "")),
        )


@dataclass
class CandidateFrame:
    candidate_id: int
    frame_index: int
    timestamp: float
    start_time: float
    end_time: float
    detection_type: DetectionType
    slide_group_id: int
    version_index: int
    image_path: str
    width: int
    height: int
    detail_score: float
    ssim_to_prev: float
    phash: str
    phash_dist_to_prev: int
    changed_blocks: int
    added_detail_ratio: float
    removed_detail_ratio: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateFrame:
        return cls(**data)


@dataclass
class SlideRecord:
    slide_id: int
    slide_group_id: int
    version_index: int
    timestamp: float
    start_time: float
    end_time: float
    detection_type: DetectionType
    image_path: str
    width: int
    height: int
    detail_score: float
    ssim_to_prev: float
    phash_dist_to_prev: int
    transcript_segments: list[TranscriptSegment] = field(default_factory=list)
    transcript_text: str = ""
    ocr_text: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slide_id": self.slide_id,
            "slide_group_id": self.slide_group_id,
            "version_index": self.version_index,
            "timestamp": round(self.timestamp, 3),
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "detection_type": self.detection_type,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "detail_score": round(self.detail_score, 4),
            "ssim_to_prev": round(self.ssim_to_prev, 4),
            "phash_dist_to_prev": self.phash_dist_to_prev,
            "transcript_segments": [s.to_dict() for s in self.transcript_segments],
            "transcript_text": self.transcript_text,
            "ocr_text": self.ocr_text,
            "notes": self.notes,
        }


@dataclass
class VideoMetadata:
    source_path: str
    filename: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float
    has_audio: bool


@dataclass
class PipelineReport:
    source_video: str
    output_dir: str
    status: str
    video_metadata: dict[str, Any]
    language: str
    stage_timings_sec: dict[str, float]
    total_duration_sec: float
    frames_sampled: int
    candidates_detected: int
    slides_kept: int
    duplicates_removed: int
    collapsed_incremental: int
    erasure_versions_retained: int
    transcript_segments_count: int
    ocr_enabled: bool
    ocr_backend: str
    resumed_from_cache: dict[str, bool]
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
