"""Tests for end-to-end pipeline, checkpoint resume, retry handling, and directory batching."""

import json
from pathlib import Path

import cv2
import numpy as np

from lecture_extractor.config import ExtractorConfig
from lecture_extractor.models import TranscriptResult, TranscriptSegment
from lecture_extractor.pipeline import process_batch, process_video


def _make_mp4(path: Path, n_frames: int = 12, fps: int = 4) -> None:
    w, h = 640, 360
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), 240 if i < 6 else 40, dtype=np.uint8)
        cv2.putText(frame, f"Frame {i // 6}", (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 120, 120), 3)
        writer.write(frame)
    writer.release()


def test_pipeline_resume_and_batch(tmp_path: Path) -> None:
    in_dir = tmp_path / "videos"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    v1 = in_dir / "part1.mp4"
    v2 = in_dir / "part2.mp4"
    _make_mp4(v1)
    _make_mp4(v2)

    cfg = ExtractorConfig()
    cfg.runtime.progress = False
    cfg.video.sample_fps = 2.0

    reports = process_batch(in_dir, out_dir, cfg)
    assert len(reports) == 2
    assert all(r.status == "success" for r in reports)

    for name in ("part1", "part2"):
        d = out_dir / name
        assert (d / "lecture.pdf").exists()
        assert (d / "slides.pdf").exists()
        assert (d / "transcript.md").exists()
        assert (d / "lecture.json").exists()
        assert (d / "report.json").exists()
        assert any((d / "slides").glob("slide_*.png"))

    # Second run on v1 with resume=True should reuse cached video_analyze and deduplicate
    r2 = process_video(v1, out_dir / "part1", cfg)
    assert r2.resumed_from_cache["video_analyze"] is True
    assert r2.resumed_from_cache["deduplicate"] is True
    rep_json = json.loads((out_dir / "part1" / "report.json").read_text(encoding="utf-8"))
    assert rep_json["resumed_from_cache"]["video_analyze"] is True


def test_pipeline_retry_succeeds_after_transient_error(tmp_path: Path) -> None:
    from lecture_extractor.cache import retry_call

    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise RuntimeError("transient glitch")
        return "ok"

    assert retry_call(flaky, max_retries=3, delay_seconds=0.01) == "ok"
    assert attempts["count"] == 2
