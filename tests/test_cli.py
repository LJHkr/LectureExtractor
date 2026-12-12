"""Tests for CLI entry point and optional OCR engine."""

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from click.testing import CliRunner

from lecture_extractor.cli import main
from lecture_extractor.config import OcrConfig
from lecture_extractor.ocr import OcrEngine


def test_cli_runs_single_video_end_to_end(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    w, h = 640, 360
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w, h))
    for i in range(8):
        frame = np.full((h, w, 3), 240 if i < 4 else 40, dtype=np.uint8)
        cv2.putText(frame, f"Slide {i // 4}", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (120, 120, 120), 3)
        writer.write(frame)
    writer.release()

    out_dir = tmp_path / "out"
    runner = CliRunner()
    res = runner.invoke(main, [str(video_path), "-o", str(out_dir), "--fps", "2.0", "--quiet"])
    assert res.exit_code == 0, res.output

    vid_out = out_dir / "sample"
    assert (vid_out / "lecture.pdf").exists()
    assert (vid_out / "slides.pdf").exists()
    assert (vid_out / "transcript.md").exists()
    assert (vid_out / "lecture.json").exists()
    assert (vid_out / "report.json").exists()


def test_ocr_disabled_by_default_and_never_replaces_images(tmp_path: Path) -> None:
    eng = OcrEngine(OcrConfig(enabled=False))
    assert eng.active_backend == "none"
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.zeros((100, 100, 3), dtype=np.uint8))
    assert eng.recognize(img) == ""

    with patch("shutil.which", return_value=None):
        eng_missing = OcrEngine(OcrConfig(enabled=True, backend="tesseract"))
        assert eng_missing.active_backend == "none"
        assert eng_missing.recognize(img) == ""
