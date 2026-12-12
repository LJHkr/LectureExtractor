"""Tests for PDF, Markdown, and JSON exporters (including Unicode/CJK and native image resolution)."""

import json
from pathlib import Path

import cv2
import numpy as np
from pypdf import PdfReader

from lecture_extractor.config import OutputConfig
from lecture_extractor.exporters import (
    export_lecture_json,
    export_lecture_pdf,
    export_slides_pdf,
    export_transcript_md,
)
from lecture_extractor.models import SlideRecord, TranscriptResult, TranscriptSegment, VideoMetadata


def test_exports_unicode_pdfs_and_structured_json(tmp_path: Path) -> None:
    slides_dir = tmp_path / "slides"
    slides_dir.mkdir()
    img = np.full((720, 1280, 3), 245, dtype=np.uint8)
    cv2.putText(img, "E = mc^2", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (10, 10, 10), 3)
    img_path = slides_dir / "slide_0001_00m00s.png"
    cv2.imwrite(str(img_path), img)

    meta = VideoMetadata(
        source_path="lecture.mp4",
        filename="lecture.mp4",
        width=1280,
        height=720,
        fps=30.0,
        total_frames=300,
        duration=10.0,
        has_audio=True,
    )
    seg = TranscriptSegment(id=0, start=0.0, end=5.0, text="今天我们学习信息熵 H(X) 和编码理论。")
    tr = TranscriptResult(language="zh", duration=10.0, segments=[seg], full_text=seg.text)
    slide = SlideRecord(
        slide_id=1,
        slide_group_id=1,
        version_index=1,
        timestamp=0.0,
        start_time=0.0,
        end_time=10.0,
        detection_type="initial",
        image_path="slides/slide_0001_00m00s.png",
        width=1280,
        height=720,
        detail_score=0.04,
        ssim_to_prev=1.0,
        phash_dist_to_prev=0,
        transcript_segments=[seg],
        transcript_text=seg.text,
    )

    export_transcript_md(tmp_path / "transcript.md", meta, tr)
    export_slides_pdf(tmp_path / "slides.pdf", [slide], tmp_path)
    export_lecture_pdf(tmp_path / "lecture.pdf", meta, tr, [slide], tmp_path, OutputConfig())
    export_lecture_json(tmp_path / "lecture.json", meta, tr, [slide])

    assert "信息熵" in (tmp_path / "transcript.md").read_text(encoding="utf-8")

    slides_pdf = PdfReader(str(tmp_path / "slides.pdf"))
    assert len(slides_pdf.pages) == 1
    assert float(slides_pdf.pages[0].mediabox.width) == 1280.0
    assert float(slides_pdf.pages[0].mediabox.height) == 720.0

    lecture_pdf = PdfReader(str(tmp_path / "lecture.pdf"))
    assert len(lecture_pdf.pages) >= 1

    data = json.loads((tmp_path / "lecture.json").read_text(encoding="utf-8"))
    assert data["slides"][0]["width"] == 1280
    assert data["transcript"]["language"] == "zh"
