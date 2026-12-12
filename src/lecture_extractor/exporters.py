"""Exporters for transcript.md, slides.pdf, lecture.pdf, lecture.json, and report.json."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from .cache import atomic_write_json, atomic_write_text
from .config import OutputConfig
from .models import PipelineReport, SlideRecord, TranscriptResult, VideoMetadata


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def _register_unicode_font() -> str:
    """Register a system Unicode TTF font supporting Latin, CJK, and math symbols."""
    font_name = "LectureUnicode"
    if font_name in pdfmetrics.getRegisteredFontNames():
        return font_name

    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            try:
                pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
                return font_name
            except Exception:
                continue

    # Fallback: try .ttc with subfontIndex=0
    ttc_candidates = [
        Path("/System/Library/Fonts/STHeiti Light.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    ]
    for ttc_path in ttc_candidates:
        if ttc_path.exists():
            try:
                pdfmetrics.registerFont(TTFont(font_name, str(ttc_path), subfontIndex=0))
                return font_name
            except Exception:
                continue

    return "Helvetica"


def export_transcript_md(
    out_path: Path,
    metadata: VideoMetadata,
    transcript: TranscriptResult,
) -> None:
    lines = [
        f"# {metadata.filename}",
        "",
        f"- **Language**: `{transcript.language}`",
        f"- **Duration**: `{format_timestamp(metadata.duration)}` ({metadata.duration:.2f}s)",
        f"- **Segments**: `{len(transcript.segments)}`",
        "",
        "## Transcript",
        "",
    ]
    if not transcript.segments:
        lines.append("_No speech detected or no audio track present._")
    else:
        for seg in transcript.segments:
            lines.append(
                f"- **[{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}]** {seg.text}"
            )
    lines.append("")
    atomic_write_text(out_path, "\n".join(lines))


def export_slides_pdf(
    out_path: Path,
    slides: list[SlideRecord],
    output_dir: Path,
) -> None:
    """Export slides.pdf containing ONLY key slides & board frames at native resolution."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.pdf")

    c = rl_canvas.Canvas(str(tmp_path))
    if not slides:
        c.setPageSize(A4)
        font_name = _register_unicode_font()
        c.setFont(font_name, 14)
        c.drawString(72, 750, "No key slides detected.")
        c.save()
        tmp_path.replace(out_path)
        return

    for slide in slides:
        img_file = output_dir / slide.image_path
        with Image.open(img_file) as im:
            px_w, px_h = im.size
        # Use 1 pixel = 1 PDF point (or exact native pixel dimensions) so zero downscaling occurs
        page_w = float(px_w)
        page_h = float(px_h)
        c.setPageSize((page_w, page_h))
        c.drawImage(ImageReader(str(img_file)), 0, 0, width=page_w, height=page_h)
        c.showPage()

    c.save()
    tmp_path.replace(out_path)


def export_lecture_pdf(
    out_path: Path,
    metadata: VideoMetadata,
    transcript: TranscriptResult,
    slides: list[SlideRecord],
    output_dir: Path,
    out_cfg: OutputConfig,
) -> None:
    """Export lecture.pdf: chronological HD slides/board frames paired with speech transcript."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.pdf")
    font_name = _register_unicode_font()

    margin = float(out_cfg.pdf_page_margin_pt)
    doc = SimpleDocTemplate(
        str(tmp_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title=metadata.filename,
    )
    avail_w = A4[0] - 2 * margin
    avail_h = A4[1] - 2 * margin

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "LectureTitle",
        parent=base_styles["Heading1"],
        fontName=font_name,
        fontSize=out_cfg.pdf_title_font_size + 4,
        leading=out_cfg.pdf_title_font_size + 9,
        textColor=colors.HexColor("#111827"),
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "LectureMeta",
        parent=base_styles["Normal"],
        fontName=font_name,
        fontSize=out_cfg.pdf_body_font_size,
        leading=out_cfg.pdf_body_font_size + 4,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=10,
    )
    slide_header_style = ParagraphStyle(
        "SlideHeader",
        parent=base_styles["Heading2"],
        fontName=font_name,
        fontSize=out_cfg.pdf_title_font_size,
        leading=out_cfg.pdf_title_font_size + 5,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=4,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "TranscriptBody",
        parent=base_styles["Normal"],
        fontName=font_name,
        fontSize=out_cfg.pdf_body_font_size,
        leading=out_cfg.pdf_body_font_size + 5,
        textColor=colors.HexColor("#111827"),
        spaceAfter=4,
    )
    ocr_style = ParagraphStyle(
        "OcrBody",
        parent=base_styles["Normal"],
        fontName=font_name,
        fontSize=max(8, out_cfg.pdf_body_font_size - 1),
        leading=max(11, out_cfg.pdf_body_font_size + 3),
        textColor=colors.HexColor("#374151"),
        leftIndent=8,
        spaceAfter=6,
    )

    story = [
        Paragraph(escape(metadata.filename), title_style),
        Paragraph(
            escape(
                f"Language: {transcript.language}  |  Duration: {format_timestamp(metadata.duration)}  "
                f"|  Resolution: {metadata.width}x{metadata.height}  |  Keyframes: {len(slides)}"
            ),
            meta_style,
        ),
    ]

    if not slides:
        story.append(Paragraph("No keyframes detected.", body_style))
        for seg in transcript.segments:
            ts_str = f"[{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}] "
            story.append(Paragraph(escape(ts_str + seg.text), body_style))
    else:
        for idx, slide in enumerate(slides):
            if idx > 0:
                story.append(PageBreak())

            header = (
                f"Slide #{slide.slide_id}  "
                f"[{format_timestamp(slide.start_time)} - {format_timestamp(slide.end_time)}]  "
                f"({slide.detection_type}, group {slide.slide_group_id} v{slide.version_index}, "
                f"{slide.width}x{slide.height})"
            )
            story.append(Paragraph(escape(header), slide_header_style))

            img_file = output_dir / slide.image_path
            with Image.open(img_file) as im:
                px_w, px_h = im.size
            max_img_h = avail_h * 0.52
            scale = min(avail_w / max(1, px_w), max_img_h / max(1, px_h))
            draw_w = px_w * scale
            draw_h = px_h * scale

            # RLImage keeps the underlying full-resolution image stream inside the PDF
            story.append(RLImage(str(img_file), width=draw_w, height=draw_h))
            story.append(Spacer(1, 8))

            if slide.transcript_segments:
                for seg in slide.transcript_segments:
                    if out_cfg.include_timestamps_in_lecture_pdf:
                        line = f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}] {seg.text}"
                    else:
                        line = seg.text
                    story.append(Paragraph(escape(line), body_style))
            else:
                story.append(Paragraph("<i>(No speech in this interval)</i>", meta_style))

            if slide.ocr_text.strip():
                story.append(Spacer(1, 4))
                story.append(Paragraph("<b>Optional OCR Text:</b>", meta_style))
                for ocr_line in slide.ocr_text.splitlines():
                    if ocr_line.strip():
                        story.append(Paragraph(escape(ocr_line.strip()), ocr_style))

    doc.build(story)
    tmp_path.replace(out_path)


def export_lecture_json(
    out_path: Path,
    metadata: VideoMetadata,
    transcript: TranscriptResult,
    slides: list[SlideRecord],
) -> None:
    payload = {
        "video": {
            "source_path": metadata.source_path,
            "filename": metadata.filename,
            "width": metadata.width,
            "height": metadata.height,
            "fps": round(metadata.fps, 4),
            "duration": round(metadata.duration, 3),
            "has_audio": metadata.has_audio,
        },
        "transcript": transcript.to_dict(),
        "slides": [s.to_dict() for s in slides],
    }
    atomic_write_json(out_path, payload)


def export_report_json(out_path: Path, report: PipelineReport) -> None:
    atomic_write_json(out_path, report.to_dict())
