"""CLI entry point for LectureExtractor."""

from __future__ import annotations

from pathlib import Path
import sys

import click
from rich.console import Console

from .config import load_config
from .pipeline import process_batch


def _parse_region(val: str) -> list[float]:
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 4:
        raise click.BadParameter("Region must have 4 comma-separated numbers: x,y,w,h")
    try:
        return [float(x) for x in parts]
    except ValueError as exc:
        raise click.BadParameter(f"Invalid region numbers: {val}") from exc


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "output_dir", type=click.Path(path_type=Path), default=Path("output"), show_default=True, help="Output root directory.")
@click.option("-c", "--config", "config_path", type=click.Path(exists=True, path_type=Path), default=None, help="YAML config file path.")
@click.option("--fps", type=float, default=None, help="Video sampling FPS (default: 2.0).")
@click.option("--language", type=str, default=None, help="Source speech language code (e.g. zh, en); default auto-detect without translation.")
@click.option("--model", "whisper_model", type=str, default=None, help="MLX Whisper model repo/path.")
@click.option("--crop", "crop_region", type=str, default=None, help="Crop region x,y,w,h (normalized 0..1 or pixels).")
@click.option("--exclude", "exclude_regions", multiple=True, help="Exclude region x,y,w,h (repeatable, e.g. webcam/controls).")
@click.option("--keep-mode", type=click.Choice(["most_complete", "all_milestones"]), default=None, help="Same-slide retention mode.")
@click.option("--ocr/--no-ocr", default=None, help="Enable or disable optional OCR.")
@click.option("--ocr-backend", type=click.Choice(["auto", "vision", "tesseract", "none"]), default=None, help="OCR backend when OCR is enabled.")
@click.option("--resume/--no-resume", default=None, help="Resume from cached intermediate stages.")
@click.option("--recursive/--no-recursive", default=None, help="Recursively scan input directory.")
@click.option("--retries", type=int, default=None, help="Max retries per stage on failure.")
@click.option("--workers", type=int, default=None, help="Max parallel CPU workers (0 = auto, 1 = sequential).")
@click.option("--quiet", is_flag=True, help="Suppress progress bars and console output.")
def main(
    input_path: Path,
    output_dir: Path,
    config_path: Path | None,
    fps: float | None,
    language: str | None,
    whisper_model: str | None,
    crop_region: str | None,
    exclude_regions: tuple[str, ...],
    keep_mode: str | None,
    ocr: bool | None,
    ocr_backend: str | None,
    resume: bool | None,
    recursive: bool | None,
    retries: int | None,
    workers: int | None,
    quiet: bool,
) -> None:
    """Extract HD slides, handwritten notes, board states, and timestamped speech from MP4 lectures."""
    cfg = load_config(config_path)

    if fps is not None:
        cfg.video.sample_fps = fps
    if language is not None:
        cfg.audio.language = language
    if whisper_model is not None:
        cfg.audio.whisper_model = whisper_model
    if crop_region is not None:
        cfg.video.crop_region = _parse_region(crop_region)
    if exclude_regions:
        cfg.video.exclude_regions = [_parse_region(r) for r in exclude_regions]
    if keep_mode is not None:
        cfg.dedup.same_slide_keep_mode = keep_mode
    if ocr is not None:
        cfg.ocr.enabled = ocr
    if ocr_backend is not None:
        cfg.ocr.backend = ocr_backend
    if resume is not None:
        cfg.runtime.resume = resume
    if recursive is not None:
        cfg.runtime.recursive = recursive
    if retries is not None:
        cfg.runtime.max_retries = retries
    if workers is not None:
        cfg.runtime.max_workers = workers
    if quiet:
        cfg.runtime.progress = False

    cfg.validate()
    console = Console(quiet=not cfg.runtime.progress)
    reports = process_batch(input_path=input_path, output_root=output_dir, cfg=cfg, console=console)
    failed = [r for r in reports if r.status != "success"]
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
