"""Tests for configuration loading, validation, and ROI resolution."""

from pathlib import Path

import pytest

from lecture_extractor.config import ExtractorConfig, load_config, resolve_region_to_pixels


def test_default_config_valid() -> None:
    cfg = load_config()
    assert cfg.video.sample_fps == 2.0
    assert cfg.audio.whisper_model == "mlx-community/whisper-large-v3-turbo"
    assert cfg.audio.task == "transcribe"
    assert cfg.ocr.enabled is False


def test_load_example_config() -> None:
    example = Path(__file__).resolve().parents[1] / "config.example.yaml"
    cfg = load_config(example)
    assert cfg.video.sample_fps == 2.0
    assert cfg.dedup.same_slide_keep_mode == "most_complete"


def test_resolve_region_normalized_and_pixels() -> None:
    assert resolve_region_to_pixels([0.1, 0.2, 0.5, 0.6], 1000, 500) == (100, 100, 500, 300)
    assert resolve_region_to_pixels([50, 40, 200, 100], 1000, 500) == (50, 40, 200, 100)
    # Clamped out-of-bounds
    assert resolve_region_to_pixels([900, 450, 200, 100], 1000, 500) == (900, 450, 100, 50)


def test_invalid_config_raises() -> None:
    cfg = ExtractorConfig()
    cfg.audio.task = "translate"
    with pytest.raises(ValueError, match="transcribe"):
        cfg.validate()
