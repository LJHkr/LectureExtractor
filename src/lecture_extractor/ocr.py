"""Optional OCR backends (macOS Vision or Tesseract). Never replaces original images."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import platform
import shutil
import subprocess
import threading
from pathlib import Path
from .config import OcrConfig

_SWIFT_VISION_SCRIPT = r"""
import Foundation
import Vision
import AppKit

let args = CommandLine.arguments
if args.count < 2 {
    print("[]")
    exit(0)
}
let imagePath = args[1]
let langs = args.count > 2 ? args[2].split(separator: ",").map(String.init) : ["en-US", "zh-Hans"]

guard let nsImage = NSImage(contentsOfFile: imagePath),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image\n", stderr)
    exit(1)
}

var recognizedLines: [String] = []
let request = VNRecognizeTextRequest { req, err in
    if let err = err {
        fputs("Vision error: \(err)\n", stderr)
        return
    }
    guard let obs = req.results as? [VNRecognizedTextObservation] else { return }
    for item in obs {
        if let top = item.topCandidates(1).first {
            recognizedLines.append(top.string)
        }
    }
}
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = langs

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
try handler.perform([request])
let data = try JSONSerialization.data(withJSONObject: recognizedLines, options: [])
if let out = String(data: data, encoding: .utf8) {
    print(out)
}
"""


class OcrEngine:
    def __init__(self, cfg: OcrConfig, cache_dir: Path | None = None) -> None:
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.active_backend = self._resolve_backend()
        self._vision_bin: Path | None = None
        self._compile_lock = threading.Lock()

    def _resolve_backend(self) -> str:
        if not self.cfg.enabled or self.cfg.backend == "none":
            return "none"
        if self.cfg.backend == "vision":
            return "vision" if self._has_swift_vision() else "none"
        if self.cfg.backend == "tesseract":
            return "tesseract" if shutil.which("tesseract") else "none"
        # auto
        if self._has_swift_vision():
            return "vision"
        if shutil.which("tesseract"):
            return "tesseract"
        return "none"

    @staticmethod
    def _has_swift_vision() -> bool:
        return platform.system() == "Darwin" and shutil.which("swift") is not None

    def _ensure_vision_binary(self) -> Path | None:
        with self._compile_lock:
            if self._vision_bin and self._vision_bin.exists():
                return self._vision_bin
            if self.cache_dir is None:
                return None
            bin_path = self.cache_dir / "vision_ocr_helper"
            if bin_path.exists():
                self._vision_bin = bin_path
                return bin_path
            swiftc = shutil.which("swiftc")
            if not swiftc:
                return None
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            src_path = self.cache_dir / "vision_ocr_helper.swift"
            src_path.write_text(_SWIFT_VISION_SCRIPT, encoding="utf-8")
            proc = subprocess.run([swiftc, "-O", str(src_path), "-o", str(bin_path)], capture_output=True, text=True)
            if proc.returncode == 0 and bin_path.exists():
                self._vision_bin = bin_path
                return bin_path
            return None

    def recognize_batch(self, image_paths: list[Path], max_workers: int = 4) -> list[str]:
        if self.active_backend == "none" or not image_paths:
            return [""] * len(image_paths)
        if self.active_backend == "vision":
            self._ensure_vision_binary()
        if max_workers <= 1 or len(image_paths) <= 1:
            return [self.recognize(p) for p in image_paths]
        workers = min(max_workers, len(image_paths))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.recognize, image_paths))
    def recognize(self, image_path: Path) -> str:
        if self.active_backend == "none":
            return ""
        if self.active_backend == "vision":
            return self._run_vision(image_path)
        if self.active_backend == "tesseract":
            return self._run_tesseract(image_path)
        return ""

    def _run_vision(self, image_path: Path) -> str:
        langs_arg = ",".join(self.cfg.languages)
        helper = self._ensure_vision_binary()
        if helper is not None:
            cmd = [str(helper), str(image_path), langs_arg]
            proc = subprocess.run(cmd, capture_output=True, text=True)
        else:
            proc = subprocess.run(
                ["swift", "-", str(image_path), langs_arg],
                input=_SWIFT_VISION_SCRIPT,
                capture_output=True,
                text=True,
            )
        if proc.returncode != 0:
            return ""
        try:
            lines = json.loads(proc.stdout.strip() or "[]")
            return "\n".join(str(x) for x in lines if str(x).strip())
        except Exception:
            return proc.stdout.strip()

    def _run_tesseract(self, image_path: Path) -> str:
        tesseract = shutil.which("tesseract")
        if not tesseract:
            return ""
        proc = subprocess.run(
            [tesseract, str(image_path), "stdout", "--psm", "6"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()
