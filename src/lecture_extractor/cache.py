"""Checkpointing, atomic JSON caching, and retry helpers."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar
T = TypeVar("T")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class StageCache:
    """Manages per-video intermediate files and stage completion checkpoints."""

    def __init__(
        self,
        output_dir: Path,
        source_video: Path,
        resume: bool = True,
        reset: bool = False,
    ) -> None:
        self.output_dir = output_dir
        self.cache_dir = output_dir / ".cache"
        self.candidates_dir = self.cache_dir / "candidates"
        self.state_path = self.cache_dir / "state.json"
        self.source_video = source_video
        self.resume = resume
        self._thread_lock = threading.Lock()
        self._lock_path = self.cache_dir / ".state.lock"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)

        self.state = self._load_or_init_state(reset=reset)

    @contextmanager
    def _state_lock(self) -> Iterator[None]:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
    def _video_fingerprint(self) -> dict[str, Any]:
        stat = self.source_video.stat()
        return {
            "path": str(self.source_video.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    def _load_or_init_state(self, reset: bool = False) -> dict[str, Any]:
        fp = self._video_fingerprint()
        with self._state_lock():
            if not reset and self.state_path.exists():
                try:
                    loaded = read_json(self.state_path)
                    if loaded.get("video") == fp:
                        return loaded
                except Exception:
                    pass
            state = {
                "video": fp,
                "completed_stages": {},
                "timings": {},
            }
            atomic_write_json(self.state_path, state)
            return state

    def is_stage_done(self, stage: str, required_paths: list[Path] | None = None) -> bool:
        if not self.resume:
            return False
        with self._state_lock():
            if self.state_path.exists():
                try:
                    loaded = read_json(self.state_path)
                    if loaded.get("video") == self.state.get("video"):
                        self.state = loaded
                except Exception:
                    pass
            if not self.state.get("completed_stages", {}).get(stage):
                return False
            if required_paths:
                return all(p.exists() for p in required_paths)
            return True

    def mark_stage_done(self, stage: str, elapsed_sec: float) -> None:
        with self._state_lock():
            if self.state_path.exists():
                try:
                    loaded = read_json(self.state_path)
                    if loaded.get("video") == self.state.get("video"):
                        self.state = loaded
                except Exception:
                    pass
            self.state.setdefault("completed_stages", {})[stage] = True
            self.state.setdefault("timings", {})[stage] = round(elapsed_sec, 4)
            atomic_write_json(self.state_path, self.state)

    def get_timing(self, stage: str) -> float:
        with self._state_lock():
            if self.state_path.exists():
                try:
                    loaded = read_json(self.state_path)
                    if loaded.get("video") == self.state.get("video"):
                        self.state = loaded
                except Exception:
                    pass
            return float(self.state.get("timings", {}).get(stage, 0.0))

def retry_call(
    fn: Callable[[], T],
    max_retries: int = 3,
    delay_seconds: float = 2.0,
    stage_name: str = "operation",
    on_retry: Callable[[int, Exception], None] | None = None,
) -> T:
    last_exc: Exception | None = None
    attempts = max(1, max_retries)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                break
            if on_retry is not None:
                on_retry(attempt, exc)
            time.sleep(delay_seconds * attempt)
    assert last_exc is not None
    raise RuntimeError(f"{stage_name} failed after {attempts} attempts: {last_exc}") from last_exc
