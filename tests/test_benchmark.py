"""The benchmark table, and the peak-memory counter behind its VRAM column.

The bug these tests guard: ``torch.cuda.max_memory_allocated`` is a high-water
mark that never falls on its own, so a benchmark that reads it per model without
resetting first reports the second model's peak as the maximum over every model
before it.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import pytest

from src import benchmark


def fake_torch(events: list[str], peak_mb: float = 1024.0) -> types.SimpleNamespace:
    """A stand-in ``torch`` whose CUDA calls are appended to ``events``."""

    def reset() -> None:
        events.append("reset")

    def empty_cache() -> None:
        events.append("empty_cache")

    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            reset_peak_memory_stats=reset,
            max_memory_allocated=lambda: peak_mb * 1e6,
            empty_cache=empty_cache,
        )
    )


def test_peak_vram_is_absent_on_the_cpu() -> None:
    assert benchmark._peak_vram_mb("cpu") is None


def test_reset_does_nothing_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))
    benchmark._reset_peak_vram("cpu")
    assert events == []


def test_reset_clears_the_counter_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))
    benchmark._reset_peak_vram("cuda:0")
    assert events == ["reset"]


def test_every_model_starts_from_a_clean_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))
    monkeypatch.setattr(benchmark, "_load_model", lambda weights: events.append("load") or object())
    monkeypatch.setattr(benchmark, "_model_size", lambda model, imgsz: (1, 1.0))
    monkeypatch.setattr(benchmark, "_time_once", lambda *args, **kwargs: 1.0)

    spec = types.SimpleNamespace(name="yolo26s", role="primary", weights="yolo26s.pt")
    settings = types.SimpleNamespace(warmup=1, repeats=1)
    images: list[Any] = [object(), object()]
    cfg = types.SimpleNamespace(baseline=types.SimpleNamespace(imgsz=640))
    logger = logging.getLogger("test-benchmark")

    rows = [
        benchmark._measure_model(spec, "cuda:0", images, cfg, settings, logger)
        for _ in range(2)
    ]

    assert [row["status"] for row in rows] == ["ok", "ok"]
    assert events.count("reset") == 2, "every model must reset the counter before it is measured"
    assert events.index("reset") < events.index("load"), "reset before the weights are loaded"
    assert events.count("load") == 2


def test_a_model_that_fails_is_recorded_rather_than_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(events))

    def explode(weights: str) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(benchmark, "_load_model", explode)

    spec = types.SimpleNamespace(name="yolo11s", role="reference", weights="yolo11s.pt")
    settings = types.SimpleNamespace(warmup=0, repeats=1)
    cfg = types.SimpleNamespace(baseline=types.SimpleNamespace(imgsz=640))

    row = benchmark._measure_model(
        spec, "cuda:0", [object()], cfg, settings, logging.getLogger("test-benchmark")
    )

    assert row["status"].startswith("failed: CUDA out of memory")
    assert "Lower the input size" in row["status"]
    assert events.count("reset") == 1


def test_the_markdown_goes_through_the_atomic_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """benchmark.md names the hardware, and it was the one file written in place.

    Its csv and json went through the atomic helpers and the markdown between them was a
    plain ``Path.write_text``, so a run killed mid-write left a truncated table that a reader
    copies into a document. Nothing pinned the fix: putting ``path.write_text`` back left the
    suite green. This drives the real call site and asserts the atomic writer is the one that
    wrote the file, so a plain write turns it red.
    """
    from pathlib import Path

    import numpy as np
    from PIL import Image

    image = tmp_path / "frame.png"
    Image.fromarray(np.full((32, 32, 3), 90, dtype=np.uint8)).save(image)

    monkeypatch.setattr(benchmark, "_load_model", lambda weights: object())
    monkeypatch.setattr(benchmark, "_model_size", lambda model, imgsz: (1, 1.0))
    monkeypatch.setattr(benchmark, "_time_once", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(benchmark, "plot_latency_benchmark", lambda *args, **kwargs: None)

    written: dict[str, str] = {}
    real_write_text = benchmark.write_text

    def recording(path, text, *args, **kwargs):
        written[Path(path).name] = text
        return real_write_text(path, text, *args, **kwargs)

    monkeypatch.setattr(benchmark, "write_text", recording)

    spec = types.SimpleNamespace(name="yolo26s", role="primary", weights="yolo26s.pt")
    cfg = types.SimpleNamespace(
        baseline=types.SimpleNamespace(imgsz=640, models=[spec]),
        benchmark=types.SimpleNamespace(devices=["cpu"], warmup=0, repeats=1, images=1),
    )
    run_dir = tmp_path / "run"

    benchmark.benchmark_models(
        cfg, logging.getLogger("test-benchmark"), run_dir, images=[image]
    )

    assert "benchmark.md" in written, (
        "the markdown was not written through the atomic writer: a crash mid-write leaves a "
        "truncated table where the hardware is named"
    )
    assert (run_dir / "benchmark.md").read_text(encoding="utf-8") == written["benchmark.md"]
