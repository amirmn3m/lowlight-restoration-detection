"""The claim index: every number a report states, traced back to the field that produced it.

The index exists so that "check one number" is cheap: a reader who sees 0.3120 in
``stage3_table.md`` should not have to find the row in ``stage3.json`` by hand and guess which
field the column came from. These tests use the real renderer - ``table_markdown`` - so the
report under test is the report the grid writes, not a hand-written imitation of it.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stage3 import table_markdown


def _index_script():
    """The script under test, imported by path so its argparse does not run."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_claim_index.py"
    spec = importlib.util.spec_from_file_location("make_claim_index", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table() -> dict:
    """A Stage 3 table with one baseline row, one family and two per-seed rows."""
    return {
        "models": ["yolo26s"],
        "baseline": [
            {
                "model": "yolo26s",
                "preprocessing": "none",
                "map50": 0.1234,
                "map50_low": 0.1000,
                "map50_high": 0.1456,
                "map50_95": 0.0612,
                "map50_95_low": 0.0500,
                "map50_95_high": 0.0723,
                "images": 12,
            }
        ],
        "families": [
            {
                "model": "yolo26s",
                "family": "ae",
                "alpha": 1.0,
                "seeds": [0, 1],
                "seeds_used": {"map50": [0, 1]},
                "map50": {"mean": 0.3120, "std": 0.0100},
                "map50_95": {"mean": 0.2010, "std": 0.0050},
                "images": 12,
            }
        ],
        "rows": [
            {
                "model": "yolo26s",
                "family": "ae",
                "preprocessing": "ae(seed=0)",
                "seed": 0,
                "checkpoint_epoch": 100,
                "reported_weights": "ema",
                "map50": 0.3050,
                "map50_95": 0.1980,
                "restore_ms": 38.79,
                "images": 12,
                "blend_changed_frames": 12,
            },
            {
                "model": "yolo26s",
                "family": "ae",
                "preprocessing": "ae(seed=1)",
                "seed": 1,
                "checkpoint_epoch": 100,
                "reported_weights": "ema",
                "map50": 0.3190,
                "map50_95": 0.2040,
                "restore_ms": 39.51,
                "images": 12,
                "blend_changed_frames": 12,
            },
        ],
    }


def _run_dir(tmp_path: Path, table: dict | None = None, edit=None) -> Path:
    """A run directory holding stage3.json and the report the real renderer writes for it."""
    table = table if table is not None else _table()
    run_dir = tmp_path / "20260101-000000_stage3"
    run_dir.mkdir()
    (run_dir / "stage3.json").write_text(json.dumps(table), encoding="utf-8")
    text = table_markdown(table)
    if edit is not None:
        text = edit(text)
    (run_dir / "stage3_table.md").write_text(text, encoding="utf-8")
    return run_dir


def test_every_number_in_the_stage3_report_resolves_to_a_field(tmp_path: Path) -> None:
    """The property that makes the index useful: no printed number is left unexplained."""
    module = _index_script()
    claims = module.stage3_claims(_run_dir(tmp_path))

    assert claims, "the report has numbers in it"
    unmatched = [claim for claim in claims if claim["status"] == "unmatched"]
    assert unmatched == [], unmatched
    assert {claim["artifact"] for claim in claims} == {"stage3.json"}


def test_the_restore_time_column_resolves_to_the_row_it_came_from(tmp_path: Path) -> None:
    """The column that a mean row cannot explain: it belongs to the per-seed row under it."""
    module = _index_script()
    claims = module.stage3_claims(_run_dir(tmp_path))

    restore = [
        claim
        for claim in claims
        if claim["column"] == "restore ms/frame" and claim["token"] == "38.8"
    ]
    assert len(restore) == 1
    assert restore[0]["status"] == "matched"
    assert restore[0]["key_paths"] == "restore_ms"
    assert "seed=0" in restore[0]["row_key"]


def test_a_hand_edited_number_is_reported_rather_than_passed_over(tmp_path: Path) -> None:
    """A report that says something the artifacts do not is the case worth catching."""
    module = _index_script()

    def edit(text: str) -> str:
        return text.replace("| 0.3050 |", "| 0.9999 |", 1)

    claims = module.stage3_claims(_run_dir(tmp_path, edit=edit))

    unmatched = [claim for claim in claims if claim["status"] == "unmatched"]
    assert [claim["token"] for claim in unmatched] == ["0.9999"]
    assert unmatched[0]["column"] == "mAP@0.5"
    assert "seed=0" in unmatched[0]["row_key"]


def test_a_number_inside_a_name_is_not_a_claim() -> None:
    """``yolo26s`` and ``clahe(clip=2.0, tile=8)`` name things; they do not state numbers."""
    module = _index_script()

    assert module.tokens_in("yolo26s") == []
    assert module.tokens_in("clahe(clip=2.0, tile=8)") == []
    assert module.tokens_in("0.3120 ± 0.0100") == ["0.3120", "0.0100"]
    assert module.tokens_in("+0.0000") == ["+0.0000"]
    assert module.tokens_in("[0.1000, 0.1456]") == ["0.1000", "0.1456"]
    assert module.tokens_in("-") == []


def test_the_column_header_picks_between_fields_that_print_the_same(tmp_path: Path) -> None:
    """Half a comparison row is 0.0000; the header is what says which field it is."""
    module = _index_script()
    claims = module.claims_for_table(
        "stats.md",
        {
            "section": "yolo26s mAP@0.5",
            "header": ["comparison", "level", "difference", "95% interval"],
            "rows": [(9, ["ae vs none", "headline", "+0.0000", "[+0.0000, +0.0000]"])],
        },
        "stats.json",
        [
            {
                "comparison": "ae vs none",
                "level": "headline",
                "mean_difference": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
            }
        ],
    )

    difference = next(claim for claim in claims if claim["column"] == "difference")
    assert difference["status"] == "matched"
    assert difference["key_paths"] == "mean_difference"
    # Both ends of the interval print the same number, so both are named rather than one.
    interval = [claim for claim in claims if claim["column"] == "95% interval"]
    assert {claim["status"] for claim in interval} == {"ambiguous"}
    assert all("ci_low" in claim["key_paths"] and "ci_high" in claim["key_paths"] for claim in interval)


def test_the_index_refuses_a_run_with_no_report_it_can_read(tmp_path: Path, monkeypatch) -> None:
    """An empty index would look like a report with no numbers rather than the wrong run."""
    module = _index_script()
    from src.config import load_config

    run_dir = tmp_path / "20260101-000000_stage3"
    run_dir.mkdir()
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    monkeypatch.setattr(module, "read_config", lambda args: config)

    assert module.main(["--run", str(run_dir)]) == 2
    assert list((tmp_path / "outputs").rglob("claims.csv")) == []
