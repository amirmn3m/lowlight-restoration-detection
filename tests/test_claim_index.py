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


def _variant():
    """One Stage 1 variant with a per-class row and a populated brightness stratum."""
    from src.evaluate import ClassResult, VariantResult

    entry = ClassResult(
        exdark_class="dog",
        coco_class="dog",
        coco_id=18,
        instances=4,
        ap50=0.2345,
        ap50_95=0.1234,
        ap50_low=0.2000,
        ap50_high=0.2700,
        ap50_95_low=0.1000,
        ap50_95_high=0.1400,
        precision=0.5000,
        precision_low=0.4000,
        precision_high=0.6000,
        recall=0.5000,
        recall_low=0.4000,
        recall_high=0.6000,
    )
    return VariantResult(
        model="yolo26s",
        role="primary",
        weights="yolo26s.pt",
        preprocessing="none",
        parameters=11100000,
        gflops=28.4,
        images=2,
        instances=4,
        map50=0.2345,
        map50_95=0.1234,
        map50_low=0.2000,
        map50_high=0.2700,
        map50_95_low=0.1000,
        map50_95_high=0.1400,
        classes=[entry],
        strata={
            "brightness": [
                {
                    "bin": "dark",
                    "lower": 0.0,
                    "upper": 0.1,
                    "objects": 2,
                    "map50": 0.1987,
                    "map50_low": 0.1500,
                    "map50_high": 0.2400,
                    "resamples": 10,
                    "empty_resamples": 0,
                }
            ],
            "size": [],
        },
        speed={"inference": 11.5},
    )


def _stage1_run(tmp_path: Path) -> Path:
    """A Stage 1 run directory: results.json and the summary.md the real renderer writes."""
    from src.config import load_config
    from src.evaluate import _markdown_summary

    variant = _variant()
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    run_dir = tmp_path / "20260101-000000_stage1"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(
        json.dumps({"models": [variant.as_dict()]}), encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(
        _markdown_summary(
            [variant],
            config,
            {"dog": 4},
            {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
        ),
        encoding="utf-8",
    )
    return run_dir


def test_every_number_in_the_stage1_report_resolves_to_a_field(tmp_path: Path) -> None:
    """The baseline every restoration delta is subtracted from has to be traceable too.

    The report has three kinds of table and each names its source row differently - model and
    preprocessing, class, and bin with one column per variant - so this also holds the
    renderer to writing the stratum rows it computes rather than raising on them.
    """
    module = _index_script()
    run_dir = _stage1_run(tmp_path)

    claims = module.stage1_claims(run_dir)

    assert claims, "the report has numbers in it"
    unmatched = [claim for claim in claims if claim["status"] == "unmatched"]
    assert unmatched == [], unmatched
    sections = {claim["section"] for claim in claims}
    assert {"Overall", "yolo26s on none", "By image brightness - yolo26s"} <= sections

    # The per-class AP came from the class row, and the stratum number from the bin row. The
    # fixture's ap50 is 0.2345, which the report rounds half-up to 0.235 - the digit a reader of
    # the stored value would round to, and the one the archived summary prints for its own
    # boundary cell.
    per_class = [
        claim
        for claim in claims
        if claim["column"] == "AP@0.5" and claim["token"] == "0.235"
    ]
    assert per_class and per_class[0]["key_paths"] == "ap50"
    stratum = [claim for claim in claims if claim["column"] == "none mAP@0.5"]
    assert stratum and stratum[0]["key_paths"] == "none"


def test_every_number_in_the_stage2_report_resolves_to_a_field(tmp_path: Path) -> None:
    """Three columns that can print the same number, each from its own block of the artifact."""
    module = _index_script()
    run_dir = tmp_path / "20260101-000000_stage2-ae"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "family": "ae",
                "seed": 0,
                "primary": {"psnr": 12.8840, "ssim": 0.4627, "lpips": None},
                "best_by_validation": {"psnr": 12.8840, "ssim": 0.4627, "lpips": None},
                "input_baseline": {"psnr": 9.8013, "ssim": 0.1337, "lpips": None},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.md").write_text(
        "| number | primary: last epoch | secondary: best by validation (epoch 1) | "
        "dark frame, no restoration |\n"
        "| --- | --- | --- | --- |\n"
        "| PSNR (dB) | 12.884 | 12.884 | 9.801 |\n",
        encoding="utf-8",
    )

    claims = module.stage2_claims(run_dir)

    assert [claim["status"] for claim in claims] == ["matched"] * 3
    assert [claim["key_paths"] for claim in claims] == [
        "primary: last epoch",
        "secondary: best by validation",
        "dark frame, no restoration",
    ]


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


def test_a_half_way_value_matches_the_digit_either_side_rounds_to() -> None:
    """The checker must not accuse a report of a number it printed correctly.

    Three cells of the archived 12 December summary sit on .5 boundaries: the stored 0.63655
    prints as 0.6365, 0.4925 as 0.492, 0.4215 as 0.421 - one side rounding down, the other up.
    A matcher that rounds the value first disagrees with one of them whichever rule it uses, and
    the archived run came back with three false alarms. Compared with a half-unit tolerance the
    stored value is the printed number, which is the property a reader applies.
    """
    module = _index_script()

    for token, value in (("0.6365", 0.63655), ("0.492", 0.4925), ("0.421", 0.4215),
                         ("0.630", 0.6295), ("0.672", 0.6715), ("1", 1.0)):
        assert module.token_matches(token, value), f"{value} should print as {token}"

    # And a number the artifact does not hold is still refused, on both sides of a boundary.
    assert not module.token_matches("0.7777", 0.0)
    assert not module.token_matches("0.638", 0.63655)
    assert not module.token_matches("0.630", 0.63655)


def test_the_archived_stage1_report_indexes_with_no_unmatched_claims(tmp_path: Path) -> None:
    """The whole report, end to end: every printed number resolves against results.json."""
    module = _index_script()
    archive = Path(__file__).resolve().parents[1] / "archive" / "stage1-2026-12-12" / "20261212-113742_baseline"
    claims = module.stage1_claims(archive)
    unmatched = [claim for claim in claims if claim["status"] == "unmatched"]
    assert len(claims) == 1032
    assert unmatched == [], unmatched


def test_a_swapped_pair_of_columns_is_reported_as_a_mismatch(tmp_path: Path) -> None:
    """The row still holds both numbers; each is now under the column that names the other field.

    A row-wide match saw 0.1980 in a row whose map50_95 is 0.1980 and called it matched, so two
    columns of the paper's headline table could be exchanged and the index reported nothing. The
    number has to sit in the field its own column names.
    """
    module = _index_script()

    def swap(text: str) -> str:
        # The first per-seed row prints 0.3050 under mAP@0.5 and 0.1980 under mAP@0.5:0.95.
        return text.replace(
            "| 0.3050 | 0.1980 |", "| 0.1980 | 0.3050 |", 1
        )

    claims = module.stage3_claims(_run_dir(tmp_path, edit=swap))

    statuses = [claim["status"] for claim in claims]
    assert "mismatch" in statuses, statuses
    mismatched = [claim for claim in claims if claim["status"] == "mismatch"]
    assert {claim["column"] for claim in mismatched} == {"mAP@0.5", "mAP@0.5:0.95"}
    assert {claim["token"] for claim in mismatched} == {"0.1980", "0.3050"}
    assert all(claim["key_paths"] == "" for claim in mismatched)
    # And nothing else moved: a swap is two findings, not a report of thirty.
    assert [claim for claim in claims if claim["status"] == "unmatched"] == []


def test_a_digit_that_only_matches_a_neighbouring_field_is_a_mismatch(tmp_path: Path) -> None:
    """``38.8`` edited to ``12.0`` matches the row's image count, which its column does not name."""
    module = _index_script()

    def edit(text: str) -> str:
        return text.replace("| 38.8 |", "| 12.0 |", 1)

    claims = module.stage3_claims(_run_dir(tmp_path, edit=edit))

    restore = [
        claim
        for claim in claims
        if claim["column"] == "restore ms/frame" and claim["token"] == "12.0"
    ]
    assert len(restore) == 1, [claim["token"] for claim in claims if claim["column"] == "restore ms/frame"]
    assert restore[0]["status"] == "mismatch", (
        "the value is in the row (it is the image count) but not in the field the column names"
    )
    assert [claim for claim in claims if claim["status"] == "unmatched"] == []


def test_the_half_ulp_tolerance_still_applies_inside_the_named_column(tmp_path: Path) -> None:
    """A stored value that prints as the cell is the number its column names, not a mismatch.

    The column check must not make the checker stricter about the printed digit: 0.30504 stored
    in map50 prints as 0.3050, and half a unit in the last place is the tolerance the report's
    own rounding needs.
    """
    module = _index_script()
    table = _table()
    table["rows"][0]["map50"] = 0.30504
    table["rows"][0]["map50_95"] = 0.19804

    claims = module.stage3_claims(_run_dir(tmp_path, table=table))

    cell = [
        claim
        for claim in claims
        if claim["column"] == "mAP@0.5" and claim["token"] == "0.3050"
    ]
    assert cell and cell[0]["status"] == "matched", cell
    assert cell[0]["key_paths"] == "map50"


def test_every_column_of_the_real_stage3_and_stage1_reports_names_a_field(tmp_path: Path) -> None:
    """A column nobody mapped is indexed by value alone, which is the hole this closed.

    The reports are rendered by their own renderers, so a new column cannot be added to a report
    and quietly fall back to the row-wide match.
    """
    module = _index_script()
    from src.config import load_config
    from src.evaluate import _markdown_summary

    stage3_text = table_markdown(_table())
    unmapped = [
        header
        for parsed in module.parse_tables(stage3_text)
        for header in parsed["header"]
        if module.column_fields(header) is None and any(character.isdigit() for character in header)
    ]
    assert unmapped == [], f"these stage3 columns print numbers and name no field: {unmapped}"

    variant = _variant()
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml",
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}", "device=cpu"],
    )
    stage1_text = _markdown_summary(
        [variant],
        config,
        {"dog": 4},
        {"iterations": 10, "confidence": 0.95, "seed": 1, "unit": "image"},
    )
    unmapped = [
        header
        for parsed in module.parse_tables(stage1_text)
        for header in parsed["header"]
        if module.column_fields(header) is None and any(character.isdigit() for character in header)
    ]
    assert unmapped == [], f"these stage1 columns print numbers and name no field: {unmapped}"


def test_the_summary_lists_a_mismatch_beside_every_unmatched_number() -> None:
    """Both are findings: a report that says a number the artifact holds elsewhere is wrong too."""
    module = _index_script()
    summary = module.summarise(
        [
            {"status": "matched", "report": "r.md", "line": 1, "row_key": "k", "column": "c", "token": "1"},
            {"status": "unmatched", "report": "r.md", "line": 2, "row_key": "k", "column": "c", "token": "2"},
            {"status": "mismatch", "report": "r.md", "line": 3, "row_key": "k", "column": "c", "token": "3"},
        ]
    )

    assert summary["by_status"] == {"matched": 1, "unmatched": 1, "mismatch": 1}
    assert [row["token"] for row in summary["unmatched"]] == ["2"]
    assert [row["token"] for row in summary["mismatch"]] == ["3"]
    assert summary["findings"] == 2


def test_every_column_of_the_stats_report_names_a_field() -> None:
    """The comparison table's header is written in one string; every measuring column maps.

    Read from the renderer's own header rather than from a copy of it, so a column added to the
    statistics report cannot slip past the column check by being absent from ``COLUMN_FIELDS``.
    """
    module = _index_script()
    source = (Path(__file__).resolve().parents[1] / "scripts" / "run_stats.py").read_text(
        encoding="utf-8"
    )
    header = next(
        line for line in source.splitlines() if '"| comparison | level (unit of analysis) | pairs' in line
    )
    cells = [cell.strip().strip('"') for cell in header.split("|")]
    cells = [cell for cell in cells if cell]
    text_columns = {"comparison", "level (unit of analysis)", "verdict"}
    unmapped = [
        cell for cell in cells if cell not in text_columns and module.column_fields(cell) is None
    ]
    assert unmapped == [], f"these stats columns name no field: {unmapped}"


def test_the_seed_column_resolves_to_the_per_seed_row_not_the_family_mean() -> None:
    """A family's mean row and the per-seed row under it name the same frame and explain the
    same cells, so on a published arm the two tie and the row that comes first in the artifact
    won by default. The mean row has no ``seed`` and no ``checkpoint_epoch``, so a printed seed
    and epoch of 0 matched only because a mean row holds other zeros, and the index accused two
    correct cells of being mismatches."""
    module = _index_script()
    header = [
        "detector",
        "frame",
        "seed",
        "epoch",
        "weights",
        "mAP@0.5",
        "mAP@0.5:0.95",
        "restore ms/frame",
        "frames changed",
    ]
    cells = [
        "yolo26s",
        "retinexformer",
        "0",
        "0",
        "published",
        "0.0000",
        "0.0000",
        "104.2",
        "2 of 2",
    ]
    family_mean = {
        "model": "yolo26s",
        "family": "retinexformer",
        "alpha": 1.0,
        "seeds": [0],
        "seeds_used": {"map50": [0], "map50_95": [0]},
        "map50": {"mean": 0.0, "std": None},
        "map50_95": {"mean": 0.0, "std": None},
        "restore_ms": {"mean": 104.2},
        "images": 2,
        "changed_frames": 2,
        "tiled_frames": 0,
        "subset": True,
        # Present but empty, which is what a run on a generated split records. An empty string
        # starts every cell, so this one field made the mean row name all four text cells.
        "split_fingerprint": "",
    }
    per_seed = {
        "model": "yolo26s",
        "family": "retinexformer",
        "seed": 0,
        "checkpoint_epoch": 0,
        "reported_weights": "published",
        "map50": 0.0,
        "map50_95": 0.0,
        "restore_ms": 104.2,
        "images": 2,
        "blend_changed_frames": 2,
    }

    chosen = module.pick_source_row(header, cells, [family_mean, per_seed])
    assert chosen is per_seed


def test_the_transfer_table_is_matched_to_the_row_it_prints_not_the_paired_test() -> None:
    """The image-level transfer table and the paired-test table print the same comparison
    text, so identity alone cannot pick the row: a transfer row must go to the row that holds
    the slope, the axis and the paired-image count, and a paired-test row to the row that
    holds the difference and its interval."""
    module = _index_script()
    transfer_header = [
        "detector",
        "comparison",
        "axis",
        "orientation",
        "images",
        "slope (per-image AP per unit of the axis)",
        "95% interval",
        "r",
    ]
    transfer_cells = [
        "yolo26s",
        "ae(seed=0) vs clahe(clip=2.0, tile=8)",
        "brisque",
        "higher-is-better",
        "0",
        "not reported",
        "-",
        "-",
    ]
    paired_test = {
        "label": "ae vs clahe",
        "level": "image",
        "detector": "yolo26s",
        "comparison": "ae vs clahe(clip=2.0, tile=8)",
        "mean_difference": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "p_value": 1.0,
    }
    transfer = {
        "label": "ae(seed=0) vs clahe(clip=2.0, tile=8)",
        "level": "image",
        "detector": "yolo26s",
        "comparison": "ae(seed=0) vs clahe(clip=2.0, tile=8)",
        "quality_axis": "brisque",
        "quality_direction": "higher-is-better",
        "slope": None,
        "interval": None,
        "r": None,
        "n": 0,
        "n_paired": 0,
    }

    chosen = module.pick_source_row(transfer_header, transfer_cells, [paired_test, transfer])
    assert chosen is transfer

    test_header = ["detector", "comparison", "difference", "95% interval", "p"]
    test_cells = ["yolo26s", "ae(seed=0) vs clahe(clip=2.0, tile=8)", "+0.0000", "[+0.0000, +0.0000]", "1.0000"]
    chosen = module.pick_source_row(test_header, test_cells, [transfer, paired_test])
    assert chosen is paired_test


def test_the_transfer_table_row_is_matched_to_an_image_level_candidate(tmp_path: Path) -> None:
    """The image-level transfer table is rendered from ``image_level``, and those rows have to
    be candidates: a transfer row shares its comparison text with a paired-test row, so with
    ``image_level`` missing every one of them was matched to a row that holds no axis and no
    paired-image count, and the images column read as a number nothing explained."""
    module = _index_script()
    run = tmp_path / "20260101-000000_stage4"
    run.mkdir()
    stats = {
        "comparisons": [
            {
                "comparison": "ae vs clahe",
                "mean_difference": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
            }
        ],
        "image_level": [
            {
                "comparison": "ae(seed=0) vs clahe",
                "quality_axis": "brisque",
                "quality_direction": "higher-is-better",
                "slope": None,
                "interval": None,
                "r": None,
                "n": 0,
                "n_paired": 3,
            }
        ],
        "transfer_coefficients": [],
        "correlations": [],
    }
    (run / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    (run / "stats.md").write_text(
        "| detector | comparison | axis | orientation | images | slope | 95% interval | r |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| yolo26s | ae(seed=0) vs clahe | brisque | higher-is-better | 3 | not reported | - | - |\n",
        encoding="utf-8",
    )

    claims = module.stats_claims(run)
    images = [claim for claim in claims if claim["column"] == "images"]
    assert images, claims
    assert images[0]["status"] == "matched", images
    assert images[0]["key_paths"] == "n_paired", images


def test_the_stage6_table_is_indexed_and_a_swapped_cell_is_a_mismatch(tmp_path: Path) -> None:
    """Protocol B's table is the newest numbers in the tree, and it had no mechanical check.

    ``stage6.json`` is written beside ``stage6_table.md`` from the same frame, so every printed
    cell has a row to match; a cell moved to the column next to it is a mismatch, which is the
    case a reader most needs to see.
    """
    from src.stage6 import table_markdown, table_records, table_rows, write_table_outputs

    module = _index_script()
    entries = [
        {
            "preprocessing": "none",
            "arm_kind": "control",
            "model": "yolo26s",
            "detector_seed": 0,
            "map50": 0.1000,
            "map50_95": 0.0500,
            "map50_ci": [0.0100, 0.2000],
            "map50_95_ci": [0.0100, 0.1000],
            "training": {"epochs_run": 10, "best_epoch": 8, "stopped_early": False},
        },
        {
            "preprocessing": "ae(seed=0)",
            "arm_kind": "restoration",
            "model": "yolo26s",
            "detector_seed": 0,
            "map50": 0.1400,
            "map50_95": 0.0700,
            "map50_ci": [0.0200, 0.3000],
            "map50_95_ci": [0.0200, 0.1200],
            "training": {"epochs_run": 10, "best_epoch": 9, "stopped_early": True},
        },
    ]
    run = tmp_path / "20260101-000000_stage6"
    run.mkdir()
    write_table_outputs(run, entries, [], notes=())
    (run / "stage6.json").write_text(
        json.dumps({"stage": "stage6", "table_rows": table_records(table_rows(entries))}),
        encoding="utf-8",
    )

    claims = module.stage6_claims(run)
    assert claims, "the table has numbers in it"
    assert [claim for claim in claims if claim["status"] != "matched"] == [], claims

    frame = table_rows(entries)
    swapped = frame.copy()
    swapped["map50"] = frame["map50_95"]
    swapped["map50_95"] = frame["map50"]
    (run / "stage6_table.md").write_text(table_markdown(swapped), encoding="utf-8")

    claims = module.stage6_claims(run)
    assert [claim for claim in claims if claim["status"] == "mismatch"], claims
