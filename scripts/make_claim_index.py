#!/usr/bin/env python
"""For every number a report states, the artifact, row and field it came from.

A report is a rendering: ``stage3_table.md`` and ``stats.md`` are generated from
``stage3.json`` and ``stats.json``, and a reader checking one number has had to find the row
in the JSON by hand, guess which field the column came from, and hope the two agreed. This
writes that mapping out, generated from the report and the artifact rather than maintained by
hand: one row per printed number, naming the source file, the row's key path and the field.

Nothing here recomputes a number. It reads a finished run directory, parses the tables out of
the rendered reports, finds the artifact row each report row names, and matches each printed
number against the fields of that row. A number that matches no field is reported as
``unmatched`` rather than skipped: that is the case a reader most needs to see, because it
means the report says something the artifacts do not, which is exactly what a hand edit or a
stale report produces.

A number that matches more than one field in its own row is reported as ``ambiguous`` with
every candidate key path, because picking one would be a guess. Ambiguity is normal for round
values like 0.0000; the key paths are there so a reader can see which one the column is.

A number is checked against the field its own column names, not against the row. Each column of
these reports prints one known field (``mAP@0.5`` prints ``map50``, ``restore ms/frame`` prints
``restore_ms``), and that mapping is declared in ``COLUMN_FIELDS``. A cell that prints a value
belonging to a *different* field of the same row - two columns swapped, or one digit edited into
a value a neighbouring field happens to hold - is reported as ``mismatch``, which a row-wide
match called a match.

Examples
--------
    python scripts/make_claim_index.py --run outputs/runs/<stamp>_stage3
    python scripts/make_claim_index.py --run outputs/runs/<stamp>_stage4
    python scripts/make_claim_index.py --runs-root outputs/runs   # every report it can read
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.logging_utils import read_json_or_none, write_frame_csv, write_json  # noqa: E402

#: A number as a report prints it: an optional sign, digits, an optional fraction.
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")

#: A cell that is only numbers and the punctuation reports put around them.
NUMERIC_CELL = re.compile(r"[\s\d.,+\-\[\]()%×x/±~]+")


#: A bin label such as ``0.00-0.10``: two numbers joined by a dash, naming a range.
RANGE_LABEL = re.compile(r"\s*[-+]?\d+(?:\.\d+)?\s*[-–]\s*[-+]?\d+(?:\.\d+)?\s*")


def tokens_in(cell: str) -> list[str]:
    """The numbers a report cell states, ignoring numbers that are part of a name.

    ``yolo26s`` and ``clahe(clip=2.0, tile=8)`` are identifiers, not measurements: a claim is
    a number in a cell that holds nothing but numbers and their punctuation. Without this the
    index filled up with the 26 of every detector name.
    """
    if not NUMERIC_CELL.fullmatch(cell) or not any(character.isdigit() for character in cell):
        return []
    if RANGE_LABEL.fullmatch(cell):
        # A stratum's bin label names the range the row covers; it is not a measurement.
        return []
    return NUMBER.findall(cell)

#: Columns of the index, in the order they are written.
COLUMNS = (
    "report",
    "line",
    "section",
    "row_key",
    "column",
    "token",
    "artifact",
    "key_paths",
    "candidates",
    "status",
)


#: The field(s) each report column prints, by the column's own header in lower case.
#:
#: A column that prints an interval names both ends, because either end may hold the printed
#: number; a column whose cell prints two quantities names both (``frames changed`` prints the
#: changed count and the frame count). A header that is not here is matched the old way - by the
#: value alone, narrowed by the header's words - so an unmapped column is indexed rather than
#: dropped, and the tests hold the real renderers' headers to this map.
COLUMN_FIELDS: dict[str, tuple[str, ...]] = {
    # Stage 3: the headline table, the per-seed table and the alpha dose response.
    "map@0.5": ("map50", "map50_low", "map50_high"),
    "map@0.5:0.95": ("map50_95", "map50_95_low", "map50_95_high"),
    # The image-level transfer table prints its paired-image count under this header, and
    # the artifact records that count as ``n_paired``: the field the column prints is the
    # one named here, not the header a reader sees.
    "images": ("images", "n_paired"),
    # Stage 6: the protocol-B table, one row per arm and detector. A Stage 6 row names its
    # detector under both ``detector`` and ``model`` so the header means the same thing in
    # this table as in the Stage 3 and Stage 4 ones.
    "arm": ("arm",),
    "kind": ("kind",),
    "detector": ("detector", "model"),
    "epochs": ("epochs",),
    "best epoch": ("best_epoch",),
    "delta vs none": ("delta_map50_95",),
    "seed ids": ("seeds",),
    "seed": ("seed",),
    "epoch": ("checkpoint_epoch",),
    "weights": ("reported_weights",),
    "restore ms/frame": ("restore_ms",),
    "frames changed": ("blend_changed_frames", "images"),
    "alpha": ("alpha",),
    # Stage 1: the overall table and the per-class tables.
    "params": ("parameters",),
    "gflops": ("gflops",),
    "ms/img": ("speed.inference",),
    "instances": ("instances",),
    "precision": ("precision", "precision_low", "precision_high"),
    "recall": ("recall", "recall_low", "recall_high"),
    "ap@0.5": ("ap50", "ap50_low", "ap50_high"),
    "ap@0.5:0.95": ("ap50_95", "ap50_95_low", "ap50_95_high"),
    "objects": ("objects",),
    # Stage 4: the comparison tables.
    "pairs": ("n",),
    "used": ("effective_n",),
    "difference": ("mean_difference",),
    "95% interval": ("ci_low", "ci_high", "map50_95_ci"),
    "p (descriptive only)": ("p_value",),
    "rank-biserial [95%]": ("rank_biserial", "rank_biserial_low", "rank_biserial_high"),
    "cohen's dz [95%]": ("cohens_dz", "cohens_dz_low", "cohens_dz_high"),
    # Stage 2: the candidate row is built per metric and keyed by the column label itself, so
    # the column's own label is the key path its numbers sit under.
    "primary: last epoch": ("primary: last epoch",),
    "secondary: best by validation": ("secondary: best by validation",),
    "dark frame, no restoration": ("dark frame, no restoration",),
}

#: A stratum table has one column per preprocessing variant, each named ``<variant> mAP@0.5``,
#: so the variant cannot be listed above: the candidate row for a bin holds one field per
#: variant, named after the variant. The column therefore names the variant, which is the part
#: of the header before the metric, and the longer metric is tried first so ``mAP@0.5:0.95`` is
#: not read as ``mAP@0.5``.
STRATUM_SUFFIXES: tuple[str, ...] = (" map@0.5:0.95", " map@0.5")


def column_fields(column: str) -> tuple[str, ...] | None:
    """The artifact field(s) one report column prints, or ``None`` when it names none."""
    key = " ".join(column.lower().split())
    if key in COLUMN_FIELDS:
        return COLUMN_FIELDS[key]
    for suffix in STRATUM_SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix):
            return (key[: -len(suffix)].strip(),)
    return None


def names_field(key_path: str, fields: Iterable[str]) -> bool:
    """Whether a flattened key path is one of ``fields``, or sits inside one.

    ``seeds`` names ``seeds[0]``, and ``speed.inference`` names itself: a column that prints a
    list or a nested value names the whole of it.
    """
    return any(
        key_path == field or key_path.startswith(f"{field}.") or key_path.startswith(f"{field}[")
        for field in fields
    )


def parse_tables(text: str) -> list[dict[str, Any]]:
    """Every markdown table in a report, with the heading above it and each row's line number.

    Returns:
        ``[{"section", "header", "rows": [(line, cells), ...]}]`` in report order.
    """
    tables: list[dict[str, Any]] = []
    section: str | None = None
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []

    def close() -> None:
        nonlocal header, rows
        if header is not None and rows:
            tables.append({"section": section, "header": header, "rows": rows})
        header, rows = None, []

    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            close()
            section = stripped.lstrip("#").strip()
            continue
        if stripped.startswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if header is None:
                header = cells
            elif all(set(cell) <= set("-: ") for cell in cells):
                continue
            else:
                rows.append((number, cells))
            continue
        close()
    close()
    return tables


def flatten(value: Any, prefix: str = "") -> Iterator[tuple[str, float]]:
    """Every number in an artifact row, with the key path that holds it."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from flatten(item, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            yield from flatten(item, f"{prefix}[{position}]")
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        yield prefix, float(value)


def token_matches(token: str, value: float) -> bool:
    """Whether a field, printed at the token's precision, is that token.

    Compared with a half-unit tolerance instead of rounding the value first. Rounding is where
    this went wrong twice: the report's digit and the checker's digit are produced by different
    code at a .5 boundary (0.63655 prints as 0.6365 and rounds to 0.6366), so a checker that
    rounds can accuse a correct report. A stored value whose printed form at this precision is
    the token is within half a unit of it, whichever way either side rounds - that is the
    property to test, and it is also the property a reader applies.
    """
    decimals = len(token.split(".")[1]) if "." in token else 0
    try:
        wanted = float(token)
    except ValueError:  # pragma: no cover - the regex only yields numbers
        return False
    return abs(float(value) - wanted) <= 10 ** (-decimals) / 2 + 1e-12


def source_row_key(columns: list[str], cells: list[str]) -> str:
    """The report row's identity: the short text cells that name it.

    Long cells are prose - a verdict, a "no interval" note - and including them made a key a
    paragraph long that named nothing extra, so a cell has to be short to be part of the key.
    """
    # A seed or an epoch is a number and still names the row, so those two columns keep theirs.
    identity = {"seed", "seeds", "seed ids", "epoch"}
    parts = [
        f"{column}={cell}"
        for column, cell in zip(columns, cells)
        if cell
        and len(cell) <= 48
        and cell not in {"-", "n/a"}
        and (not NUMBER.fullmatch(cell) or column.strip().lower() in identity)
    ]
    return " | ".join(parts)


def claims_for_table(
    report: str,
    table: dict[str, Any],
    artifact: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One claim per printed number in one report table.

    Args:
        report: The report file the table is in.
        table: One entry from :func:`parse_tables`.
        artifact: The file the numbers come from, for the reader.
        candidates: The artifact's rows, each flattened once; the table's row is matched to
            one of them by the fields in :func:`row_matches`, then its numbers are matched
            inside that row only, which is what keeps a 0.0000 from matching everywhere.

    Returns:
        Claim rows, one per number token per cell.
    """
    header = table["header"]
    claims: list[dict[str, Any]] = []
    for line, cells in table["rows"]:
        row_key = source_row_key(header, cells)
        matched = pick_source_row(header, cells, candidates)
        if matched is None:
            for column, cell in zip(header, cells):
                for token in tokens_in(cell):
                    claims.append(
                        claim(report, line, table["section"], row_key, column, token, artifact, [], "unmatched")
                    )
            continue
        leaves = list(flatten(matched))
        for column, cell in zip(header, cells):
            named = column_fields(column)
            for token in tokens_in(cell):
                hits, status = resolve(column, token, leaves, named)
                claims.append(
                    claim(report, line, table["section"], row_key, column, token, artifact, hits, status)
                )
    return claims


def resolve(
    column: str,
    token: str,
    leaves: list[tuple[str, float]],
    named: tuple[str, ...] | None,
) -> tuple[list[str], str]:
    """Where one printed number came from, and whether that is where its column points.

    Args:
        column: The column header.
        token: The number as printed.
        leaves: Every ``(key path, value)`` of the artifact row this report row names.
        named: The fields the column names, or ``None`` when the header names none.

    Returns:
        The candidate key paths and the status. With a named column the number must sit in one
        of that column's own fields: a number that only matches another field of the same row
        is a ``mismatch``, which is the case a row-wide match could not see.
    """
    matching = [key for key, value in leaves if token_matches(token, value)]
    if named is None:
        hits = narrow(column, matching)
        return hits, ("unmatched" if not hits else ("ambiguous" if len(hits) > 1 else "matched"))
    hits = [key for key in matching if names_field(key, named)]
    if len(hits) == 1:
        return hits, "matched"
    if len(hits) > 1:
        return hits, "ambiguous"
    return [], ("mismatch" if matching else "unmatched")


def narrow(column: str, hits: list[str]) -> list[str]:
    """The candidate fields whose own name appears in the column header, when any do.

    A row of a comparison table holds half a dozen fields that are all 0.0000, so the printed
    number alone cannot say which one a column is. The header usually can: ``difference``
    names ``mean_difference``, ``rank-biserial`` names ``rank_biserial``. When no candidate
    name appears in the header, every candidate is kept and the claim is reported ambiguous
    rather than guessed.
    """
    if len(hits) <= 1:
        return hits
    words = [word for word in re.split(r"[^a-z0-9]+", column.lower()) if word]
    scored = [(sum(1 for word in words if word in hit.lower()), hit) for hit in hits]
    best = max(score for score, _ in scored)
    if not best:
        return hits
    # The field that matches the most words of the header wins: ``secondary: best by
    # validation`` names its own field four times over, while the primary column shares only
    # the word "epoch" with it.
    return [hit for score, hit in scored if score == best]


def claim(
    report: str,
    line: int,
    section: str | None,
    row_key: str,
    column: str,
    token: str,
    artifact: str,
    hits: list[str],
    status: str,
) -> dict[str, Any]:
    """One row of the index."""
    return {
        "report": report,
        "line": line,
        "section": section or "",
        "row_key": row_key,
        "column": column,
        "token": token,
        "artifact": artifact,
        "key_paths": "; ".join(hits[:6]),
        "candidates": len(hits),
        "status": status,
    }


def pick_source_row(
    header: list[str], cells: list[str], candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The artifact row a report row names, by matching its identifying cells.

    A cell identifies a row when it equals the text of a field, or is the start of it: the
    Stage 4 report prints ``headline (seed: the training run)`` where the artifact says
    ``headline``, so a prefix match is the honest comparison.
    """
    texts = {column: cell for column, cell in zip(header, cells) if cell}
    best: tuple[tuple[int, int, int], dict[str, Any]] | None = None
    for row in candidates:
        named = 0
        for column, cell in texts.items():
            if NUMBER.fullmatch(cell) or cell in {"-", "n/a"}:
                continue
            for value in row.values():
                # An empty string is in every cell: ``"published".startswith("")`` is true, so a
                # row carrying a field that is present but empty - ``split_fingerprint`` on a run
                # whose split file was generated rather than committed - named every text cell of
                # the report and tied with the row the cell actually came from.
                if isinstance(value, str) and value and (value == cell or cell.startswith(value)):
                    named += 1
                    break
        if not named:
            continue
        # Between two rows that name the same detector, frame and weights - a family mean and
        # the per-seed row under it - the one that also explains the printed numbers is the
        # row the report row came from. Without this the restore-time column fell through to
        # the mean, which has no such field, and read as a number nothing explains.
        leaves = [value for _, value in flatten(row)]
        explained = sum(
            1
            for cell in texts.values()
            for token in tokens_in(cell)
            if any(token_matches(token, value) for value in leaves)
        )
        # A family's mean row and the per-seed row under it name the same frame and explain
        # the same cells, so those two counts tie on a published arm and the row that comes
        # first in the artifact won by default. The tie has to go to the row that explains the
        # numbers under the columns that name a field: the mean row has no ``seed`` and no
        # ``checkpoint_epoch``, so a printed seed of 0 matched only because a mean row holds
        # other zeros, and the index accused two correct cells of being mismatches.
        score = (named_field_hits(header, cells, row), explained, named)
        if best is None or score > best[0]:
            best = (score, row)
    return best[1] if best else None


def named_field_hits(header: list[str], cells: list[str], row: dict[str, Any]) -> int:
    """How many printed numbers sit in a field their own column header names.

    The last tie-break in :func:`pick_source_row`: of two artifact rows that explain a report
    row equally well, the one whose fields are the ones the columns point at is the row the
    report row came from.
    """
    leaves = list(flatten(row))
    hits = 0
    for column, cell in zip(header, cells):
        named = column_fields(column)
        if named is None:
            continue
        for token in tokens_in(cell):
            if any(
                names_field(key, named) and token_matches(token, value) for key, value in leaves
            ):
                hits += 1
    return hits


def stage3_claims(run_dir: Path) -> list[dict[str, Any]]:
    """``stage3_table.md`` against ``stage3.json``: the headline and the per-seed tables."""
    table = read_json_or_none(run_dir / "stage3.json")
    report = run_dir / "stage3_table.md"
    if not isinstance(table, dict) or not report.is_file():
        return []
    text = report.read_text(encoding="utf-8")
    # Every row of the artifact, in one list: a report row names its source by detector, frame
    # and seed, and those three are unique across the baseline, family and per-seed rows.
    candidates = [
        *(table.get("baseline") or []),
        *(table.get("families") or []),
        *(table.get("rows") or []),
    ]
    claims: list[dict[str, Any]] = []
    for parsed in parse_tables(text):
        claims.extend(claims_for_table(report.name, parsed, "stage3.json", candidates))
    return claims


def stage6_claims(run_dir: Path) -> list[dict[str, Any]]:
    """``stage6_table.md`` against ``stage6.json``: one row per arm and detector."""
    table = read_json_or_none(run_dir / "stage6.json")
    report = run_dir / "stage6_table.md"
    if not isinstance(table, dict) or not report.is_file():
        return []
    candidates = [row for row in table.get("table_rows") or [] if isinstance(row, dict)]
    if not candidates:
        # A run written before the table rows were recorded in its own stage6.json: there is
        # nothing to match against, and calling every printed number unmatched would accuse a
        # report of saying something its artifact cannot be asked about.
        return []
    claims: list[dict[str, Any]] = []
    for parsed in parse_tables(report.read_text(encoding="utf-8")):
        claims.extend(claims_for_table(report.name, parsed, "stage6.json", candidates))
    return claims


def stats_claims(run_dir: Path) -> list[dict[str, Any]]:
    """``stats.md`` against ``stats.json``: every comparison row and its interval."""
    stats = read_json_or_none(run_dir / "stats.json")
    report = run_dir / "stats.md"
    if not isinstance(stats, dict) or not report.is_file():
        return []
    # The image-level transfer table is rendered from ``image_level``, and those rows were
    # missing from this list: a transfer row shares its comparison text with a paired-test row,
    # so every one of them was matched to a comparison row that holds no slope, no axis and no
    # paired-image count, and the images column read as a number nothing explained.
    candidates = [row for row in stats.get("image_level") or [] if isinstance(row, dict)]
    candidates += [row for row in stats.get("comparisons") or [] if isinstance(row, dict)]
    candidates += [row for row in stats.get("transfer_coefficients") or [] if isinstance(row, dict)]
    candidates += [row for row in stats.get("correlations") or [] if isinstance(row, dict)]
    claims: list[dict[str, Any]] = []
    for parsed in parse_tables(report.read_text(encoding="utf-8")):
        claims.extend(claims_for_table(report.name, parsed, "stats.json", candidates))
    return claims


def strata_candidates(variants: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """One candidate row per bin, holding every variant's number for that bin.

    A stratum table has one row per bin and one column per preprocessing variant, so the row
    it came from is not a single artifact row: it is the same bin in several of them. Merging
    them keeps the row scope - the bin - while leaving each column's number to be matched
    against its own variant, which the column header names.
    """
    by_bin: dict[str, dict[str, Any]] = {}
    for variant in variants:
        for row in (variant.get("strata") or {}).get(kind) or []:
            if not isinstance(row, dict) or "lower" not in row:
                continue
            key = f"{float(row['lower']):.2f}-{float(row['upper']):.2f}"
            entry = by_bin.setdefault(key, {"bin": key, "objects": row.get("objects")})
            entry[str(variant.get("preprocessing"))] = row.get("map50")
    return list(by_bin.values())


def stage1_claims(run_dir: Path) -> list[dict[str, Any]]:
    """``summary.md`` of a Stage 1 baseline run against its ``results.json``.

    Three kinds of table in that report, and each names its source row differently: the
    overall table by model and preprocessing, the per-class tables under a
    ``<model> on <preprocessing>`` heading by class, and the stratum tables by bin with one
    column per variant. The section heading is what says which of the three a table is.
    """
    results = read_json_or_none(run_dir / "results.json")
    report = run_dir / "summary.md"
    if not isinstance(results, dict) or not report.is_file():
        return []
    models = [item for item in results.get("models") or [] if isinstance(item, dict)]
    if not models:
        return []
    claims: list[dict[str, Any]] = []
    for parsed in parse_tables(report.read_text(encoding="utf-8")):
        section = parsed["section"] or ""
        candidates: list[dict[str, Any]] = []
        if section == "Overall":
            candidates = models
        elif section.startswith("By image brightness - "):
            model = section.split(" - ", 1)[1]
            candidates = strata_candidates(
                [item for item in models if item.get("model") == model], "brightness"
            )
        elif section.startswith("By relative object size - "):
            model = section.split(" - ", 1)[1]
            candidates = strata_candidates(
                [item for item in models if item.get("model") == model], "size"
            )
        elif " on " in section:
            model, _, preprocessing = section.partition(" on ")
            for item in models:
                if item.get("model") == model and item.get("preprocessing") == preprocessing:
                    candidates = [entry for entry in item.get("per_class") or [] if isinstance(entry, dict)]
                    break
        if not candidates:
            continue
        claims.extend(claims_for_table(report.name, parsed, "results.json", candidates))
    return claims


#: The Stage 2 report's three columns, and the field each of them holds.
STAGE2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("primary: last epoch", "primary"),
    ("secondary: best by validation", "best_by_validation"),
    ("dark frame, no restoration", "input_baseline"),
)

#: The report's rows, and the field each of them prints.
STAGE2_METRICS: tuple[tuple[str, str], ...] = (
    ("PSNR (dB)", "psnr"),
    ("SSIM", "ssim"),
    ("LPIPS", "lpips"),
)


def stage2_claims(run_dir: Path) -> list[dict[str, Any]]:
    """``summary.md`` of a Stage 2 training run against its ``results.json``.

    The report is one table with a row per metric and a column per set of weights, and the
    artifact holds the same numbers under three nested blocks, so the row a cell came from is
    the metric: the candidate is built per metric, with each column's field named by the
    column header, which is also what lets the matcher pick between three columns that can
    all print the same number.
    """
    results = read_json_or_none(run_dir / "results.json")
    report = run_dir / "summary.md"
    if not isinstance(results, dict) or not report.is_file():
        return []
    if not any(isinstance(results.get(block), dict) for _, block in STAGE2_COLUMNS):
        return []
    candidates: list[dict[str, Any]] = []
    for label, field in STAGE2_METRICS:
        row: dict[str, Any] = {"metric": label}
        for column, block in STAGE2_COLUMNS:
            block_value = results.get(block)
            if isinstance(block_value, dict):
                row[column] = block_value.get(field)
        candidates.append(row)
    claims: list[dict[str, Any]] = []
    for parsed in parse_tables(report.read_text(encoding="utf-8")):
        claims.extend(claims_for_table(report.name, parsed, "results.json", candidates))
    return claims


def results_claims(run_dir: Path) -> list[dict[str, Any]]:
    """A ``summary.md`` indexed against the ``results.json`` beside it, whichever stage wrote it.

    Both stages write a ``results.json`` and a ``summary.md`` with those names, so the shape of
    the artifact decides the reader: a Stage 1 run lists its variants under ``models``, a Stage
    2 run holds three metric blocks.
    """
    results = read_json_or_none(run_dir / "results.json")
    if not isinstance(results, dict):
        return []
    if results.get("models"):
        return stage1_claims(run_dir)
    if any(isinstance(results.get(block), dict) for _, block in STAGE2_COLUMNS):
        return stage2_claims(run_dir)
    return []


#: Which reader knows how to index which report. A run directory is tried with each in turn;
#: a run holds one of these artifacts, not several.
READERS: tuple[tuple[str, Callable[[Path], list[dict[str, Any]]]], ...] = (
    ("stage3.json", stage3_claims),
    ("stats.json", stats_claims),
    ("stage6.json", stage6_claims),
    ("results.json", results_claims),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.add_argument("--run", default=None, help="one run directory to index")
    parser.add_argument(
        "--runs-root",
        default=None,
        help="a runs directory: index every run under it that holds a report this can read",
    )
    return parser.parse_args(argv)


def index_run(run_dir: Path, logger: Any) -> list[dict[str, Any]]:
    """Every claim a run directory's reports make, or an empty list when it has none."""
    claims: list[dict[str, Any]] = []
    for artifact, reader in READERS:
        if not (run_dir / artifact).is_file():
            continue
        found = reader(run_dir)
        claims.extend(found)
        logger.info("%s: %d claim(s) indexed against %s", run_dir.name, len(found), artifact)
    return claims


def summarise(claims: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The counts a reader needs first, including every number the artifacts do not explain."""
    rows = list(claims)
    by_status: dict[str, int] = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    # Two statuses are findings and both are listed: a number no field explains, and a number
    # that sits in a field its own column does not name - the second is what a swap or a digit
    # edited into a neighbouring value looks like, and a row-wide match called it a match.
    findings = ("unmatched", "mismatch")
    return {
        "claims": len(rows),
        "by_status": by_status,
        "unmatched": [
            {key: row[key] for key in ("report", "line", "row_key", "column", "token")}
            for row in rows
            if row["status"] == "unmatched"
        ],
        "mismatch": [
            {key: row[key] for key in ("report", "line", "row_key", "column", "token")}
            for row in rows
            if row["status"] == "mismatch"
        ],
        "findings": sum(1 for row in rows if row["status"] in findings),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = read_config(args)
    context = start_run(cfg, "claim_index")
    logger = context.logger

    if args.run:
        targets = [Path(args.run)]
    else:
        runs_root = Path(args.runs_root) if args.runs_root else cfg.outputs.runs_root
        targets = sorted(path for path in Path(runs_root).iterdir() if path.is_dir())
    if not targets:
        logger.error("no run directories to index under %s", args.runs_root or cfg.outputs.runs_root)
        finish_run(context, {"error": "no runs"}, ok=False)
        return 2

    claims: list[dict[str, Any]] = []
    for run_dir in targets:
        claims.extend(index_run(run_dir, logger))
    if not claims:
        logger.error(
            "none of the %d run(s) holds a report this can index (stage3_table.md with "
            "stage3.json, or stats.md with stats.json), so there is nothing to write",
            len(targets),
        )
        finish_run(context, {"error": "no reports"}, ok=False)
        return 2

    frame = pd.DataFrame(claims, columns=list(COLUMNS))
    csv_path = write_frame_csv(frame, context.run_dir / "claims.csv")
    summary = {
        "runs": [str(path) for path in targets],
        **summarise(claims),
        "csv": str(csv_path),
    }
    write_json(context.run_dir / "claims.json", summary)
    logger.info(
        "claim index: %d claim(s), %d unmatched -> %s",
        summary["claims"],
        len(summary["unmatched"]),
        csv_path,
    )
    if summary["findings"]:
        # A number no artifact field explains, or one that sits in a field its column does not
        # name, is the finding this script exists to surface: said in the log as well as written
        # to claims.json, because a warning in a file nobody opens is not a finding.
        first = (summary["unmatched"] + summary["mismatch"])[0]
        logger.warning(
            "%d printed number(s) do not sit in the field their column names (%d match no field "
            "at all); see claims.json. The first is %s line %s, %s: %s",
            summary["findings"],
            len(summary["unmatched"]),
            first["report"],
            first["line"],
            first["column"],
            first["token"],
        )
    finish_run(context, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
