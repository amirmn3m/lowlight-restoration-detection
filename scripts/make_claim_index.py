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


def tokens_in(cell: str) -> list[str]:
    """The numbers a report cell states, ignoring numbers that are part of a name.

    ``yolo26s`` and ``clahe(clip=2.0, tile=8)`` are identifiers, not measurements: a claim is
    a number in a cell that holds nothing but numbers and their punctuation. Without this the
    index filled up with the 26 of every detector name.
    """
    if not NUMERIC_CELL.fullmatch(cell) or not any(character.isdigit() for character in cell):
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
    """Whether a field, printed at the token's precision, is that token."""
    decimals = len(token.split(".")[1]) if "." in token else 0
    try:
        wanted = float(token)
    except ValueError:  # pragma: no cover - the regex only yields numbers
        return False
    return abs(round(value, decimals) - wanted) < 10 ** (-decimals) / 2 + 1e-12


def source_row_key(columns: list[str], cells: list[str]) -> str:
    """The report row's identity: the short text cells that name it.

    Long cells are prose - a verdict, a "no interval" note - and including them made a key a
    paragraph long that named nothing extra, so a cell has to be short to be part of the key.
    """
    # A seed or an epoch is a number and still names the row, so identity columns keep theirs.
    identity = ("seed", "epoch", "id")
    parts = [
        f"{column}={cell}"
        for column, cell in zip(columns, cells)
        if cell
        and len(cell) <= 48
        and cell not in {"-", "n/a"}
        and (not NUMBER.fullmatch(cell) or any(word in column.lower() for word in identity))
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
            for token in tokens_in(cell):
                hits = narrow(column, [key for key, value in leaves if token_matches(token, value)])
                status = "unmatched" if not hits else ("ambiguous" if len(hits) > 1 else "matched")
                claims.append(
                    claim(report, line, table["section"], row_key, column, token, artifact, hits, status)
                )
    return claims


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
    kept = [hit for hit in hits if any(word in hit.lower() for word in words)]
    return kept or hits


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
    best: tuple[tuple[int, int], dict[str, Any]] | None = None
    for row in candidates:
        named = 0
        for column, cell in texts.items():
            if NUMBER.fullmatch(cell) or cell in {"-", "n/a"}:
                continue
            for value in row.values():
                if isinstance(value, str) and (value == cell or cell.startswith(value)):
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
        score = (named, explained)
        if best is None or score > best[0]:
            best = (score, row)
    return best[1] if best else None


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


def stats_claims(run_dir: Path) -> list[dict[str, Any]]:
    """``stats.md`` against ``stats.json``: every comparison row and its interval."""
    stats = read_json_or_none(run_dir / "stats.json")
    report = run_dir / "stats.md"
    if not isinstance(stats, dict) or not report.is_file():
        return []
    candidates = [row for row in stats.get("comparisons") or [] if isinstance(row, dict)]
    candidates += [row for row in stats.get("transfer_coefficients") or [] if isinstance(row, dict)]
    candidates += [row for row in stats.get("correlations") or [] if isinstance(row, dict)]
    claims: list[dict[str, Any]] = []
    for parsed in parse_tables(report.read_text(encoding="utf-8")):
        claims.extend(claims_for_table(report.name, parsed, "stats.json", candidates))
    return claims


#: Which reader knows how to index which report. A run directory is tried with each in turn;
#: a run holds one of these artifacts, not several.
READERS: tuple[tuple[str, Callable[[Path], list[dict[str, Any]]]], ...] = (
    ("stage3.json", stage3_claims),
    ("stats.json", stats_claims),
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
    return {
        "claims": len(rows),
        "by_status": by_status,
        "unmatched": [
            {key: row[key] for key in ("report", "line", "row_key", "column", "token")}
            for row in rows
            if row["status"] == "unmatched"
        ],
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
    if summary["unmatched"]:
        # A number in a report that no artifact field explains is the one finding this script
        # exists to surface, so it is said in the log and not only written to a file.
        logger.warning(
            "%d printed number(s) match no field of the artifact that backs their report; see "
            "claims.json. The first is %s line %s, %s: %s",
            len(summary["unmatched"]),
            summary["unmatched"][0]["report"],
            summary["unmatched"][0]["line"],
            summary["unmatched"][0]["column"],
            summary["unmatched"][0]["token"],
        )
    finish_run(context, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
