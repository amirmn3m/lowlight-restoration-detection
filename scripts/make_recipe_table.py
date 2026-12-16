#!/usr/bin/env python
"""The recipe, as each run recorded it: one column per run, one row per setting.

A paper reports its training recipe - the optimiser, the schedule, the epochs, the
augmentation, the losses, the seeds - and a reader checks it against the code. This
repository holds that recipe in three places and none of them is a table: the stage
YAML files, the resolved ``config.yaml`` every run copies into its own directory, and
the prose in ``README.md``. The YAML files are what a run *will* use; only the copy in
the run directory is what it *did* use, because ``--override`` values and a later edit
to the file both move one without the other.

So this script reads the runs, not the files, and prints one column per run. Two runs
of the same stage that disagree on a setting are then visible as a row that differs,
which is the check a reviewer makes and the one a table of the current file cannot
answer.

What it reads
    ``<run>/config.yaml``: the merged, resolved configuration ``src.cli.start_run``
    wrote into the run directory. Machine-specific blocks are left out and the report
    says so: ``paths`` and ``outputs`` describe the machine, and ``logging`` describes
    the console. Everything else is part of the recipe.

What it will not do
    * It does not read a stage YAML file and call it the recipe unless you ask for a
      planned table with ``--planned``, which labels its single column as planned and
      not measured. A recipe table with no run behind it is a plan.
    * It does not fill a missing setting with the dataclass default. A run whose
      config does not hold a setting prints an empty cell, and the report lists it,
      because the default is what the code would do and not what that run did.
    * It does not compare runs of different stages in one table. A Stage 1 run has no
      ``stage2`` block at all, and a row that is empty for half the columns is not a
      comparison.

Examples:
    python scripts/make_recipe_table.py
    python scripts/make_recipe_table.py --stage stage2 --runs-root "/content/drive/My Drive/<results>"
    python scripts/make_recipe_table.py --stage stage3
    python scripts/make_recipe_table.py --planned
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli import add_config_arguments, finish_run, read_config, start_run  # noqa: E402
from src.config import ConfigError, load_config  # noqa: E402
from src.logging_utils import write_csv_table, write_json, write_text  # noqa: E402

#: Blocks that describe the machine rather than the recipe. ``paths`` and ``outputs`` are
#: where the data and the runs live, and ``logging`` is where the console goes; a reader
#: comparing two runs would learn where they were run and nothing about what they did.
EXCLUDED_BLOCKS: tuple[str, ...] = ("paths", "outputs", "logging")

#: The column name of the setting in every table this script writes.
SETTING = "setting"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.set_defaults(config=Path("configs/stage2_strong_stable.yaml"))
    parser.add_argument(
        "--stage",
        default="stage2",
        help=(
            "stage whose runs are tabulated, matched against the run directory name "
            "'<stamp>_<stage>' (default: stage2, the restoration training)"
        ),
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="where the run directories are (default: outputs.runs_root from the config)",
    )
    parser.add_argument(
        "--planned",
        action="store_true",
        help=(
            "tabulate the config file instead of the runs, as one column labelled planned; "
            "for a table written before the grid has run, never as a record of one"
        ),
    )
    return parser.parse_args(argv)


def format_value(value: Any) -> str:
    """One cell: a scalar as it reads, a list joined, a mapping as compact JSON."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(item) for item in value)
    if isinstance(value, Mapping):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def flatten(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """The recipe as ``block.setting`` keys, machine-specific blocks left out.

    Args:
        mapping: A resolved configuration, from ``Config.to_dict()``.
        prefix: The dotted path of ``mapping``, empty at the top level.

    Returns:
        One entry per leaf setting, the value formatted for a table cell.
    """
    flat: dict[str, str] = {}
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if not prefix and key in EXCLUDED_BLOCKS:
            continue
        if isinstance(value, Mapping) and value:
            flat.update(flatten(value, f"{path}."))
            continue
        flat[path] = format_value(value)
    return flat


def recipe_of(run_dir: Path) -> dict[str, str]:
    """The recipe one run recorded, from the ``config.yaml`` it wrote into its directory.

    Args:
        run_dir: A run directory under ``outputs.runs_root``.

    Returns:
        The flattened recipe.

    Raises:
        ConfigError: the file is absent or is not a valid configuration. A run directory
            without one is not a run this project wrote, and guessing its recipe from the
            current file would be the one thing this script exists to prevent.
    """
    return flatten(load_config(run_dir / "config.yaml").to_dict())


def discover(runs_root: Path, stage: str) -> list[Path]:
    """Every run directory of one stage that holds a config, newest last.

    Args:
        runs_root: The directory the runs live in.
        stage: A stage name such as ``stage2``, matched against ``<stamp>_<stage>``.

    Returns:
        The run directories, ordered by name so two tables of the same runs agree.
    """
    if not runs_root.is_dir():
        raise SystemExit(f"no runs root at {runs_root}; the grid writes its runs there")
    found = [
        path
        for path in sorted(runs_root.iterdir())
        if path.is_dir()
        and path.name.partition("_")[2].startswith(stage)
        and (path / "config.yaml").is_file()
    ]
    return found


def build_rows(
    names: Sequence[str], recipes: Sequence[Mapping[str, str]]
) -> tuple[list[dict[str, str]], list[str]]:
    """The table's rows, and the settings the runs disagree on.

    Args:
        names: One column name per run.
        recipes: One flattened recipe per run, in the same order.

    Returns:
        The rows, each ``{SETTING: key, <run>: value}``, sorted by setting; and the keys
        whose values are not identical across every run.
    """
    keys: set[str] = set()
    for recipe in recipes:
        keys.update(recipe)
    rows: list[dict[str, str]] = []
    differing: list[str] = []
    for key in sorted(keys):
        row = {SETTING: key}
        values = set()
        for name, recipe in zip(names, recipes):
            cell = recipe.get(key, "")
            row[name] = cell
            values.add(cell)
        if len(values) > 1:
            differing.append(key)
        rows.append(row)
    return rows, differing


def render_markdown(
    names: Sequence[str],
    rows: Sequence[Mapping[str, str]],
    differing: Sequence[str],
    *,
    stage: str,
    planned: bool,
    skipped: Sequence[str] = (),
) -> str:
    """The table as markdown, grouped by the configuration block it comes from."""
    lines = [
        f"# The recipe: {stage}" + (" (planned, not measured)" if planned else ""),
        "",
    ]
    if planned:
        lines += [
            "This table was written from a configuration file, not from a run. It is the "
            "recipe the next run will use, and it is not a record of any number in the "
            "paper. Re-run this script without `--planned` once the grid has trained.",
            "",
        ]
    else:
        lines += [
            f"One column per run of {stage}, read from the `config.yaml` each run wrote into "
            "its own directory. A column is what that run used, including any override it "
            "was given; the stage file on disk is only what the next run will use.",
            "",
        ]
    if skipped:
        lines += [
            "Skipped, with no `config.yaml` to read: " + ", ".join(f"`{name}`" for name in skipped),
            "",
        ]

    blocks: dict[str, list[Mapping[str, str]]] = {}
    for row in rows:
        block = row[SETTING].partition(".")[0]
        blocks.setdefault(block, []).append(row)
    for block, block_rows in blocks.items():
        lines += [f"## {block}", "", "| setting | " + " | ".join(names) + " |"]
        lines.append("| --- |" + " --- |" * len(names))
        for row in block_rows:
            setting = row[SETTING].partition(".")[2] or row[SETTING]
            cells = [row[name].replace("|", "\\|") for name in names]
            lines.append(f"| `{setting}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Where the runs differ", ""]
    if differing:
        lines.append(
            f"{len(differing)} setting(s) do not hold the same value in every run. Some of "
            "that is the design - a family and a seed are meant to differ - and some of it "
            "is a run that was given an override the others were not. Each is listed here "
            "rather than smoothed over:"
        )
        lines.append("")
        for key in differing:
            lines.append(f"* `{key}`")
    else:
        lines.append("Every setting holds the same value in every run in this table.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Write the table and return a process exit code."""
    args = parse_args(argv)
    cfg = read_config(args)
    runs_root = Path(args.runs_root or cfg.outputs.runs_root)
    context = start_run(cfg, "recipe")
    logger = context.logger

    names: list[str] = []
    recipes: list[dict[str, str]] = []
    skipped: list[str] = []
    if args.planned:
        planned = flatten(cfg.to_dict())
        names = [f"{Path(args.config).stem} (planned)"]
        recipes = [planned]
    else:
        run_dirs = discover(runs_root, args.stage)
        if not run_dirs:
            logger.error(
                "no %s run with a config.yaml under %s; nothing has been trained yet, so "
                "there is no recipe to record. Pass --planned for the recipe the next run "
                "will use, and run this again after the grid.",
                args.stage,
                runs_root,
            )
            finish_run(context, {"error": "no runs"}, ok=False)
            return 2
        for run_dir in run_dirs:
            try:
                recipe = recipe_of(run_dir)
            except ConfigError as exc:
                logger.warning("skipping %s: %s", run_dir.name, exc)
                skipped.append(run_dir.name)
                continue
            names.append(run_dir.name)
            recipes.append(recipe)

    if not names:
        logger.error("every run of %s was skipped, so there is no table", args.stage)
        finish_run(context, {"error": "every run skipped"}, ok=False)
        return 2

    rows, differing = build_rows(names, recipes)
    columns = [SETTING, *names]
    write_csv_table(context.run_dir / "recipe.csv", rows, columns)
    write_json(
        context.run_dir / "recipe.json",
        {
            "stage": args.stage,
            "planned": bool(args.planned),
            "runs": names,
            "settings": len(rows),
            "differing": differing,
            "skipped": skipped,
            "rows": rows,
        },
    )
    write_text(
        context.run_dir / "recipe.md",
        render_markdown(
            names, rows, differing, stage=args.stage, planned=bool(args.planned), skipped=skipped
        ),
    )
    finish_run(
        context,
        {
            "stage": args.stage,
            "planned": bool(args.planned),
            "runs": len(names),
            "settings": len(rows),
            "differing": len(differing),
            "skipped": skipped,
        },
    )
    logger.info(
        "%d settings across %d run(s); %d differ between runs",
        len(rows),
        len(names),
        len(differing),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
