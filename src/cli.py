"""Shared plumbing for the ``scripts/`` entry points.

Keeping it here means each script is a short, readable command rather than a
copy of the same twenty lines of setup.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import Config, ConfigError, load_config
from src.logging_utils import (
    configure_logging,
    copy_config_into_run,
    create_run_dir,
    get_logger,
    write_json,
)
from src.provenance import config_digests, record_provenance
from src.runtime import environment_metadata

__all__ = ["RunContext", "add_config_arguments", "finish_run", "start_run"]


@dataclass
class RunContext:
    """Everything a script needs once a run has started."""

    run_dir: Path
    logger: logging.Logger
    metadata: dict[str, Any]
    started_at: datetime


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the flags every script shares."""
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1.yaml"),
        help="stage configuration file (default: configs/stage1.yaml)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one configuration value, e.g. --override device=cpu "
        "(repeatable; later values win)",
    )


def read_config(args: argparse.Namespace) -> Config:
    """Load the configuration, printing a clean error and exiting on failure."""
    try:
        return load_config(args.config, args.override)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def start_run(cfg: Config, stage: str) -> RunContext:
    """Create the run directory, start logging, and snapshot config and metadata."""
    run_dir = create_run_dir(cfg.outputs.runs_root, stage)
    configure_logging(cfg.logging.level, run_dir / "run.log", cfg.logging.console)
    logger = get_logger(stage)
    copy_config_into_run(cfg, run_dir)
    # git.json and pip-freeze.txt belong to every run, not only the baseline, so a
    # table in the thesis can always be traced back to the code and packages that
    # produced it.
    provenance = record_provenance(cfg.project_root, run_dir, logger)
    # The resolved configuration is the recipe the numbers came from, so its hash is recorded
    # with the commit: a commit alone cannot say which overrides a run passed, and an override
    # alone cannot say which code read them. It is the sha256 of the config.yaml left in the run
    # directory, which a reviewer recomputes from that file.
    provenance["config"] = config_digests(run_dir)
    if provenance["config"]["resolved_sha256"]:
        logger.info(
            "provenance: config %s... (resolved), source %s...",
            provenance["config"]["resolved_sha256"][:12],
            (provenance["config"]["source_sha256"] or "")[:12],
        )

    started_at = datetime.now().astimezone()
    metadata: dict[str, Any] = {
        "stage": stage,
        "started_at": started_at.isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "config_file": str(cfg.source_path),
        "config_hash": provenance["config"]["resolved_sha256"],
        "seed": cfg.seed,
        "device": cfg.device,
        "data_root": str(cfg.paths.data_root),
        "environment": environment_metadata(),
        "provenance": provenance,
    }
    write_json(run_dir / "metadata.json", metadata)

    logger.info("=" * 78)
    logger.info("stage %s | run directory %s", stage, run_dir)
    logger.info("config %s", cfg.source_path)
    logger.info("=" * 78)
    return RunContext(run_dir=run_dir, logger=logger, metadata=metadata, started_at=started_at)


def finish_run(context: RunContext, summary: dict[str, Any], ok: bool = True) -> None:
    """Record the outcome and the duration in ``metadata.json``."""
    finished_at = datetime.now().astimezone()
    context.metadata.update(
        {
            "finished_at": finished_at.isoformat(timespec="seconds"),
            "duration_seconds": round((finished_at - context.started_at).total_seconds(), 1),
            "ok": ok,
            "summary": summary,
        }
    )
    write_json(context.run_dir / "metadata.json", context.metadata)
    context.logger.info(
        "%s after %.1f s; outputs in %s",
        "finished" if ok else "failed",
        (finished_at - context.started_at).total_seconds(),
        context.run_dir,
    )
