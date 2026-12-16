"""Configuration loading: validation, overrides, path resolution, run directories."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, load_config
from src.logging_utils import create_run_dir

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "stage1.yaml"


def test_stage1_loads_and_resolves_paths(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH, [f"paths.data_root={tmp_path}"])
    assert cfg.stage == "stage1"
    assert cfg.paths.data_root == tmp_path.resolve()
    assert cfg.paths.exdark_raw == (tmp_path / "raw" / "exdark").resolve()
    assert cfg.paths.exdark_yolo == (tmp_path / "processed" / "exdark_yolo").resolve()
    assert cfg.paths.exdark_coco == (tmp_path / "processed" / "exdark_yolo_coco80").resolve()
    assert cfg.paths.lol_root == (tmp_path / "raw" / "lol" / "lol_dataset").resolve()


def test_dataset_vocabulary_is_consistent() -> None:
    cfg = load_config(CONFIG_PATH)
    assert len(cfg.data.classes) == 12
    assert cfg.data.classes[9] == "motorbike"
    assert list(cfg.data.coco_class_map) == list(cfg.data.classes)
    assert cfg.data.coco_class_map["table"] == "dining table"
    assert [model.name for model in cfg.baseline.models] == ["yolo26s", "yolo11s"]
    assert cfg.baseline.models[0].role == "primary"


def test_a_coco_class_map_that_disagrees_with_the_constants_is_rejected() -> None:
    """The map exists twice; the config copy has to say what the scored copy says.

    ``src.constants.EXDARK_TO_COCO_ID`` is what the labels and the scoring use, and
    ``data.coco_class_map`` is what ``verify_data.py`` checks the annotation categories
    against. Nothing used to compare the two values, so a YAML edit could change what the
    verification accepts while every number stayed on the other mapping.
    """
    with pytest.raises(ConfigError, match="disagrees with EXDARK_TO_COCO"):
        load_config(CONFIG_PATH, ["data.coco_class_map.table=couch"])
    # The constants' own value is what loads, which is the state the shipped config is in.
    assert load_config(CONFIG_PATH).data.coco_class_map["table"] == "dining table"


def test_unknown_nested_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(CONFIG_PATH, ["baseline.typo=1"])


def test_unknown_top_level_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown top-level"):
        load_config(CONFIG_PATH, ["nonsense=1"])


def test_wrong_type_is_rejected() -> None:
    with pytest.raises(ConfigError, match="expected an integer"):
        load_config(CONFIG_PATH, ["seed=not-a-number"])


def test_bad_enum_is_rejected() -> None:
    with pytest.raises(ConfigError, match="image_mode"):
        load_config(CONFIG_PATH, ["conversion.image_mode=magic-link"])


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "nope.yaml")


def test_later_override_wins() -> None:
    cfg = load_config(CONFIG_PATH, ["seed=1", "seed=7"])
    assert cfg.seed == 7


def test_snapshot_is_yaml_serialisable(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH, [f"paths.data_root={tmp_path}"])
    snapshot = cfg.to_dict()
    text = yaml.safe_dump(snapshot, sort_keys=False)
    assert str(tmp_path) in text
    assert snapshot["data"]["classes"][0] == "bicycle"
    assert snapshot["baseline"]["models"][0]["weights"] == "yolo26s.pt"


def test_run_directories_never_collide(tmp_path: Path) -> None:
    when = datetime(2026, 12, 11, 9, 30, 0)
    first = create_run_dir(tmp_path / "runs", "baseline", when=when)
    second = create_run_dir(tmp_path / "runs", "baseline", when=when)
    assert first != second
    assert first.is_dir() and second.is_dir()
    assert second.name.endswith("-01")


def test_every_run_records_provenance(tmp_path: Path) -> None:
    """start_run must leave git.json, pip-freeze.txt and the record in metadata."""
    import json

    from src.cli import finish_run, start_run

    cfg = load_config(
        CONFIG_PATH,
        [f"paths.data_root={tmp_path}", f"outputs.root={tmp_path / 'outputs'}"],
    )
    context = start_run(cfg, "provenance_test")
    for name in ("git.json", "pip-freeze.txt", "run.log", "config.yaml", "config.source.yaml"):
        assert (context.run_dir / name).is_file(), name
    finish_run(context, {"ok": True})
    metadata = json.loads((context.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["provenance"]["pip_freeze"] == "pip-freeze.txt"
    assert metadata["ok"] is True


def test_a_working_size_below_the_detector_imgsz_is_refused_with_the_reason() -> None:
    """Downscaling below imgsz would be undone by the detector's own scaleup."""
    from src.config import ConfigError, load_config

    with pytest.raises(ConfigError, match="upscaled straight back"):
        load_config("configs/stage3.yaml", ["stage3.working_size=320"])


def test_an_optimiser_or_schedule_the_trainer_does_not_build_is_refused() -> None:
    """Both names are recorded as the recipe, so both have to be the ones that ran.

    ``src/train.py`` builds ``torch.optim.AdamW`` and a warmup-then-cosine rate whatever
    the config says. A config naming SGD or a linear schedule used to load, train
    AdamW/cosine and write the other recipe into the run summary the paper is written from.
    """
    with pytest.raises(ConfigError, match="stage2.restoration.optimizer.name"):
        load_config("configs/stage2.yaml", ["stage2.restoration.optimizer.name=SGD"])
    with pytest.raises(ConfigError, match="stage2.restoration.optimizer.schedule"):
        load_config("configs/stage2.yaml", ["stage2.restoration.optimizer.schedule=linear"])
    shipped = load_config("configs/stage2.yaml").stage2.restoration.optimizer
    assert (shipped.name, shipped.schedule) == ("AdamW", "cosine")


def test_a_non_string_stage_is_refused() -> None:
    """``stage: 5`` is a mistake, not a stage.

    The guard reads ``not isinstance(stage, str) or not stage`` and no test handed it a
    non-string, so mutation showed the type half was never exercised.
    """
    with pytest.raises(ConfigError, match="non-empty string"):
        load_config(CONFIG_PATH, ["stage=5"])


def test_the_family_list_has_one_definition() -> None:
    """Five modules used to spell ("ae", "vae", "gan") out separately.

    The risk was not the repetition: a family added to the model builder and the trainer but
    not to `run_grid.py` or the capacity table would train in the grid and then be missing from
    the capacity table with no error at all. `is` rather than `==`, so a copy with the same
    value fails here.
    """
    from src import constants, train
    from src.config import RestorationConfig
    from src.models import unet

    assert train.FAMILIES is constants.FAMILIES
    assert unet.FAMILIES is constants.FAMILIES
    assert RestorationConfig().families is constants.FAMILIES
