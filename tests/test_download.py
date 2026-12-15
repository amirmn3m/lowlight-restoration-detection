"""The download step that has to put the authors' annotations on disk.

The conversion prefers the authors' own ``ExDark_Annno`` release whenever it is
present, so something has to create that state. It did not: the download function
existed, was exported, and nothing called it, which left a fresh machine converting
from the mirror while the README said the boxes were the authors'. These tests hold
the wiring in place, including what happens when the archive cannot be reached, so a
provenance claim cannot quietly stop being true again.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

from src.config import Config, load_config
from src.data import download
from src.data.download import DownloadError, download_exdark
from src.data.exdark_to_yolo import convert_exdark_to_yolo
from src.data.verify import verify_exdark
from src.logging_utils import get_logger
from tests.conftest import CONFIG_PATH, ImagePlan, build_exdark_root, build_official_archive

LOGGER = get_logger("tests.download")

#: Two images per split, one box each, so the totals the downloader checks are easy
#: to state and the archive stays a few hundred bytes.
PLAN: tuple[ImagePlan, ...] = (
    ("2015_20001.jpg", 1, 1, [(10.0, 5.0, 20.0, 10.0)]),
    ("2015_20002.jpg", 1, 2, [(4.0, 4.0, 30.0, 20.0)]),
    ("2015_20003.jpg", 3, 3, [(8.0, 8.0, 16.0, 16.0)]),
    ("2015_20004.jpg", 3, 4, [(12.0, 10.0, 24.0, 18.0)]),
)


def _config(tmp_path: Path, *, source: str, archive: Path | None) -> Config:
    """A config over a raw root that already holds the images, jsons and class list.

    That is the state a machine is in after a download that predates this step, which
    is exactly the case that used to leave the official archive missing forever.
    """
    data_root = tmp_path / "data"
    build_exdark_root(data_root / "raw" / "exdark", PLAN)
    boxes = sum(len(entry[3]) for entry in PLAN)
    overrides = [
        f"paths.data_root={data_root}",
        "device=cpu",
        "num_workers=0",
        "conversion.sample_count=1",
        'data.exdark.exclusions_file=""',
        "data.lol.expected_pairs={our485: 1, eval15: 1}",
        f"data.exdark.annotations_source={source}",
        "data.exdark.expected={images: %d, boxes: %d, train_images: 2, val_images: 0, "
        "test_images: 2, per_class_images: {}}" % (len(PLAN), boxes),
    ]
    if archive is None:
        overrides.append(
            "data.exdark.official_archives=[{url: 'https://example.invalid/absent.tar.gz', "
            "filename: 'absent.tar.gz', md5: '00000000000000000000000000000000', size: 1}]"
        )
    else:
        digest = hashlib.md5(archive.read_bytes()).hexdigest()
        overrides.append(
            "data.exdark.official_archives=[{url: 'https://example.invalid/%s', "
            "filename: '%s', md5: '%s', size: %d}]"
            % (archive.name, archive.name, digest, archive.stat().st_size)
        )
    return load_config(CONFIG_PATH, overrides)


def _serve(archive: Path):
    """A stand-in for the network fetch that puts ``archive`` where it was asked for."""

    def fetch(url: str, destination: Path, logger: logging.Logger, attempts: int = 3) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, destination)
        return destination

    return fetch


def _refuse(url: str, destination: Path, logger: logging.Logger, attempts: int = 3) -> Path:
    raise DownloadError(f"no route to host: {url}")


@contextmanager
def _captured(logger: logging.Logger) -> Iterator[list[str]]:
    """Collect what the logger emits, so a test can assert on the warning itself."""
    messages: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler = _Collect()
    logger.addHandler(handler)
    try:
        yield messages
    finally:
        logger.removeHandler(handler)


def _official_dir(cfg: Config) -> Path:
    return cfg.paths.exdark_raw / cfg.data.exdark.official_annotations_subdir


def test_download_fetches_the_official_archive_under_auto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``auto`` fetches the authors' archive, and the conversion then says it used it."""
    archive = build_official_archive(tmp_path, PLAN)
    cfg = _config(tmp_path, source="auto", archive=archive)
    monkeypatch.setattr(download, "_download_file", _serve(archive))

    download_exdark(cfg, LOGGER)

    target = _official_dir(cfg)
    assert target.is_dir(), "the download has to leave the authors' release on disk"
    assert len(list(target.rglob("*.txt"))) == len(PLAN)

    report = convert_exdark_to_yolo(cfg, LOGGER)
    assert report["annotation_source"] == "official"
    assert str(target) in report["annotation_source_detail"]

    # verify_data.py prints every check, so this is the line a reader sees.
    checks = {check.name: check for check in verify_exdark(cfg, LOGGER, check_official_totals=False)}
    assert checks["exdark.annotation_source"].ok
    assert checks["exdark.annotation_source"].detail.startswith("official")


def test_download_warns_and_keeps_the_mirror_when_the_archive_is_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``auto`` still completes a download that used to work, and says what it lost."""
    cfg = _config(tmp_path, source="auto", archive=None)
    monkeypatch.setattr(download, "_download_file", _refuse)

    with _captured(LOGGER) as messages:
        download_exdark(cfg, LOGGER)  # must not raise

    assert not _official_dir(cfg).is_dir()
    assert any("could not be fetched" in message for message in messages)
    assert any("2015_00391" in message for message in messages)

    report = convert_exdark_to_yolo(cfg, LOGGER)
    assert report["annotation_source"] == "mirror"

    checks = {check.name: check for check in verify_exdark(cfg, LOGGER, check_official_totals=False)}
    fallback = checks["exdark.annotation_source"]
    assert not fallback.ok and fallback.severity == "warning"
    assert fallback.detail.startswith("mirror")


def test_download_fails_when_official_is_asked_for_and_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit ``official`` does not fall back: the caller asked for those files."""
    cfg = _config(tmp_path, source="official", archive=None)
    monkeypatch.setattr(download, "_download_file", _refuse)

    with pytest.raises(DownloadError):
        download_exdark(cfg, LOGGER)


def test_download_does_not_fetch_the_archive_when_the_mirror_is_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``mirror`` is an explicit choice, so nothing is downloaded behind the user's back."""
    cfg = _config(tmp_path, source="mirror", archive=None)

    def explode(*args, **kwargs):
        raise AssertionError("the archive must not be fetched when annotations_source=mirror")

    monkeypatch.setattr(download, "_download_file", explode)
    download_exdark(cfg, LOGGER)
    assert not _official_dir(cfg).is_dir()
