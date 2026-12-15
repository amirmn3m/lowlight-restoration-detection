"""Download LOL and ExDark, including the ExDark authors' own annotations.

The images come from the Hugging Face mirror, which carries all 7,363 of them in
one archive. The boxes come from the authors' own release (``ExDark_Annno``),
downloaded from the Universiti Malaya data repository deposit. That deposit is the
only source configured: the Google Drive copy the authors' repository README links
to was removed with the rest of the Drive paths on 2026-12-14, because a Drive file
is addressed by an id that changes when the file is edited, so a download built on
one breaks when it does. The archive is checked against its published size and md5
before it is used, so an error page or a truncated file cannot pass for the
annotations, and the mirror's COCO files stay configured as the fallback for a
machine that cannot reach the deposit.

Both downloads are idempotent: if the expected files are already there with the
expected counts, nothing is downloaded again.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tarfile
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm

from src.config import ArchiveSpec, Config
from src.constants import IMAGE_EXTENSIONS, IGNORED_FILENAMES
from src.logging_utils import write_json

__all__ = [
    "DownloadError",
    "count_annotation_files",
    "count_images",
    "download_all",
    "download_exdark",
    "download_lol",
    "download_official_annotations",
]


class DownloadError(RuntimeError):
    """Raised when a dataset cannot be downloaded or is incomplete."""


def count_images(directory: Path) -> int:
    """Count image files below ``directory``, ignoring OS clutter."""
    if not directory.is_dir():
        return 0
    total = 0
    for path in directory.rglob("*"):
        if path.is_file() and path.name not in IGNORED_FILENAMES and path.suffix.lower() in IMAGE_EXTENSIONS:
            total += 1
    return total


def _fetch_text(url: str, destination: Path, logger: logging.Logger, attempts: int = 3) -> Path:
    """Download a small text file with retries and a clear error message."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(response.text, encoding="utf-8")
            return destination
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            last_error = exc
            logger.warning("attempt %d/%d failed for %s: %s", attempt, attempts, url, exc)
            time.sleep(2**attempt)
    raise DownloadError(
        f"could not download {url} after {attempts} attempts: {last_error}\n"
        f"Download it manually and save it as {destination}"
    )


def count_annotation_files(directory: Path) -> int:
    """Count the authors' annotation files below ``directory``.

    Three kinds of file sit next to the annotations and are not counted: the
    ``._`` resource forks and ``__MACOSX`` tree that a macOS zip carries, and the
    archive's own ``imageclasslist.txt`` / ``README.md`` / ``annotations.png`` at
    the top of the folder. The annotations themselves always sit inside a class
    folder, which is the rule the reader uses too, so a count of 7,363 is a count
    of annotated images and not of files.
    """
    if not directory.is_dir():
        return 0
    total = 0
    for path in directory.rglob("*.txt"):
        if not path.is_file() or path.name.startswith("._") or "__MACOSX" in path.parts:
            continue
        if path.parent == directory:
            continue
        total += 1
    return total


def _md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - the published checksum is an md5
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, destination: Path, logger: logging.Logger, attempts: int = 3) -> Path:
    """Stream one file to disk with retries and a progress bar."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                partial = destination.with_suffix(destination.suffix + ".part")
                with partial.open("wb") as handle, tqdm(
                    total=total or None, unit="B", unit_scale=True, desc=f"download {destination.name}"
                ) as bar:
                    for chunk in response.iter_content(chunk_size=1024 * 256):
                        handle.write(chunk)
                        bar.update(len(chunk))
                partial.replace(destination)
            return destination
        except Exception as exc:  # noqa: BLE001 - retried, then reported by the caller
            last_error = exc
            logger.warning("attempt %d/%d failed for %s: %s", attempt, attempts, url, exc)
            time.sleep(2**attempt)
    raise DownloadError(f"could not download {url}: {last_error}")


def _extract_archive(archive: Path, destination: Path, logger: logging.Logger) -> None:
    """Extract a ``.zip`` or ``.tar.gz`` archive below ``destination``.

    Every member is resolved against the destination first, so an archive cannot
    write outside the data directory.
    """
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()

    def safe(target: Path) -> Path:
        resolved = target.resolve()
        if not str(resolved).startswith(str(root)):
            raise DownloadError(f"{archive.name} contains a path outside the data directory: {target}")
        return resolved

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            for info in handle.infolist():
                if info.is_dir():
                    continue
                target = safe(destination / info.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.open(info) as source, target.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
        logger.info("extracted %s (%d entries)", archive.name, len(zipfile.ZipFile(archive).infolist()))
        return

    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as handle:
            members = []
            for member in handle.getmembers():
                if not member.isfile():
                    continue
                safe(destination / member.name)
                members.append(member)
            handle.extractall(destination, members=members)  # noqa: S202 - members checked above
        logger.info("extracted %s (%d files)", archive.name, len(members))
        return

    raise DownloadError(f"{archive} is neither a zip nor a tar archive")


def _clean_extracted_archive(root: Path) -> None:
    """Drop the macOS metadata the authors' zip carries next to the data."""
    for path in root.rglob("._*"):
        if path.is_file():
            path.unlink()
    for path in root.rglob("__MACOSX"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def download_official_annotations(cfg: Config, logger: logging.Logger, force: bool = False) -> Path:
    """Fetch and extract the ExDark authors' own annotation release.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        force: Download again even when the annotations are already extracted.

    Returns:
        The ``ExDark_Annno`` folder below the raw data root.

    Raises:
        DownloadError: when every configured copy fails or the extracted tree is
            not the archive that was expected.
    """
    exdark = cfg.data.exdark
    raw_root = cfg.paths.exdark_raw
    raw_root.mkdir(parents=True, exist_ok=True)
    target = raw_root / exdark.official_annotations_subdir

    if not force and count_annotation_files(target) >= exdark.expected.images:
        logger.info(
            "the authors' annotations are already at %s (%d files); skipping download",
            target,
            count_annotation_files(target),
        )
        return target

    specs: tuple[ArchiveSpec, ...] = exdark.official_archives
    if not specs:
        raise DownloadError(
            "no official annotation archive is configured. Add one under "
            "data.exdark.official_archives in configs/stage1.yaml, or set "
            "data.exdark.annotations_source=mirror."
        )

    cache = raw_root / "official"
    failures: list[str] = []
    for spec in specs:
        archive = cache / spec.filename
        try:
            if not archive.is_file() or archive.stat().st_size != spec.size or _md5(archive) != spec.md5:
                logger.info("downloading the authors' annotations from %s", spec.url)
                _download_file(spec.url, archive, logger)
            size = archive.stat().st_size
            digest = _md5(archive)
            if size != spec.size or digest != spec.md5:
                raise DownloadError(
                    f"{archive.name} is {size} bytes with md5 {digest}, expected "
                    f"{spec.size} bytes with md5 {spec.md5}. The file is not the archive "
                    "this project was built against."
                )
            with tempfile.TemporaryDirectory(dir=raw_root) as staging_name:
                staging = Path(staging_name)
                _extract_archive(archive, staging, logger)
                _clean_extracted_archive(staging)
                extracted = staging / exdark.official_annotations_subdir
                if not extracted.is_dir():
                    candidates = [path for path in staging.iterdir() if path.is_dir()]
                    raise DownloadError(
                        f"{archive.name} did not contain {exdark.official_annotations_subdir}; "
                        f"found {[path.name for path in candidates]}. Update "
                        "data.exdark.official_annotations_subdir."
                    )
                found = count_annotation_files(extracted)
                if found != exdark.expected.images:
                    raise DownloadError(
                        f"{archive.name} gave {found} annotation files but ExDark has "
                        f"{exdark.expected.images}. Refusing to use a partial archive."
                    )
                if target.exists():
                    shutil.rmtree(target)
                shutil.move(str(extracted), str(target))
            classlist = target / exdark.classlist_filename
            if classlist.is_file():
                shutil.copyfile(classlist, raw_root / exdark.classlist_filename)
                logger.info("the split list came from inside the archive: %s", classlist)
            logger.info(
                "the authors' annotations are ready at %s (%d files)", target, count_annotation_files(target)
            )
            write_json(
                cache / "official_annotations_manifest.json",
                {
                    "archive": str(archive),
                    "url": spec.url,
                    "md5": spec.md5,
                    "size": spec.size,
                    "annotation_files": count_annotation_files(target),
                    "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                },
            )
            return target
        except Exception as exc:  # noqa: BLE001 - try the next copy, then report
            logger.warning("the archive at %s did not work: %s", spec.url, exc)
            failures.append(f"{spec.url}: {exc}")

    raise DownloadError(
        "every copy of the authors' annotation archive failed:\n  "
        + "\n  ".join(failures)
        + "\nDownload ExDark_Annno.zip by hand and unpack it so that "
        f"{target} holds the twelve class folders."
    )


def download_lol(cfg: Config, logger: logging.Logger, force: bool = False) -> Path:
    """Download and extract the LOL dataset.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        force: Re-download even when the pairs are already present.

    Returns:
        The directory that holds ``our485/`` and ``eval15/``.

    Raises:
        DownloadError: if the download fails or the pair counts are wrong.
    """
    target = cfg.paths.lol_root
    expected = cfg.data.lol.expected_pairs

    if not force and target.is_dir():
        counts = {split: count_images(target / split / "low") for split in expected}
        if all(counts.get(split, 0) == expected[split] for split in expected):
            logger.info("LOL already present at %s (%s pairs); skipping download", target, counts)
            return target

    archive_dir = cfg.paths.data_root / "raw" / "lol"
    archive_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "downloading LOL from Hugging Face (%s/%s)", cfg.data.lol.hf_repo, cfg.data.lol.zip_filename
    )
    try:
        archive_path = Path(
            hf_hub_download(
                repo_id=cfg.data.lol.hf_repo,
                filename=cfg.data.lol.zip_filename,
                repo_type=cfg.data.lol.hf_repo_type,
                local_dir=str(archive_dir),
            )
        )
    except Exception as exc:  # noqa: BLE001 - reported with context
        raise DownloadError(
            f"could not download {cfg.data.lol.hf_repo}/{cfg.data.lol.zip_filename}: {exc}\n"
            "Check the internet connection, then run this script again; the download resumes."
        ) from exc

    logger.info("extracting %s (%d MB)", archive_path.name, archive_path.stat().st_size // 1024**2)
    with zipfile.ZipFile(archive_path) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        for info in tqdm(members, desc="extract LOL", unit="file"):
            archive.extract(info, path=archive_dir)

    if not target.is_dir():
        raise DownloadError(
            f"the LOL archive did not contain the expected folder {target}. "
            "The mirror layout may have changed; inspect "
            f"{archive_dir} and update configs/stage1.yaml (data.lol)."
        )

    counts = {split: count_images(target / split / "low") for split in expected}
    wrong = {split: (counts.get(split, 0), expected[split]) for split in expected if counts.get(split, 0) != expected[split]}
    if wrong:
        raise DownloadError(
            f"LOL pairs do not match the official split: {wrong} (found, expected). "
            "Delete the extracted folder and download again."
        )

    logger.info("LOL ready at %s: %s", target, {split: f"{counts[split]} pairs" for split in expected})
    write_json(
        archive_dir / "download_manifest.json",
        {
            "dataset": "lol",
            "repo": cfg.data.lol.hf_repo,
            "archive": str(archive_path),
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pairs": counts,
        },
    )
    return target


def _ensure_official_annotations(
    cfg: Config,
    logger: logging.Logger,
    *,
    force: bool = False,
) -> str:
    """Fetch the authors' annotation archive when the configured source wants it.

    The conversion prefers the authors' own ``ExDark_Annno`` release whenever it is
    on disk, so something has to put it there: without this step a fresh machine
    downloads the images and the mirror's COCO files, finds no archive, and
    silently converts from the mirror, which is short the seven boxes of image
    2015_00391. The provenance claim in the README would then be false for that
    machine.

    ``data.exdark.annotations_source`` decides what a failure means:

    * ``mirror``  the archive is not fetched at all;
    * ``auto``    a failed fetch is a warning, and the mirror is used, so a download
      that worked before still works when neither archive is reachable;
    * ``official`` a failed fetch stops the download, because that is what was asked
      for.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        force: Download again even when the archive is already extracted.

    Returns:
        ``"official"`` when the archive is on disk afterwards, ``"mirror"`` when it
        is not, and ``"mirror"`` when the configuration asks for the mirror only.

    Raises:
        DownloadError: when the source is ``official`` and the archive cannot be
            fetched.
    """
    wanted = str(cfg.data.exdark.annotations_source).strip().lower()
    if wanted == "mirror":
        logger.info(
            "annotations: data.exdark.annotations_source=mirror, so the authors' archive is "
            "not fetched and the mirror's COCO files are used"
        )
        return "mirror"

    try:
        target = download_official_annotations(cfg, logger, force=force)
    except DownloadError as exc:
        if wanted == "official":
            raise
        logger.warning(
            "annotations: the authors' archive could not be fetched (%s), so the mirror's "
            "COCO files stay in use and this dataset is short the 7 boxes of image "
            "2015_00391. Run scripts/download_data.py --force once the archive is "
            "reachable, or set data.exdark.annotations_source=mirror to make that choice "
            "explicit.",
            exc,
        )
        return "mirror"

    logger.info("annotations: the authors' own release is on disk at %s", target)
    return "official"


def download_exdark(cfg: Config, logger: logging.Logger, force: bool = False) -> Path:
    """Download ExDark images, annotations and the official split list.

    Args:
        cfg: Effective configuration.
        logger: Logger.
        force: Download again even when everything is already present.

    Returns:
        The ExDark raw root (holds ``JPEGImages/`` and the class list).

    Raises:
        DownloadError: if every mirror fails or the download is incomplete.
    """
    raw_root = cfg.paths.exdark_raw
    exdark = cfg.data.exdark
    expected_images = exdark.expected.images

    images_dir = raw_root / exdark.images_subdir
    annotation_paths = [raw_root / name for name in exdark.annotation_files.values()]
    classlist_path = raw_root / exdark.classlist_filename

    have_everything = (
        count_images(images_dir) == expected_images
        and all(path.is_file() for path in annotation_paths)
        and classlist_path.is_file()
    )
    if have_everything and not force:
        logger.info(
            "ExDark already present at %s (%d images); skipping the image download",
            raw_root,
            expected_images,
        )
        # The archive is separate from the images, and a machine can have one
        # without the other, so this runs even when nothing else needs fetching.
        _ensure_official_annotations(cfg, logger, force=force)
        return raw_root

    allow_patterns = [f"{exdark.images_subdir}/*", *exdark.annotation_files.values()]
    repositories = [exdark.hf_repo, *exdark.hf_fallback_repos]
    failures: list[str] = []
    used_repo = ""

    for repository in repositories:
        logger.info("downloading ExDark from Hugging Face (%s)", repository)
        try:
            snapshot_download(
                repo_id=repository,
                repo_type=exdark.hf_repo_type,
                local_dir=str(raw_root),
                allow_patterns=allow_patterns,
                max_workers=8,
            )
            used_repo = repository
            break
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            logger.warning("mirror %s failed: %s", repository, exc)
            failures.append(f"{repository}: {exc}")

    if not used_repo:
        raise DownloadError(
            "every ExDark mirror failed:\n  " + "\n  ".join(failures) + "\n"
            "Check the internet connection and try again; huggingface_hub resumes "
            "partial downloads, so no work is lost."
        )

    logger.info("downloading the official split list from %s", exdark.classlist_url)
    _fetch_text(exdark.classlist_url, classlist_path, logger)

    found = count_images(images_dir)
    if found != expected_images:
        raise DownloadError(
            f"{used_repo} gave {found} images but ExDark has {expected_images}. "
            f"Inspect {images_dir}. If the mirror changed, update "
            "configs/stage1.yaml (data.exdark) or download the official archive manually."
        )

    logger.info("ExDark ready at %s (%d images)", raw_root, found)
    annotation_source = _ensure_official_annotations(cfg, logger, force=force)
    write_json(
        raw_root / "download_manifest.json",
        {
            "dataset": "exdark",
            "repo": used_repo,
            "repositories_tried": repositories,
            "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "images": found,
            "annotations": exdark.annotation_files,
            "annotation_source": annotation_source,
            "classlist": str(classlist_path),
            "classlist_url": exdark.classlist_url,
        },
    )
    return raw_root


def download_all(cfg: Config, logger: logging.Logger, force: bool = False) -> dict[str, Path]:
    """Download both datasets and return their roots."""
    return {
        "lol": download_lol(cfg, logger, force=force),
        "exdark": download_exdark(cfg, logger, force=force),
    }
