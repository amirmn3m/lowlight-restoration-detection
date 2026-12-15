"""Load a checkpoint without running the code inside it.

A ``.pt`` file is a pickle, and ``torch.load`` on a file someone else wrote runs whatever
that file says to run. This project moves run directories between machines - a Colab
session trains, the Drive holds the result, the laptop measures it, a bundle of runs comes
back as a zip - so "the checkpoint in this run directory" is not automatically a file this
machine produced. A shared folder, a re-uploaded bundle or a substituted file all arrive
looking exactly like a run.

``torch.load(weights_only=True)`` rebuilds tensors and plain data only and refuses
anything else, so nothing in the file can execute. That is what every load in this project
uses. The one thing our own checkpoints hold that it refuses is the NumPy RNG state: a
tuple that carries an ``ndarray``. :func:`encode_rng_state` writes it as bytes and
integers instead, and :func:`decode_rng_state` turns it back, so a checkpoint saved since
that change loads with the strict path and resumes from the same random stream.

A checkpoint written before that change still holds the tuple, and only
``weights_only=False`` can read it. That is allowed only when the caller says the file is
its own older run, through ``--trust-checkpoint``. It is never the default, and the error
names the flag so the choice is made on purpose.

The digest sidecar (``checkpoints.json`` in the run directory) is a different control:
it records the sha256 of each checkpoint as the run wrote it, so a file that was replaced,
truncated or half-copied afterwards is refused before it is loaded. It proves integrity,
not authorship - whoever can write the checkpoint can write the digest beside it - which
is why it does not make ``weights_only=False`` safe and does not stand in for it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from src.logging_utils import replace_file

__all__ = [
    "CHECKPOINT_MANIFEST",
    "CheckpointError",
    "decode_rng_state",
    "digest",
    "encode_rng_state",
    "load_payload",
    "record_digest",
    "verify_digest",
]

#: Where a run records the sha256 of the checkpoints it wrote.
CHECKPOINT_MANIFEST = "checkpoints.json"

#: The tag that says a NumPy state was written in the plain form.
_NUMPY_FORMAT = "mt19937-v1"


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be loaded without trusting its contents."""


def encode_rng_state(rng: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a run's RNG state into plain data, so ``weights_only=True`` can read it back.

    ``torch.get_rng_state`` is already a tensor and ``random.getstate`` is a tuple of
    integers, so only the NumPy state needs work: ``np.random.get_state`` returns
    ``(name, ndarray, pos, has_gauss, cached_gaussian)``, and an ndarray is a class the
    strict loader will not rebuild. The array's bytes and the four scalars are enough to
    restore it exactly.

    Args:
        rng: The ``rng`` mapping a checkpoint carries.

    Returns:
        The same mapping with ``numpy`` replaced by plain data. Anything else is left
        untouched, so an unknown entry is refused by the loader rather than here.
    """
    encoded = dict(rng)
    state = encoded.get("numpy")
    if isinstance(state, tuple) and len(state) == 5:
        keys = np.asarray(state[1], dtype=np.uint32)
        encoded["numpy"] = {
            "format": _NUMPY_FORMAT,
            "bit_generator": str(state[0]),
            "keys": keys.tobytes(),
            "pos": int(state[2]),
            "has_gauss": int(state[3]),
            "cached_gaussian": float(state[4]),
        }
    return encoded


def decode_rng_state(rng: Mapping[str, Any]) -> dict[str, Any]:
    """Turn the stored RNG state back into what ``np.random.set_state`` accepts.

    A checkpoint written before :func:`encode_rng_state` existed carries the tuple
    already, and is passed through unchanged.

    Args:
        rng: The ``rng`` mapping read from a checkpoint.

    Returns:
        The same mapping, with ``numpy`` in the five-tuple form NumPy expects.
    """
    decoded = dict(rng or {})
    state = decoded.get("numpy")
    if isinstance(state, dict) and state.get("format") == _NUMPY_FORMAT:
        keys = np.array(np.frombuffer(state["keys"], dtype=np.uint32), dtype=np.uint32)
        decoded["numpy"] = (
            str(state["bit_generator"]),
            keys,
            int(state["pos"]),
            int(state["has_gauss"]),
            float(state["cached_gaussian"]),
        )
    return decoded


def load_payload(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    trusted: bool = False,
) -> dict[str, Any]:
    """Read a checkpoint as data, and only as data unless the caller says otherwise.

    Args:
        path: The checkpoint.
        device: ``map_location`` for the load.
        trusted: ``True`` only when the file is known to be this project's own, older
            checkpoint, which predates the plain RNG form. It allows
            ``weights_only=False``, which runs code from the file.

    Returns:
        The checkpoint's payload.

    Raises:
        CheckpointError: when the file needs the unsafe path and ``trusted`` is false, or
            when even the unsafe path cannot read it.
    """
    path = Path(path)
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception as strict_error:  # noqa: BLE001 - the reason is re-raised below
        if not trusted:
            raise CheckpointError(
                f"{path} cannot be loaded as data: {type(strict_error).__name__}: "
                f"{strict_error}\n"
                "A checkpoint is a pickle, so loading one that is not plain data runs "
                "whatever it contains. If this file is this project's own checkpoint from "
                "before the RNG state was written in plain form (before 2026-12-15), pass "
                "--trust-checkpoint to say so; do not pass it for a file that came from "
                "someone else, a shared folder, or a bundle you did not produce."
            ) from strict_error
        logging.getLogger("checkpoint").warning(
            "loading %s with weights_only=False because --trust-checkpoint was given; "
            "a checkpoint is code and this one is being trusted",
            path,
        )
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except Exception as unsafe_error:  # noqa: BLE001 - reported with the file name
            raise CheckpointError(f"{path} cannot be loaded: {unsafe_error}") from unsafe_error


def digest(path: Path | str) -> str:
    """The sha256 of a file, read in chunks so a checkpoint costs no memory."""
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def record_digest(run_dir: Path | str, name: str, path: Path | str) -> Path:
    """Record the sha256 of one checkpoint in the run's ``checkpoints.json``.

    Written beside the manifest and renamed, so a reader never sees half a manifest. The
    other entries are kept: ``last.pt`` and ``best.pt`` are written in the same epoch and
    neither may erase the other's record.

    Args:
        run_dir: The run directory.
        name: The checkpoint's file name, e.g. ``last.pt``.
        path: The checkpoint that was just written.

    Returns:
        The manifest path.
    """
    manifest = Path(run_dir) / CHECKPOINT_MANIFEST
    entries: dict[str, Any] = {}
    try:
        loaded = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            entries = loaded
    except (OSError, ValueError):
        entries = {}
    target = Path(path)
    entries[str(name)] = {"sha256": digest(target), "bytes": target.stat().st_size}
    temporary = manifest.with_name(manifest.name + ".part")
    temporary.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    replace_file(temporary, manifest)
    return manifest


def verify_digest(
    run_dir: Path | str,
    name: str,
    path: Path | str,
    logger: logging.Logger | None = None,
) -> bool:
    """Check a checkpoint against the digest its run recorded.

    Args:
        run_dir: The run directory.
        name: The checkpoint's file name.
        path: The checkpoint about to be loaded.
        logger: Optional logger for the two cases that are not a mismatch.

    Returns:
        ``True`` when a digest was found and matched, ``False`` when the run recorded none
        (a run from before this file existed). A mismatch raises.

    Raises:
        CheckpointError: when the file is not the one the run wrote.
    """
    manifest = Path(run_dir) / CHECKPOINT_MANIFEST
    if not manifest.is_file():
        if logger is not None:
            logger.warning(
                "%s records no checkpoint digest (written before %s existed); loading %s "
                "without that check",
                run_dir,
                CHECKPOINT_MANIFEST,
                name,
            )
        return False
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        entries = {}
    recorded = entries.get(str(name)) if isinstance(entries, dict) else None
    if not isinstance(recorded, dict) or "sha256" not in recorded:
        if logger is not None:
            logger.warning("%s records no digest for %s", manifest, name)
        return False
    actual = digest(path)
    if actual != recorded["sha256"]:
        raise CheckpointError(
            f"{Path(path)} is not the file its run wrote: sha256 {actual}, recorded "
            f"{recorded['sha256']}. It was replaced, truncated or half-copied after the run "
            "saved it. Delete it and retrain, or restore the run from a copy you trust."
        )
    return True
