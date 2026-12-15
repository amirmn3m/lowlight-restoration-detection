r"""Paths as they are written into a run's files, and read back on another machine.

A run directory is already portable in one direction: ``config.yaml`` is written
from the merged configuration *before* resolution, so it keeps ``data_root: data``
and a run resumed under a different project root still finds its data. The paths
that were not portable are the ones a run writes *about itself*. ``per_image.json``
recorded each row's cache directory and ``row.json`` recorded the restoration run as
absolute strings, so a Stage 3 grid measured on one machine could not be analysed on
another: the chunks were there, the recorded paths were not, and the failure arrived
as "no cached chunks" rather than as "this path came from another machine".

So a path inside the project is recorded relative to the project root, with forward
slashes, and resolved against whatever project root is reading it. A path outside
the project (published weights in ``~/.cache``, a data root on another drive) cannot
be made relative, and is recorded as it is.

A recorded path can also be absolute for a *different* platform: ``C:\Users\...``
in a run written on Windows and read on Linux, or ``/content/...`` in the other
direction. Neither is absolute where it is being read, and joining it under the
project root would silently point at a directory that cannot exist. Those are
recognised as such, and :func:`resolve_recorded_path` returns them unchanged so the
caller can say what happened instead of reading the wrong place.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

__all__ = [
    "is_inside",
    "is_recorded_absolute",
    "record_path",
    "resolve_recorded_path",
]


def record_path(path: str | Path, root: str | Path) -> str:
    """A path as it should be written into a run's metadata.

    Args:
        path: The path to record.
        root: Project root the recorded path is made relative to.

    Returns:
        The path relative to ``root`` with forward slashes, or the absolute path
        unchanged when it is not under ``root`` (or is on another drive).
    """
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def is_recorded_absolute(value: str | Path) -> bool:
    r"""Whether the string is absolute for *some* platform, not only this one.

    ``C:\Users\...`` is absolute on Windows and a relative name on Linux;
    ``/content/...`` is absolute on Linux and a rooted-but-driveless path on
    Windows. Both are meant to be absolute, and both must not be joined under a
    project root.
    """
    text = str(value)
    return PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()


def resolve_recorded_path(value: str | Path, root: str | Path) -> Path:
    """Turn a recorded path back into one that can be opened here.

    Args:
        value: The string a run wrote, from ``per_image.json`` or a row.
        root: Project root to resolve a relative record against.

    Returns:
        An absolute path when the record can be honoured here. A path that was
        absolute for another platform is returned as recorded, which is not
        absolute here: ``is_absolute()`` on the result is how a caller tells the
        two apart and reports the cross-machine case instead of reading elsewhere.
    """
    path = Path(value)
    if path.is_absolute():
        return path
    if is_recorded_absolute(value):
        return path
    return Path(root) / path


def is_inside(path: str | Path, root: str | Path) -> bool:
    r"""Whether ``path`` is ``root`` or below it, after resolving both.

    String prefixes were the wrong test: on Windows ``C:\Users\a\.cache`` and
    ``c:\\users\\a\\.cache`` are one directory, and so are ``.../a`` and ``.../a/``,
    so a prefix compare answers False for a path that is inside.
    """
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except (OSError, ValueError):
        return False
