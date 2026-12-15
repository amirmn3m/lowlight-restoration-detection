"""The run documents' paths have to match the layout the code writes.

RUN_STAGE3.md printed a row's cached-chunk path with a ``chunks/`` level that does not exist:
``.../stage3/yolo26s__last/chunks/chunk_00000_00512.npz``. run_stage3 writes ``chunk_*.npz``
straight into the row's directory - ``cache_dir / f"chunk_{start:05d}_{stop:05d}.npz"`` where
``cache_dir`` is ``<stage2-run>/stage3/<detector>__<checkpoint>`` - so a reader who followed the
document to check whether a row was cached, or to delete its chunks and force a re-measure, found
an empty path and concluded the run had kept nothing.

These tests pin the two documents to the code's own expression of that path, so the phantom level
cannot come back by edit.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_stage3_prints_a_chunk_where_the_code_writes_it() -> None:
    notes = (ROOT / "RUN_STAGE3.md").read_text(encoding="utf-8")
    assert "chunk_00000_00512.npz" in notes, "the run notes stopped showing a chunk file name"
    assert "chunks/chunk_" not in notes, "RUN_STAGE3.md has a chunks/ level the code does not write"
    assert "stage3/yolo26s__last/chunk_00000_00512.npz" in notes, (
        "the chunk file has to be shown inside the row directory"
    )


def test_the_code_puts_the_chunk_in_the_row_directory() -> None:
    code = (ROOT / "src" / "stage3.py").read_text(encoding="utf-8")
    assert 'cache_dir / f"chunk_{start:05d}_{stop:05d}.npz"' in code, (
        "the chunk path expression changed; the documents quote its layout"
    )
    assert 'glob("chunk_*.npz")' in code, "the cache is read back by globbing the row directory"


def test_readme_does_not_invent_a_chunks_directory_either() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "chunks/chunk_" not in readme
    assert "chunk_*.npz" in readme
