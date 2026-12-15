"""The notebooks are code too: they must parse, their cells must compile, and the
Kaggle bootstrap cell must work on a simulated Kaggle tree.

The bootstrap test is the closest this project can get to running the Kaggle
notebook without a Kaggle account: it executes the real cell source, with the two
Kaggle paths pointed at a temporary directory, and checks that the project lands
where the rest of the notebook expects it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOK_FILES = ("colab_stage1.ipynb", "kaggle_stage1.ipynb")


def read_notebook(name: str) -> dict:
    """Parse a notebook from ``notebooks/``."""
    return json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))


def cell_source(cell: dict) -> str:
    """Join a cell's source lines."""
    return "".join(cell["source"])


def python_of(cell: dict) -> str:
    """A code cell as plain Python, with IPython magics and shell escapes dropped."""
    lines = [
        line for line in cell_source(cell).splitlines() if not line.lstrip().startswith(("!", "%"))
    ]
    return "\n".join(lines)


@pytest.mark.parametrize("name", NOTEBOOK_FILES)
def test_notebook_parses_and_every_code_cell_compiles(name: str) -> None:
    notebook = read_notebook(name)
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert cells[0]["cell_type"] == "markdown", "a notebook should open with its instructions"
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert code_cells, "a notebook with no code cells runs nothing"
    for cell in cells:
        assert cell["cell_type"] in {"markdown", "code"}
    for index, cell in enumerate(code_cells):
        compile(python_of(cell), f"{name}:code[{index}]", "exec")


#: Names a notebook may use without defining them. IPython injects the first two; the rest
#: are the shell's own (``__file__`` in a script, ``_`` for the last result).
NOTEBOOK_GLOBALS = {"get_ipython", "display", "files", "__file__", "_", "In", "Out"}


def _names_a_cell_defines(tree) -> set:
    """Every name a cell binds: imports, defs, assignments, arguments, except targets."""
    import ast

    names: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
    return names


def _names_a_cell_uses(tree) -> set:
    import ast

    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


@pytest.mark.parametrize("name", ("colab_continue.ipynb", "colab_full_grid.ipynb") + NOTEBOOK_FILES)
def test_every_cell_imports_every_name_it_uses(name: str) -> None:
    """A cell that uses a name it never imported dies at that line, after the work above it.

    This is the check that was missing when the unpack cell called ``json.dumps`` with no
    ``json`` import: the cell had already replaced the project tree and printed the archive
    hash, and then died on the record it was writing. Cells are checked in order, because a
    notebook is run top to bottom and a name bound in an earlier cell is legitimately
    available to a later one.
    """
    import ast
    import builtins

    known = set(dir(builtins)) | NOTEBOOK_GLOBALS
    problems: list = []
    for index, cell in enumerate(read_notebook(name)["cells"]):
        if cell["cell_type"] != "code":
            continue
        raw = cell_source(cell)
        first = next((line for line in raw.splitlines() if line.strip()), "")
        # A cell magic writes a file; its body is a separate program with its own imports and
        # is not run as this cell's code, so nothing can be concluded from it here.
        if first.lstrip().startswith("%%"):
            continue
        source = python_of(cell)
        if not source.strip():
            continue
        tree = ast.parse(source)
        # Magic-pasted cells can carry a wildcard import; nothing can be concluded after one.
        if any(
            isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
            for node in ast.walk(tree)
        ):
            # A wildcard import binds names this check cannot see, so the cells after it are
            # unknowable. `break`, never `return`: the cells already checked must still fail
            # the test, and an early return would discard exactly the findings it collected.
            break
        # A cell that imports and then uses a name is not a defect, so its own bindings count
        # for itself as well as for the cells after it.
        own = _names_a_cell_defines(tree)
        missing = sorted(_names_a_cell_uses(tree) - known - own)
        if missing:
            problems.append(f"cell {index}: {', '.join(missing)}")
        known |= own
    assert not problems, f"{name} uses names it never imports: " + "; ".join(problems)


def bootstrap_cell() -> dict:
    """The Kaggle notebook's cell that finds and unpacks the attached project."""
    for cell in read_notebook("kaggle_stage1.ipynb")["cells"]:
        if cell["cell_type"] == "code" and "find_sources" in cell_source(cell):
            return cell
    raise AssertionError("the Kaggle notebook has no cell that unpacks the project")


def run_bootstrap(tmp_path: Path) -> dict:
    """Execute the real bootstrap cell against a simulated ``/kaggle`` tree."""
    working = tmp_path / "working"
    inputs = tmp_path / "input"
    working.mkdir(exist_ok=True)
    inputs.mkdir(exist_ok=True)
    source = cell_source(bootstrap_cell())
    source = source.replace("/kaggle/working", str(working)).replace("/kaggle/input", str(inputs))
    saved_path = list(sys.path)
    saved_cwd = os.getcwd()
    saved_module = sys.modules.pop("kaggle_helpers", None)
    namespace: dict = {}
    try:
        exec(compile(source, "bootstrap", "exec"), namespace)
    finally:
        sys.path[:] = saved_path
        os.chdir(saved_cwd)
        sys.modules.pop("kaggle_helpers", None)
        if saved_module is not None:
            sys.modules["kaggle_helpers"] = saved_module
    return namespace


def make_attached_project(inputs: Path) -> Path:
    """An attached dataset holding the project, markers and helper module included."""
    project = inputs / "lowlight-code" / "lowlight-restoration-detection"
    (project / "scripts").mkdir(parents=True)
    (project / "scripts" / "run_baseline.py").write_text("", encoding="utf-8")
    (project / "configs").mkdir()
    (project / "configs" / "stage1.yaml").write_text("stage: stage1\n", encoding="utf-8")
    (project / "notebooks").mkdir()
    for helper in ("colab_helpers.py", "kaggle_helpers.py"):
        (project / "notebooks" / helper).write_text(
            (NOTEBOOKS / helper).read_text(encoding="utf-8"), encoding="utf-8"
        )
    return project


def test_bootstrap_copies_an_extracted_dataset(tmp_path: Path) -> None:
    make_attached_project(tmp_path / "input")

    namespace = run_bootstrap(tmp_path)

    project = namespace["PROJECT"]
    assert (project / "scripts" / "run_baseline.py").is_file()
    assert (project / "configs" / "stage1.yaml").is_file()
    assert (project / "notebooks" / "kaggle_helpers.py").is_file()


def test_bootstrap_unzips_a_zip_dataset(tmp_path: Path) -> None:
    inputs = tmp_path / "input"
    project = make_attached_project(inputs)
    archive = inputs / "lowlight-code" / "lowlight-restoration-detection.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in sorted(project.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(project.parent))
    shutil.rmtree(project)

    namespace = run_bootstrap(tmp_path)

    assert (namespace["PROJECT"] / "configs" / "stage1.yaml").is_file()


def test_bootstrap_stops_when_nothing_is_attached(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Add Data"):
        run_bootstrap(tmp_path)


def test_the_kaggle_notebook_checks_the_gpu_before_it_does_anything_else() -> None:
    cells = read_notebook("kaggle_stage1.ipynb")["cells"]
    first_code = next(cell for cell in cells if cell["cell_type"] == "code")
    source = cell_source(first_code)
    assert "torch.cuda.is_available()" in source
    assert "raise RuntimeError" in source, "a missing GPU must stop the notebook, not warn"
    assert "Accelerator" in source, "the error has to say where the setting lives"


def test_bootstrap_prefers_the_exactly_named_project(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    inputs = tmp_path / "input"
    exact = make_attached_project(inputs)
    loose = inputs / "other-dataset" / "old-copy"
    loose.parent.mkdir(parents=True)
    shutil.copytree(exact, loose)

    run_bootstrap(tmp_path)

    assert str(exact) in capsys.readouterr().out


def test_bootstrap_refuses_to_choose_between_two_datasets(tmp_path: Path) -> None:
    inputs = tmp_path / "input"
    exact = make_attached_project(inputs)
    second = inputs / "old-output" / "lowlight-restoration-detection"
    second.parent.mkdir(parents=True)
    shutil.copytree(exact, second)

    with pytest.raises(RuntimeError, match="more than one attached copy"):
        run_bootstrap(tmp_path)


def test_bootstrap_accepts_a_zip_and_its_extracted_copy_in_one_dataset(tmp_path: Path) -> None:
    inputs = tmp_path / "input"
    project = make_attached_project(inputs)
    archive = inputs / "lowlight-code" / "lowlight-restoration-detection.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(project / "configs" / "stage1.yaml", "lowlight-restoration-detection/configs/stage1.yaml")

    namespace = run_bootstrap(tmp_path)

    assert (namespace["PROJECT"] / "scripts" / "run_baseline.py").is_file()


# --------------------------------------------------------------------------------------
# The clone cell: where the code comes from now. It is executed here from the notebook's
# own source against a real local repository, so the messages a student would see are the
# messages these tests check, and no network is touched.
# --------------------------------------------------------------------------------------


def load_colab_helpers() -> ModuleType:
    """Import ``notebooks/colab_helpers.py`` by path, whatever the working directory."""
    spec = importlib.util.spec_from_file_location("colab_helpers", NOTEBOOKS / "colab_helpers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["colab_helpers"] = module
    spec.loader.exec_module(module)
    return module


def git(*args: str, cwd: Path) -> None:
    """Run git the way a person would, with an identity so a commit is possible."""
    subprocess.run(
        ["git", "-c", "user.email=tests@example.invalid", "-c", "user.name=tests", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def make_repo(root: Path, *, with_pipeline: bool = True) -> Path:
    """A real git repository holding enough of the project for the clone cell to accept it.

    The real ``colab_helpers.py`` is copied in, because the cell imports it from the tree it
    has just cloned: a test repository without it would fail for the wrong reason.
    """
    work = root / "upstream"
    (work / "scripts").mkdir(parents=True)
    (work / "configs").mkdir(parents=True)
    (work / "notebooks").mkdir(parents=True)
    if with_pipeline:
        (work / "scripts" / "run_baseline.py").write_text("", encoding="utf-8")
    (work / "configs" / "stage1.yaml").write_text("stage: stage1\n", encoding="utf-8")
    shutil.copy2(NOTEBOOKS / "colab_helpers.py", work / "notebooks" / "colab_helpers.py")
    (work / "MARKER").write_text("commit-one", encoding="utf-8")
    git("init", "-q", cwd=work)
    git("add", "-A", cwd=work)
    git("commit", "-qm", "one", cwd=work)
    return work


def add_commit(work: Path, marker: str) -> None:
    (work / "MARKER").write_text(marker, encoding="utf-8")
    git("add", "-A", cwd=work)
    git("commit", "-qm", marker, cwd=work)


def clone_cell(name: str = "colab_stage1.ipynb") -> dict:
    """The Colab notebook's cell that clones the project."""
    for cell in read_notebook(name)["cells"]:
        if cell["cell_type"] == "code" and "git" in cell_source(cell) and "clone" in cell_source(cell):
            return cell
    raise AssertionError("the Colab notebook has no cell that clones the project")


def run_clone_cell(
    tmp_path: Path,
    url: str | None = None,
    token: str | None = None,
    notebook: str = "colab_stage1.ipynb",
    commit: str | None = None,
) -> dict:
    """Execute the real clone cell in a fresh interpreter, the way a Colab runtime would.

    A subprocess with ``-I`` is the honest simulation and the reason this test exists: no
    ``PYTHONPATH``, no user site, and nothing from this checkout on ``sys.path``. The cell has
    to bring the project's files down before it imports anything out of them, and a session
    that cannot import ``colab_helpers`` fails here instead of passing because this checkout
    happened to have a ``notebooks/`` directory on the path.

    Args:
        tmp_path: Where the simulated ``/content`` tree goes.
        url: The repository to clone instead of the real one. Defaults to the real URL.
        token: When given, a fake ``google.colab.userdata`` that returns it, so the private
            repository path (and what it does to ``.git/config``) is exercised end to end.
        notebook: Which notebook's clone cell to execute.
        commit: When given, the pinned commit in the cell is replaced with this one, so a
            cell that pins a commit of the real repository can be run against a local test
            repository.

    Returns:
        ``{returncode, stdout, stderr, PROJECT}``: the child's exit status and output, and the
        directory the cell would have cloned into.
    """
    content = tmp_path / "content"
    content.mkdir(parents=True, exist_ok=True)
    source = cell_source(clone_cell(notebook)).replace("/content", str(content))
    if url is not None:
        source = source.replace(
            "https://github.com/amirmn3m/lowlight-restoration-detection.git", url, 1
        )
    if commit is not None:
        pinned = re.search(r'COMMIT = "([0-9a-f]{40})"', source)
        assert pinned is not None, "the cell has no pinned commit to replace"
        source = source.replace(pinned.group(1), commit)
    if token is not None:
        # The cell reads its credential from Colab's secret store. The script's own directory
        # is the first entry on sys.path, so a package written there is what ``import`` finds.
        package = tmp_path / "google"
        (package / "colab").mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "colab" / "__init__.py").write_text(
            "class _UserData:\n"
            "    @staticmethod\n"
            "    def get(name):\n"
            "        return " + repr(token) + "\n"
            "\n"
            "userdata = _UserData()\n",
            encoding="utf-8",
        )
    script = tmp_path / "clone_cell.py"
    script.write_text(source, encoding="utf-8")
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    finished = subprocess.run(
        [sys.executable, "-I", str(script)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        env=environment,
    )
    return {
        "returncode": finished.returncode,
        "stdout": finished.stdout,
        "stderr": finished.stderr,
        "PROJECT": content / "lowlight-restoration-detection",
    }


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@needs_git
def test_the_clone_cell_clones_the_project_and_moves_there(tmp_path: Path) -> None:
    """A fresh runtime: nothing on the path, no checkout, and the cell still gets there."""
    work = make_repo(tmp_path)

    result = run_clone_cell(tmp_path, url=str(work))

    assert result["returncode"] == 0, result["stderr"]
    project = result["PROJECT"]
    assert (project / "scripts" / "run_baseline.py").is_file()
    assert (project / "MARKER").read_text(encoding="utf-8") == "commit-one"
    assert (project / ".git").is_dir()


@needs_git
def test_the_clone_cell_does_not_report_a_fresh_clone_as_discarded_edits(tmp_path: Path) -> None:
    """The first thing a new session prints must not accuse it of deleting 136 files."""
    work = make_repo(tmp_path)

    result = run_clone_cell(tmp_path, url=str(work))

    assert result["returncode"] == 0, result["stderr"]
    assert "discarded" not in result["stdout"], result["stdout"]


@needs_git
def test_the_clone_cell_records_the_commit_it_ran(tmp_path: Path) -> None:
    """A number is only traceable if the session says which commit produced it."""
    work = make_repo(tmp_path)

    result = run_clone_cell(tmp_path, url=str(work))

    assert result["returncode"] == 0, result["stderr"]
    record = json.loads(
        (result["PROJECT"] / "outputs" / "archive_source.json").read_text(encoding="utf-8")
    )
    assert record["source"] == "git"
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=work, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert record["commit"] == head
    assert record["dirty_files"] == 0
    assert record["discarded_edits"] == 0


@needs_git
def test_the_clone_cell_updates_to_the_new_commit_on_the_second_run(tmp_path: Path) -> None:
    """A session that runs the cell again gets the new code, not the copy it cloned first."""
    work = make_repo(tmp_path)
    first = run_clone_cell(tmp_path, url=str(work))
    assert first["returncode"] == 0, first["stderr"]
    add_commit(work, "commit-two")

    second = run_clone_cell(tmp_path, url=str(work))

    assert second["returncode"] == 0, second["stderr"]
    assert (second["PROJECT"] / "MARKER").read_text(encoding="utf-8") == "commit-two"
    assert "discarded" not in second["stdout"], second["stdout"]


@needs_git
def test_the_clone_cell_adopts_a_tree_left_by_the_zip_era(tmp_path: Path) -> None:
    """The 2 GB download must survive the migration: adopt the folder, do not delete it."""
    work = make_repo(tmp_path)
    project = tmp_path / "content" / "lowlight-restoration-detection"
    (project / "data" / "raw" / "lol").mkdir(parents=True)
    (project / "data" / "raw" / "lol" / "pair.png").write_bytes(b"downloaded data")
    (project / "scripts").mkdir(parents=True)
    (project / "scripts" / "run_baseline.py").write_text("", encoding="utf-8")

    result = run_clone_cell(tmp_path, url=str(work))

    assert result["returncode"] == 0, result["stderr"]
    assert "adopted" in result["stdout"], result["stdout"]
    kept = result["PROJECT"] / "data" / "raw" / "lol" / "pair.png"
    assert kept.read_bytes() == b"downloaded data"
    assert (result["PROJECT"] / "MARKER").read_text(encoding="utf-8") == "commit-one"
    assert (result["PROJECT"] / ".git").is_dir()


@pytest.mark.parametrize("name", ["colab_stage1.ipynb", "colab_continue.ipynb"])
@needs_git
def test_both_clone_cells_work_in_a_fresh_runtime_with_nothing_on_the_path(
    name: str, tmp_path: Path
) -> None:
    """Neither cell may depend on this checkout being importable, and neither may keep a token."""
    work = make_repo(tmp_path)
    secret = "ghp_" + "0" * 36

    result = run_clone_cell(tmp_path, url=str(work), token=secret, notebook=name)

    assert result["returncode"] == 0, result["stderr"]
    project = result["PROJECT"]
    assert (project / "MARKER").read_text(encoding="utf-8") == "commit-one"
    config = (project / ".git" / "config").read_text(encoding="utf-8")
    assert secret not in config
    assert "x-access-token" not in config
    assert secret not in result["stdout"] and secret not in result["stderr"]
    assert "discarded" not in result["stdout"], result["stdout"]


@needs_git
def test_a_token_never_lands_in_the_checkouts_git_config(tmp_path: Path) -> None:
    """The credential authenticates the clone; it is not copied into the checkout."""
    work = make_repo(tmp_path)
    secret = "ghp_" + "0" * 36

    result = run_clone_cell(tmp_path, url=str(work), token=secret)

    assert result["returncode"] == 0, result["stderr"]
    config = (result["PROJECT"] / ".git" / "config").read_text(encoding="utf-8")
    assert secret not in config
    assert "x-access-token" not in config
    assert "extraheader" not in config
    assert secret not in result["stdout"] and secret not in result["stderr"]


@needs_git
def test_the_clone_cell_stops_when_the_repository_is_not_the_project(tmp_path: Path) -> None:
    work = make_repo(tmp_path, with_pipeline=False)

    result = run_clone_cell(tmp_path, url=str(work))

    assert result["returncode"] != 0
    assert "does not hold the project" in result["stderr"]


@needs_git
def test_the_clone_cell_says_a_private_repository_needs_a_token(tmp_path: Path) -> None:
    """The failure a stranger meets first: no access, and the message has to name the fix."""
    missing = tmp_path / "no-such-repository"

    result = run_clone_cell(tmp_path, url=str(missing))

    assert result["returncode"] != 0
    assert "GITHUB_TOKEN" in result["stderr"]


def test_find_data_cache_recognises_the_archive_by_its_contents(tmp_path: Path) -> None:
    import tarfile

    helpers = load_colab_helpers()
    drive = tmp_path / "drive"
    archive = drive / "MyDrive" / "backups" / "prepared-data-2026.tar"
    archive.parent.mkdir(parents=True)
    payload = tmp_path / "payload"
    (payload / "data" / "processed").mkdir(parents=True)
    (payload / "data" / "processed" / "marker.txt").write_text("x", encoding="utf-8")
    with tarfile.open(archive, "w") as tar:
        tar.add(payload / "data", arcname="data")

    assert helpers.find_data_cache(drive) == archive


def test_the_results_folder_is_the_one_setting_and_has_no_default(tmp_path: Path) -> None:
    """Unset, the cell stops and names the cell to edit.

    The notebook used to look for a folder by its name and by what was inside it. A search
    cannot tell the folder this project writes from a folder somebody else shared with the
    account, and reading the second one means reusing a baseline cache measured on another
    split - a wrong number in a table, not a missing file. So the folder is named once, in
    one cell, and nothing guesses it.
    """
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="DRIVE_RESULTS_DIR"):
        helpers.results_folder(drive)
    with pytest.raises(RuntimeError, match="will not guess one"):
        helpers.results_folder(drive, "   ")


def test_the_results_folder_is_a_path_under_my_drive(tmp_path: Path) -> None:
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)

    assert helpers.results_folder(drive, "thesis-results") == drive / "thesis-results"
    assert helpers.results_folder(drive, "thesis/results") == drive / "thesis" / "results"


def test_the_results_folder_refuses_a_folder_id(tmp_path: Path) -> None:
    """A pasted id is the mistake this names: a path is never 33 characters of that alphabet."""
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)

    # Built rather than written out: a literal one would trip the gate that keeps ids out of the
    # tree, and this test is about the shape, not about any particular folder.
    pasted_id = "1" + "AbCdEfGhIjKlMnOpQrStUvWxYz012345"

    with pytest.raises(RuntimeError, match="folder id"):
        helpers.results_folder(drive, pasted_id)


@pytest.mark.parametrize("name", ["/content/drive/MyDrive/results", "../results", "a/../../b"])
def test_the_results_folder_refuses_a_path_that_leaves_my_drive(tmp_path: Path, name: str) -> None:
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)

    with pytest.raises(RuntimeError):
        helpers.results_folder(drive, name)


def test_the_results_folder_is_made_only_when_asked(tmp_path: Path) -> None:
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)
    folder = drive / "thesis" / "results"

    assert helpers.results_folder(drive, "thesis/results") == folder
    assert not folder.exists(), "reading the setting created a folder"

    assert helpers.results_folder(drive, "thesis/results", create=True) == folder
    assert folder.is_dir()


def test_the_results_folder_refuses_to_create_one_on_an_unmounted_drive(tmp_path: Path) -> None:
    """A plain folder at /content/drive/MyDrive takes the results and loses them with the session."""
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"

    with pytest.raises(RuntimeError, match="is not mounted"):
        helpers.results_folder(drive, "thesis-results", create=True)
    assert not drive.exists()


def test_the_copy_lands_in_the_configured_folder_and_nowhere_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end of the path the notebook actually takes: runs, the baseline cache, the record.

    A second folder with a familiar name sits beside the configured one, which is the case the
    search used to get wrong. Nothing may land in it.
    """
    helpers = load_colab_helpers()
    monkeypatch.setattr(helpers, "project_ready", lambda: tmp_path / "project")
    project = tmp_path / "project"
    (project / "outputs" / "runs" / "20261213-073612_stage2-ae").mkdir(parents=True)
    (project / "outputs" / "runs" / "20261213-073612_stage2-ae" / "results.json").write_text(
        "{}", encoding="utf-8"
    )
    (project / "outputs" / "cache" / "stage3-baseline" / "yolo26s-none").mkdir(parents=True)
    (project / "outputs" / "archive_source.json").write_text("{}", encoding="utf-8")
    drive = tmp_path / "drive" / "MyDrive"
    decoy = drive / "thesis-results-backup"
    decoy.mkdir(parents=True)

    target = helpers.copy_results_to_drive(project, drive, "thesis-results")

    assert target == drive / "thesis-results"
    assert (target / "20261213-073612_stage2-ae" / "results.json").is_file()
    assert (target / "cache" / "stage3-baseline" / "yolo26s-none").is_dir()
    assert (target / "archive_source.json").is_file()
    assert list(decoy.iterdir()) == [], "the copy went into a folder it was not given"


def test_the_copy_stops_when_the_folder_is_not_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers = load_colab_helpers()
    monkeypatch.delenv(helpers.RESULTS_DIR_ENV, raising=False)
    project = tmp_path / "project"
    (project / "outputs" / "runs" / "20261213-073612_stage2-ae").mkdir(parents=True)
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="DRIVE_RESULTS_DIR"):
        helpers.copy_results_to_drive(project, drive)


def test_the_setting_is_read_from_the_environment_when_no_name_is_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The configuration cell writes the environment; every later cell reads it there."""
    helpers = load_colab_helpers()
    drive = tmp_path / "drive" / "MyDrive"
    drive.mkdir(parents=True)
    monkeypatch.setenv(helpers.RESULTS_DIR_ENV, "  thesis-results  ")

    assert helpers.results_folder(drive) == drive / "thesis-results"


@pytest.mark.parametrize("name", NOTEBOOK_FILES)
def test_the_stage3_cell_measures_both_detectors_by_default(name: str) -> None:
    """Amir asked for both detectors without editing anything: the cell passes both names."""
    for cell in read_notebook(name)["cells"]:
        source = cell_source(cell)
        if "run_stage3.py" in source:
            assert '"--models", "yolo26s", "yolo11s"' in source
            return
    raise AssertionError(f"{name} has no cell that runs Stage 3")


def test_pip_install_names_a_missing_requirements_file(tmp_path: Path) -> None:
    helpers = load_colab_helpers()
    with pytest.raises(RuntimeError, match="no requirements file"):
        helpers.pip_install(tmp_path / "requirements-colab.txt")


def test_pip_install_stops_the_cell_when_pip_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A %pip line would print and carry on; the helper has to raise instead."""
    helpers = load_colab_helpers()
    requirements = tmp_path / "requirements-colab.txt"
    requirements.write_text("numpy==2.2.6\n", encoding="utf-8")

    def failing_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(
            args=["pip"], returncode=1, stdout="", stderr="ERROR: No matching distribution found for numpy"
        )

    monkeypatch.setattr(helpers, "subprocess", types.SimpleNamespace(run=failing_run))
    with pytest.raises(RuntimeError, match="could not install"):
        helpers.pip_install(requirements)


# --------------------------------------------------------------------------------------
# The full-grid notebook pins one commit. A pin that is stale is how a session runs code
# that predates the fixes it is meant to include, and the notebook says nothing about it.
# --------------------------------------------------------------------------------------

GRID_NOTEBOOK = "colab_full_grid.ipynb"


def grid_pin() -> str:
    """The commit ``colab_full_grid`` checks out, as its code cell states it."""
    for cell in read_notebook(GRID_NOTEBOOK)["cells"]:
        match = re.search(r'COMMIT = "([0-9a-f]{40})"', cell_source(cell))
        if match:
            return match.group(1)
    raise AssertionError("the grid notebook has no pinned commit")


@needs_git
def test_the_grid_notebook_pins_a_commit_this_repository_has_and_says_the_same_one_twice() -> None:
    """A pin nobody can resolve is a run that stops at section 1, and two copies can drift.

    The commit appears in the notebook's prose and in its code. A reader is told which commit
    the numbers came from, so the two have to be the same string, and the string has to be a
    commit of this repository rather than a typo, a foreign SHA or one that was force-pushed
    away.
    """
    pin = grid_pin()
    prose = " ".join(
        cell_source(cell)
        for cell in read_notebook(GRID_NOTEBOOK)["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert pin in prose, "the prose does not name the commit the code pins"
    assert len(re.findall(pin, prose)) == 1, "the prose names more than one commit"

    repository = Path(__file__).resolve().parents[1]
    resolved = subprocess.run(
        ["git", "cat-file", "-e", f"{pin}^{{commit}}"],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    assert resolved.returncode == 0, f"{pin} is not a commit in this repository"
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", pin, "HEAD"],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    assert ancestor.returncode == 0, f"{pin} is not in this branch's history"


@needs_git
def test_the_pinned_commit_carries_the_atomic_rename_the_drive_carry_relies_on() -> None:
    """The notebook says the pin must be at or after the atomic rename, so the pin is checked.

    ``copy_one`` renames into place on the Drive because the pinned trainer renames its own
    files into place; on a commit that writes checkpoints in place, the carry can publish a
    half-written file. That sentence was true of nothing while the pin was 84 commits old.
    """
    repository = Path(__file__).resolve().parents[1]
    pin = grid_pin()
    source = subprocess.run(
        ["git", "show", f"{pin}:src/logging_utils.py"],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    assert source.returncode == 0, source.stderr
    assert "def replace_file(" in source.stdout, (
        "the pinned commit has no atomic replace, so the Drive carry can publish a partial file"
    )


@needs_git
def test_the_grid_clone_cell_refuses_a_tree_with_local_edits(tmp_path: Path) -> None:
    """A checkout can succeed and leave a modified file behind, and the run would still claim the pin.

    ``git checkout`` keeps a local edit whose file does not differ between the two commits, so
    a tree can print the pinned commit and be running something else. The cell now checks.
    """
    work = make_repo(tmp_path)
    (work / "configs" / "stage2_strong_stable.yaml").write_text("stage: stage2\n", encoding="utf-8")
    (work / "requirements-colab.txt").write_text("torch==2.14.1\n", encoding="utf-8")
    (work / "run_grid.py").write_text("", encoding="utf-8")
    (work / "src").mkdir()
    (work / "src" / "__init__.py").write_text("", encoding="utf-8")
    git("add", "-A", cwd=work)
    git("commit", "-qm", "grid files", cwd=work)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=work, capture_output=True, text=True, check=True
    ).stdout.strip()

    first = run_clone_cell(tmp_path, url=str(work), notebook=GRID_NOTEBOOK, commit=head)
    assert first["returncode"] == 0, first["stderr"]
    assert head[:7] in first["stdout"], first["stdout"]

    (first["PROJECT"] / "MARKER").write_text("edited by hand", encoding="utf-8")
    second = run_clone_cell(tmp_path, url=str(work), notebook=GRID_NOTEBOOK, commit=head)

    assert second["returncode"] != 0
    assert "differ from" in second["stderr"], second["stderr"]
