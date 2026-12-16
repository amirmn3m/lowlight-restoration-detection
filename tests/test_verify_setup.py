"""The one-command setup check reports what it claims to report.

``scripts/verify_setup.py`` is the command a reader runs to see the delivery work before
trusting it, so the three things it must never do are the three tests below: forget a check,
report a status it did not measure, and exit 0 with a failure in the table.

Nothing here needs a GPU, the datasets or the network: the checks that do are the slow ones,
and the smoke run and the claim index are exercised by ``--full`` on a machine that has them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import load_script

ROOT = Path(__file__).resolve().parents[1]

#: Every check the delivery is verified by, in the order the report runs them. The names are
#: the report's own, so a check renamed in one place and not the other fails here.
EXPECTED = (
    "python",
    "torch",
    "opencv",
    "git",
    "configs",
    "recipe",
    "data",
    "data.lol",
    "data.exdark",
    "data.converted",
    "tests",
    "smoke",
    "claims",
)

#: The three the fast mode leaves out, because they take minutes rather than seconds.
SLOW = ("tests", "smoke", "claims")


@pytest.fixture(scope="module")
def script():
    return load_script("verify_setup")


def test_the_report_covers_every_check_in_order(script) -> None:
    """A check dropped from the list is a check nobody runs again."""
    assert tuple(check.name for check in script.CHECKS) == EXPECTED


def test_the_fast_mode_leaves_out_only_the_slow_checks(script) -> None:
    fast = tuple(check.name for check in script.selected(False))
    full = tuple(check.name for check in script.selected(True))
    assert full == EXPECTED
    assert fast == tuple(name for name in EXPECTED if name not in SLOW)


def test_every_check_reports_a_status_and_a_measured_value(script, tmp_path: Path) -> None:
    """Each check answers with one of the three statuses and the value it saw."""
    ctx = script.Context(project=ROOT, full=False, given_data_root=tmp_path / "no-data-here")
    for check in script.selected(False):
        result = check.run(ctx)
        assert result.name == check.name, f"{check.name} reported itself as {result.name}"
        assert result.status in {script.PASS, script.FAIL, script.SKIP}, result.status
        assert result.detail, f"{check.name} reported no measured value"


def test_a_failure_carries_what_to_do_about_it(script, tmp_path: Path) -> None:
    """A FAIL line without a fix leaves the reader where the failure found them."""
    ctx = script.Context(project=ROOT, full=False, given_data_root=tmp_path / "no-data-here")
    for check in script.selected(False):
        result = check.run(ctx)
        if result.status == script.FAIL:
            assert result.fix, f"{check.name} failed without saying what to do"


def test_a_missing_data_directory_skips_the_data_checks(script, tmp_path: Path) -> None:
    """A fresh clone has downloaded nothing; that is a skip, not a failure of the delivery."""
    missing = tmp_path / "not-downloaded"
    ctx = script.Context(project=ROOT, full=False, given_data_root=missing)
    assert script.check_configs(ctx).status == script.PASS
    data = script.check_data_root(ctx)
    assert data.status == script.SKIP
    assert "not been downloaded" in data.detail
    assert str(missing) in data.detail
    for check in (script.check_data_lol, script.check_data_exdark, script.check_data_converted):
        result = check(ctx)
        assert result.status == script.SKIP, f"{check.__name__} reported {result.status}"
        assert result.detail


def test_a_failing_check_makes_the_exit_code_non_zero(script) -> None:
    """The whole point of the command: the exit status is the verdict."""

    def broken(ctx) -> object:
        return script.Result("pretend", script.FAIL, "measured 1, expected 2", "set it to 2")

    printed: list[str] = []
    code = script.run(
        [script.Check("pretend", broken)],
        script.Context(project=ROOT, full=False),
        say=printed.append,
    )
    assert code == 1
    text = "\n".join(printed)
    assert "FAIL  pretend" in text
    assert "measured 1, expected 2" in text
    assert "-> set it to 2" in text
    assert "1 failed" in text


def test_a_passing_check_exits_zero_and_says_so(script) -> None:
    """A skip is not a failure, and the summary says which of the two it counted."""

    def fine(ctx) -> object:
        return script.Result("pretend", script.PASS, "everything measured as expected")

    def absent(ctx) -> object:
        return script.Result("pretend.skip", script.SKIP, "the thing is not on this machine")

    printed: list[str] = []
    code = script.run(
        [script.Check("pretend", fine), script.Check("pretend.skip", absent)],
        script.Context(project=ROOT, full=False),
        say=printed.append,
    )
    assert code == 0
    assert printed[-1] == "1 passed, 0 failed, 1 skipped: every check that ran passed; the skipped ones are named above."


def test_a_check_that_crashes_is_a_failed_check(script) -> None:
    """A check with a bug in it must not take the report down with a traceback."""

    def raises(ctx) -> object:
        raise RuntimeError("the check itself is broken")

    printed: list[str] = []
    code = script.run(
        [script.Check("pretend", raises)],
        script.Context(project=ROOT, full=False),
        say=printed.append,
    )
    assert code == 1
    assert "FAIL  pretend" in "\n".join(printed)
    assert "RuntimeError" in "\n".join(printed)


def test_the_summary_counts_every_result(script) -> None:
    results = [
        script.Result("a", script.PASS, ""),
        script.Result("b", script.PASS, ""),
        script.Result("c", script.SKIP, ""),
        script.Result("d", script.FAIL, "", "fix it"),
    ]
    assert script.summarise(results) == "2 passed, 1 failed, 1 skipped: not ready - fix the FAIL line(s) above."


def test_the_claim_index_is_skipped_when_the_smoke_run_did_not_finish(script, tmp_path: Path) -> None:
    """The index reads what the smoke wrote; without it there is nothing to read, not a failure."""
    ctx = script.Context(project=ROOT, full=True, given_data_root=tmp_path / "no-data-here")
    result = script.check_claim_index(ctx)
    assert result.status == script.SKIP
    assert "smoke run did not finish" in result.detail
