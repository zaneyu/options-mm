import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from volsurface import periods

from optmm.lock import (
    DESIGN_END, DESIGN_START, BLocked, check, is_unlocked, split_end, split_of, days,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_holdout_refused_even_if_A_unlocked(b_locked, monkeypatch):
    monkeypatch.setattr(periods, "is_unlocked", lambda root=None: True)
    with pytest.raises(BLocked):
        check(ts("2025-12-01"), ts("2025-12-01 01:00"))


def test_design_end_inclusive(b_locked):
    check(DESIGN_START, DESIGN_END)


def test_horizon_past_split_refused(b_locked):
    with pytest.raises(BLocked):
        check(ts("2025-11-30 23:00"), ts("2025-12-01"))


def test_unlocked_allows_forward(b_unlocked):
    assert is_unlocked()
    check(ts("2026-12-19"), ts("2026-12-20"))


def test_blocked_is_a_holdout_locked():
    assert issubclass(BLocked, periods.HoldoutLocked)


@pytest.mark.parametrize("d,s", [("2025-11-30", "design"), ("2025-12-01", "holdout"),
                                 ("2026-11-30", "holdout"), ("2026-12-01", "forward")])
def test_split_of(d, s):
    assert split_of(ts(d)) == s


def test_forward_split_end_needs_last():
    with pytest.raises(ValueError):
        split_end("forward")
    assert split_end("forward", last=ts("2026-12-18")) == ts("2026-12-18 23:59:59")


def test_days():
    d = days("design")
    assert d[0] == ts("2024-12-01") and d[-1] == ts("2025-11-30") and len(d) == 365
    assert len(days("holdout")) == 365
    assert days("forward", last=ts("2026-12-03")) == [ts("2026-12-01"), ts("2026-12-02"), ts("2026-12-03")]


def test_unlock_before_prereg_fails(tmp_path, git_repo):
    repo = git_repo(tmp_path, commits=["HOLDOUT_UNLOCK", "PREREGISTRATION.md"])
    assert load_script("check_unlock_order").main(repo) == 1  # unlock committed first


def test_prereg_then_unlock_passes(tmp_path, git_repo):
    repo = git_repo(tmp_path, commits=["PREREGISTRATION.md", "HOLDOUT_UNLOCK"])
    assert load_script("check_unlock_order").main(repo) == 0


def test_unlock_script_refuses_without_prereg(tmp_path, git_repo):
    repo = git_repo(tmp_path, commits=[])
    assert load_script("unlock_holdout").main(repo) == 1
    assert not (repo / "HOLDOUT_UNLOCK").exists()
