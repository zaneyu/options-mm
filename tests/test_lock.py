import hashlib
import importlib.util
import json
import subprocess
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


# ---------------------------------------------------------------- B's unlock wrapper pins frozen.json and the code

def _commit(repo, *paths):
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*g, "add", *paths], cwd=repo, check=True, capture_output=True)
    subprocess.run([*g, "commit", "-qm", "c"], cwd=repo, check=True, capture_output=True)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prereg_repo(path, git_repo, code="c0de" * 16):
    """A B repo with frozen.json (pinning ``design_code_sha256``), both sizing.csv files and a prereg whose line
    holds frozen.json's sha, all committed."""
    repo = git_repo(path, commits=[])
    fz = repo / "results" / "design" / "BTC" / "frozen.json"
    for cur in ("BTC", "ETH"):
        (repo / "results" / "design" / cur).mkdir(parents=True)
        (repo / "results" / "design" / cur / "sizing.csv").write_text(f"name,value\nQ,{cur}\n")
    fz.write_text(json.dumps({"chosen": "x", **({"design_code_sha256": code} if code else {})}) + "\n")
    (repo / "PREREGISTRATION.md").write_text(f"# Prereg\n\nfrozen.json sha256: {_sha(fz)}\n")
    _commit(repo, "results", "PREREGISTRATION.md")
    return repo, fz


def test_unlock_pins_frozen_and_code(tmp_path, git_repo):
    repo, fz = prereg_repo(tmp_path, git_repo)
    u = load_script("unlock_holdout")
    assert u.main(repo) == 0
    lines = (repo / "HOLDOUT_UNLOCK").read_text().splitlines()
    assert len(lines) == 4 and lines[2] == f"frozen.json sha256: {_sha(fz)}" and lines[3] == "design_code_sha256: " + "c0de" * 16
    rec = u.parse((repo / "HOLDOUT_UNLOCK").read_text())
    assert rec["frozen_sha256"] == _sha(fz) and rec["design_code_sha256"] == "c0de" * 16 and rec["prereg_commit"] == lines[0]
    _commit(repo, "HOLDOUT_UNLOCK")
    assert load_script("check_unlock_order").main(repo) == 0  # A's order check still reads line 1
    assert u.parse("0" * 40 + "\n2026-12-19T00:00:00+00:00\n") is None  # A's two-line format pins nothing


@pytest.mark.parametrize("bad", ["dirty_frozen", "dirty_prereg", "untracked_eth_sizing", "dirty_btc_sizing",
                                 "wrong_sha", "two_sha_lines", "no_code"])
def test_unlock_refuses_unpinned(tmp_path, git_repo, bad):
    repo, fz = prereg_repo(tmp_path, git_repo, code=None if bad == "no_code" else "c0de" * 16)
    p = repo / "PREREGISTRATION.md"
    if bad == "dirty_frozen":
        fz.write_text('{"chosen": "y"}\n')
    elif bad == "dirty_prereg":
        p.write_text(p.read_text() + "edited\n")
    elif bad == "untracked_eth_sizing":
        subprocess.run(["git", "rm", "-q", "--cached", "results/design/ETH/sizing.csv"], cwd=repo, check=True)
        _commit(repo, "PREREGISTRATION.md")  # commits the removal; the file stays, untracked
    elif bad == "dirty_btc_sizing":
        (repo / "results" / "design" / "BTC" / "sizing.csv").write_text("name,value\nQ,2\n")
    elif bad == "wrong_sha":
        p.write_text("frozen.json sha256: " + "ab" * 32 + "\n")
        _commit(repo, "PREREGISTRATION.md")
    elif bad == "two_sha_lines":
        p.write_text(p.read_text() + "frozen.json sha256: " + "ab" * 32 + "\n")
        _commit(repo, "PREREGISTRATION.md")
    assert load_script("unlock_holdout").main(repo) == 1
    assert not (repo / "HOLDOUT_UNLOCK").exists()
