"""Shared fixtures."""

import subprocess

import pytest
from volsurface import periods

from optmm import lock


@pytest.fixture
def b_locked(tmp_path, monkeypatch):
    """B repo root with no HOLDOUT_UNLOCK."""
    monkeypatch.setattr(lock, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def b_unlocked(tmp_path, monkeypatch):
    """B repo root containing HOLDOUT_UNLOCK."""
    (tmp_path / lock.UNLOCK_FILE).write_text("0" * 40 + "\n2026-12-19T00:00:00+00:00\n")
    monkeypatch.setattr(lock, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def a_locked(monkeypatch):
    """A's lock reports locked."""
    monkeypatch.setattr(periods, "is_unlocked", lambda root=None: False)


@pytest.fixture
def store_root(tmp_path, monkeypatch):
    """A's store reads from tmp_path, a synthetic store (``OPTMM_SYNTHETIC_STORE=1`` lets run_holdout's smoke run)."""
    monkeypatch.setenv("VOLSURFACE_DATA", str(tmp_path))
    monkeypatch.setenv("OPTMM_SYNTHETIC_STORE", "1")
    return tmp_path


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.strip()


@pytest.fixture
def git_repo():
    """Factory: ``git_repo(path, commits=[names])`` makes a repo with one commit per file, in order.

    A HOLDOUT_UNLOCK file records the last PREREGISTRATION.md commit so far, or zeros if there is none.
    """

    def make(path, commits):
        _git(path, "init", "-q")
        (path / "README.md").write_text("x")
        _git(path, "add", "README.md")
        _git(path, "commit", "-m", "init")
        prereg = "0" * 40
        for i, name in enumerate(commits):
            (path / name).write_text(prereg + "\n" if name == lock.UNLOCK_FILE else f"{name} {i}\n")
            _git(path, "add", name)
            _git(path, "commit", "-m", f"add {name}")
            if name == "PREREGISTRATION.md":
                prereg = _git(path, "rev-parse", "HEAD")
        return path

    return make
