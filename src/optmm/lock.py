"""B's own split dates and holdout lock. Everything is UTC.

A's lock no longer protects anything (A's HOLDOUT_UNLOCK exists), so B refuses holdout and forward dates itself,
whatever A says, until B's own HOLDOUT_UNLOCK exists at the repo root.
"""

from pathlib import Path
from typing import Literal

import pandas as pd
from volsurface import periods

REPO_ROOT = Path(__file__).resolve().parents[2]
UNLOCK_FILE = "HOLDOUT_UNLOCK"

DESIGN_START = pd.Timestamp("2024-12-01", tz="UTC")
DESIGN_END = pd.Timestamp("2025-11-30 23:59:59", tz="UTC")
HOLDOUT_START = pd.Timestamp("2025-12-01", tz="UTC")
HOLDOUT_END = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")
FORWARD_START = pd.Timestamp("2026-12-01", tz="UTC")
RECORDER_START = pd.Timestamp("2026-12-19", tz="UTC")

_STARTS = {"design": DESIGN_START, "holdout": HOLDOUT_START, "forward": FORWARD_START}


class BLocked(periods.HoldoutLocked):
    """Raised when B is asked for holdout or forward dates before B's HOLDOUT_UNLOCK exists."""


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def is_unlocked() -> bool:
    """True only if HOLDOUT_UNLOCK exists at B's repo root (A's lock is never consulted)."""
    return (Path(REPO_ROOT) / UNLOCK_FILE).exists()


def check(start, end) -> None:
    """Raise BLocked unless unlocked, when ``start`` is in the holdout or later or ``end`` is past the design end."""
    s, e = _utc(start), _utc(end)
    if is_unlocked():
        return
    if s >= HOLDOUT_START or e > DESIGN_END:
        raise BLocked(
            f"window {s} -> {e} touches the holdout or later; B's HOLDOUT_UNLOCK is absent "
            "(run scripts/unlock_holdout.py after committing PREREGISTRATION.md)"
        )


def split_of(day) -> Literal["design", "holdout", "forward"]:
    """Split of a UTC date: design to 2025-11-30, holdout to 2026-11-30, forward after."""
    d = _utc(day).normalize()
    if d < HOLDOUT_START:
        return "design"
    if d < FORWARD_START:
        return "holdout"
    return "forward"


def split_end(split: str, last=None) -> pd.Timestamp:
    """Last instant of a split. Forward has no end: it needs ``last`` (a day) and returns that day's 23:59:59."""
    if split == "design":
        return DESIGN_END
    if split == "holdout":
        return HOLDOUT_END
    if split == "forward":
        if last is None:
            raise ValueError("the forward split has no end: pass last=<day>")
        return _utc(last).normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)
    raise ValueError(f"unknown split {split!r}")


def days(split: str, last=None) -> list[pd.Timestamp]:
    """Every UTC day of a split, as midnight Timestamps."""
    return list(pd.date_range(_STARTS[split], split_end(split, last).normalize(), freq="D"))
