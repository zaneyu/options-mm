"""B's configs (contracts, fees, grid) and the helpers that read them."""

import hashlib
from functools import lru_cache
from pathlib import Path

import pandas as pd
import volsurface
import yaml

from optmm import lock

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SIM_MODULES = "lock config flow fits market fair quote fill book attrib sim markouts runner".split()
YEAR_DAYS = 365


@lru_cache(maxsize=None)
def _yaml(name: str):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def tick_steps(currency: str) -> list[tuple[float, float]]:
    """Option tick grid as ``[(above_price, tick_size), ...]`` ascending, from ``configs/contracts.yaml``."""
    return [(float(a), float(t)) for a, t in _yaml("contracts")[currency.upper()]["options"]["tick_steps"]]


def Q(currency: str) -> float:
    """Quote size per side, and the hedge-band base ``Q_total``: 1 BTC or 10 ETH."""
    return float(_yaml("grid")["Q"][currency.upper()])


def grid() -> dict:
    return _yaml("grid")


def bucket(T: float) -> int:
    """Expiry bucket of a year fraction: 0 for (0, 7] d, 1 for (7, 30] d, 2 for (30, 120] d, -1 otherwise."""
    if not T > 0 or T > 120 / YEAR_DAYS:
        return -1
    if T <= 7 / YEAR_DAYS:
        return 0
    if T <= 30 / YEAR_DAYS:
        return 1
    return 2


def T_lt_2d(T: float) -> bool:
    """True below the scope's 2-day floor; T = 2 d is in scope (closed)."""
    return T < 2 / YEAR_DAYS


def option_maker_fee_coin(amount: float, price_coin: float, date) -> float:
    """Maker fee in coin: ``min(rate*amount, cap*price_coin*amount)`` under the regime in force on ``date``."""
    day = pd.Timestamp(date).date()
    live = [e for e in sorted(_yaml("fees"), key=lambda e: e["effective_from"]) if e["effective_from"] <= day]
    if not live:
        raise ValueError(f"no maker fee regime in force on {day}")
    r = live[-1]
    return min(r["option_maker"] * amount, r["option_cap"] * price_coin * amount)


def cache_dir(root=None, split: str = "design", currency: str = "BTC") -> Path:
    """``{root}/cache/{split}/{currency}``; ``root`` defaults to ``REPO_ROOT/results``."""
    base = Path(lock.REPO_ROOT) / "results" if root is None else Path(root)
    return base / "cache" / split / currency


def code_sha256() -> str:
    """Hash of the simulation modules, B's configs, A's ``src/volsurface`` and A's fees and contracts configs.

    Every file must exist (FileNotFoundError otherwise)."""
    a_root = Path(volsurface.__file__).resolve().parents[2]
    b_src = Path(__file__).resolve().parent
    files = [b_src / f"{m}.py" for m in SIM_MODULES]
    files += sorted(CONFIGS.glob("*.yaml"))
    files += sorted((a_root / "src" / "volsurface").rglob("*.py"))
    files += [a_root / "configs" / "fees.yaml", a_root / "configs" / "contracts.yaml"]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:  # a skipped file would let a code change go unseen by the manifest
        raise FileNotFoundError(f"code_sha256: missing {missing}")
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()
