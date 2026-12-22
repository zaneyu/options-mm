"""The second forward check's own arithmetic: the interpolated mid, its gaps, the hour bootstrap and the reading."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "forward_extension", Path(__file__).resolve().parents[1] / "scripts" / "forward_extension.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)

T0, P = 1_797_700_200_000 // 300_000 * 300_000, 300_000


def _book(*rows):
    return pd.DataFrame(rows, columns=["ts", "instrument_name", "bid_price", "ask_price"])


def _fills(*rows):
    f = pd.DataFrame(rows, columns=["t_ms", "inst", "our_side", "price"])
    return f.assign(S=50_000.0, qty=0.1, fee=1e-5, edge_ref=5.0)


BOOK = _book((T0, "A", 0.010, 0.012), (T0 + P, "A", 0.014, 0.016), (T0, "B", np.nan, 0.02), (T0 + P, "B", 0.01, 0.02))


def test_mid_is_interpolated_at_the_fill_time_and_signed_by_side():
    e = fx.edge_vs_book(_fills((T0 + P // 4, "A", 1, 0.010), (T0 + P // 4, "A", -1, 0.010)), BOOK)
    assert e["mid"].tolist() == pytest.approx([0.012, 0.012])  # 0.011 + 0.25 * 0.004
    assert e["edge_book"].tolist() == pytest.approx([10.0, -10.0])  # 0.002 * 50,000 * 0.1
    assert e["edge_before"].iloc[0] == pytest.approx(5.0) and e["edge_after"].iloc[0] == pytest.approx(25.0)


def test_one_sided_stale_or_missing_snapshots_leave_the_fill_out():
    e = fx.edge_vs_book(_fills((T0 + 1, "B", 1, 0.01), (T0 + P + 1, "A", 1, 0.01), (T0 - 1, "A", 1, 0.01),
                               (T0 + 1, "C", 1, 0.01)), BOOK)
    assert e["edge_book"].isna().all()
    assert fx.edge_summary(e) == {"n_fills": 4, "n": 0, "n_hours": 0}


def test_a_fill_on_a_snapshot_time_uses_that_snapshot():
    e = fx.edge_vs_book(_fills((T0, "A", 1, 0.010)), BOOK)
    assert e["mid"].iloc[0] == pytest.approx(0.011)


def test_order_and_rows_are_kept():
    f = _fills((T0 + 9, "A", 1, 0.01), (T0 + 3, "C", 1, 0.02), (T0 + 5, "A", 1, 0.03))
    assert fx.edge_vs_book(f, BOOK)["price"].tolist() == [0.01, 0.02, 0.03]


def test_bootstrap_resamples_hours_not_fills():
    """Ten identical fills in each of two hours: the interval spans the two hour means, however many fills."""
    h = fx.HOUR_MS
    d = pd.DataFrame({"t_ms": [T0] * 10 + [T0 + 2 * h] * 10, "edge_book": [1.0] * 10 + [3.0] * 10, "edge_ref": 4.0,
                      "edge_before": 1.0, "edge_after": 1.0, "fee": 0.0, "S": 1.0})
    s = fx.edge_summary(d, reps=2000)
    assert (s["n"], s["n_hours"], s["edge_book_mean"], s["offset_mean"]) == (20, 2, 2.0, 2.0)
    assert s["edge_book_ci"] == [1.0, 3.0]


def test_verdict():
    assert [fx.verdict(c) for c in ([0.1, 2], [-2, -0.1], [-1, 1])] == ["positive", "negative", "unresolved"]
