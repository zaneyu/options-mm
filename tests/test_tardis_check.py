"""The historical-quote check on made-up quotes (the licence bars fixtures cut from the real files)."""

import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "tardis_check", Path(__file__).resolve().parents[1] / "scripts" / "tardis_check.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

T0 = int(pd.Timestamp("2025-12-01 10:00", tz="UTC").value // 1_000_000)


def _fills(*rows):
    return pd.DataFrame(rows, columns=["t_ms", "inst", "our_side", "price"]).assign(
        S=50_000.0, qty=0.1, fee=1e-5, edge_ref=5.0, kind="maker")


def _quotes(*rows):
    q = pd.DataFrame(rows, columns=["ms", "inst", "bid", "ask"])
    return q.assign(ts=(q["ms"] * 1000).astype("int64")).sort_values("ts", ignore_index=True)[["ts", "inst", "bid", "ask"]]


def test_uses_the_last_quote_strictly_before_the_print():
    q = _quotes((T0 - 500, "A", 0.010, 0.012), (T0, "A", 0.030, 0.032), (T0 - 100, "B", 0.5, 0.6))
    v = tc.value_fills(_fills((T0, "A", 1, 0.010), (T0, "A", -1, 0.010)), q)
    assert v["edge_book"].tolist() == pytest.approx([5.0, -5.0])  # mid 0.011, 0.001 * 50,000 * 0.1
    assert v["age_s"].iloc[0] == pytest.approx(0.5)


def test_markouts_read_the_later_book_and_stop_at_midnight():
    late = (T0 // tc.DAY_MS + 1) * tc.DAY_MS - 90_000
    q = _quotes((T0 - 1, "A", 0.010, 0.012), (T0 + 30_000, "A", 0.014, 0.016), (T0 + 200_000, "A", 0.006, 0.008))
    v = tc.value_fills(_fills((T0, "A", 1, 0.010), (late, "A", 1, 0.006)), q)
    assert v["mark_60s"].tolist() == pytest.approx([25.0, 5.0])
    assert v["mark_300s"].iloc[0] == pytest.approx(-15.0) and np.isnan(v["mark_300s"].iloc[1])


def test_missing_or_one_sided_books_are_left_out():
    """The last book counts, even if an earlier one had both sides."""
    q = _quotes((T0 + 1, "A", 0.010, 0.012), (T0 - 9, "B", 0.010, 0.012), (T0 - 1, "B", np.nan, 0.012))
    v = tc.value_fills(_fills((T0, "A", 1, 0.01), (T0, "B", 1, 0.01), (T0, "C", 1, 0.01)), q)
    assert v["edge_book"].isna().all() and v["place"].isna().all()
    assert tc.summarise(v.assign(day="d")) == {"n_fills": 3, "n": 0, "n_days": 0}


def test_place_in_the_book_for_both_sides():
    q = _quotes((T0 - 1, "A", 0.010, 0.012))
    buys = [(T0, "A", 1, p) for p in (0.009, 0.010, 0.011, 0.012)]
    sells = [(T0, "A", -1, p) for p in (0.013, 0.012, 0.011, 0.010)]
    want = ["behind", "at_touch", "inside", "through_far_touch"]
    assert tc.value_fills(_fills(*buys, *sells), q)["place"].tolist() == want * 2


def test_place_allows_for_float_prices_and_skips_crossed_fills():
    q = _quotes((T0 - 1, "A", 0.0003, 0.0006))
    assert 3 * 1e-4 != 0.0003 and 6 * 1e-4 != 0.0006
    f = _fills((T0, "A", 1, 3 * 1e-4), (T0, "A", 1, 6 * 1e-4), (T0, "A", -1, 6 * 1e-4), (T0, "A", -1, 3 * 1e-4))
    assert tc.value_fills(f, q)["place"].tolist() == ["at_touch", "through_far_touch"] * 2
    v = tc.value_fills(f.assign(kind="crossed"), q)
    assert v["place"].isna().all() and v["edge_book"].notna().all()


def test_intervals_resample_days():
    v = pd.DataFrame({"day": ["a"] * 30 + ["b"] * 30, "edge_book": [1.0] * 30 + [3.0] * 30, "edge_ref": 4.0,
                      "fee": 0.0, "S": 1.0, "mark_60s": np.nan, "mark_300s": 1.0, "place": "inside", "age_s": 1.0})
    s = tc.summarise(v, reps=2000)
    assert (s["n"], s["n_days"], s["edge_book"]["mean"], s["edge_book"]["ci"]) == (60, 2, 2.0, [1.0, 3.0])
    assert s["gap"]["mean"] == 2.0 and s["mark_60s"]["n"] == 0


def test_read_quotes_keeps_the_wanted_symbols_and_blanks_empty_sides(tmp_path):
    f = tmp_path / "q.csv.gz"
    f.write_bytes(gzip.compress(b"exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n"
                                b"deribit,A,2000,2001,1,0.02,0.01,1\nderibit,Z,1500,1501,1,0.02,0.01,1\n"
                                b"deribit,A,1000,1001,1,0.03,,\nderibit,A,3000,3001,0,0,0.01,1\n"))
    q = tc.read_quotes(f, {"A"})
    assert q["ts"].tolist() == [1000, 2000, 3000] and set(q["inst"]) == {"A"}
    assert q["bid"].isna().tolist() == [True, False, False] and q["ask"].isna().tolist() == [False, False, True]


def test_days_and_store(monkeypatch):
    assert len(tc.DAYS) == 24 and sum(tc.split(d) == "holdout" for d in tc.DAYS) == 12
    monkeypatch.setenv("TARDIS_DATA", str(tc.REPO / "data"))
    with pytest.raises(RuntimeError, match="inside the repository"):
        tc.store()
