import pytest

from optmm import config
from optmm.config import T_lt_2d, bucket, option_maker_fee_coin, tick_steps


def test_maker_fee_cap():
    assert option_maker_fee_coin(1.0, 0.0001, "2025-06-01") == pytest.approx(0.125 * 0.0001)
    assert option_maker_fee_coin(1.0, 0.05, "2025-06-01") == pytest.approx(0.0003)


def test_tick_steps():
    assert tick_steps("BTC") == tick_steps("ETH") == [(0.0, 0.0001), (0.005, 0.0005)]


@pytest.mark.parametrize("d,b", [(0.5, 0), (7, 0), (7.5, 1), (30, 1), (120, 2), (121, -1), (0, -1)])
def test_bucket_edges(d, b):
    assert bucket(d / 365) == b


def test_scope_closed_at_2d():
    assert T_lt_2d(1.99 / 365) and not T_lt_2d(2 / 365)


def test_Q_and_grid():
    assert config.Q("BTC") == 1 and config.Q("ETH") == 10
    g = config.grid()["grid"]
    assert len(g["fair"]) * len(g["h_vol_points"]) * len(g["kappa_vol_points"]) * len(g["b"]) == 54


def test_cache_dir(tmp_path):
    assert config.cache_dir(tmp_path, "design", "BTC") == tmp_path / "cache" / "design" / "BTC"
    assert config.cache_dir(None, "holdout", "ETH").parts[-4:] == ("results", "cache", "holdout", "ETH")


def test_code_sha256_stable_and_sensitive(monkeypatch, tmp_path):
    a = config.code_sha256()
    assert a == config.code_sha256() and len(a) == 64
    (tmp_path / "x.yaml").write_text("x")
    monkeypatch.setattr(config, "CONFIGS", tmp_path)
    assert config.code_sha256() != a
