"""``scripts/daynight_eval_variants.py`` のテスト（合成データ）。"""

from __future__ import annotations

import doctest
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_module(name: str) -> ModuleType:
    """スクリプトをモジュールとして読み込む（``scripts/`` を import パスに足す）。

    Args:
        name (str): スクリプト名（拡張子なし）。

    Returns:
        ModuleType: 読み込んだモジュール。
    """
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dv = _load_module("daynight_eval_variants")


def test_doctests() -> None:
    """モジュールの Examples がすべて通る。"""
    res = doctest.testmod(dv, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert res.failed == 0
    assert res.attempted > 20


def test_fama_macbeth_groups_match_dummies() -> None:
    """グループ内の平均除去はダミー変数入りの OLS と同じ係数になる。"""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2020-01-31", periods=2, freq="M")
    n = 120
    g = pd.DataFrame(np.tile(np.repeat([1.0, 2.0, 3.0], n // 3), (2, 1)), index=idx)
    x = pd.DataFrame(rng.normal(size=(2, n)), index=idx)
    y = 0.3 * x + g * 0.5 + 0.01 * rng.normal(size=(2, n))
    b = dv.fama_macbeth(y, {"x": x}, groups=g)
    row = 0
    d = pd.get_dummies(g.iloc[row]).astype(float).to_numpy()
    a = np.column_stack([x.iloc[row].to_numpy(), d])
    ref = np.linalg.lstsq(a, y.iloc[row].to_numpy(), rcond=None)[0][0]
    assert b["x"].iloc[row] == pytest.approx(ref, abs=1e-10)


def test_quantile_spreads_mask_and_top_ew() -> None:
    """マスク外の銘柄は使わず、``top_ew`` は Q5 − マスク内の等ウェイト平均。"""
    idx = pd.date_range("2020-01-31", periods=1, freq="M")
    s = pd.DataFrame([np.arange(10.0)], index=idx)
    f = s / 100
    mask = pd.DataFrame([[1.0] * 5 + [np.nan] * 5], index=idx)
    q = dv.quantile_spreads(s, f, mask, n_q=5, min_n=5)
    assert q["Q5"].iloc[0] == pytest.approx(0.04)
    assert q["top_ew"].iloc[0] == pytest.approx(0.04 - 0.02)


def test_window_signal_matches_rolling_sum() -> None:
    """日数が足りていれば窓の和、足りなければ NaN。"""
    idx = pd.date_range("2020-01-31", periods=5, freq="M")
    s = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
    n = pd.DataFrame({"A": [20.0, 20.0, 20.0, 0.0, 20.0]}, index=idx)
    d = pd.Series(20.0, index=idx)
    out = dv.window_signal(s, n, d, skip=1, length=2, min_frac=0.6)
    assert np.isnan(out["A"].iloc[1])
    assert out["A"].iloc[3] == pytest.approx(5.0)
    assert np.isnan(out["A"].iloc[4])  # 月 3・4 の日数 20 < 40 × 0.6


def test_post_month_sum_skips_weekend_month_end() -> None:
    """月末が週末でも、翌営業日は翌月の最初の営業日になる。"""
    days = pd.bdate_range("2020-02-26", "2020-03-04")  # 2020-02-29 は土曜
    x = pd.DataFrame({"A": np.arange(len(days), dtype=float)}, index=days)
    out = dv.post_month_sum(x, pd.DatetimeIndex(["2020-02-29"]), first=1, n_days=1)
    assert out["A"].iloc[0] == x.loc["2020-03-02", "A"]


def test_information_discreteness_sign() -> None:
    """上昇した銘柄で上昇日が多いほど ID は小さい（連続的）。"""
    pret = pd.DataFrame({"A": [0.2], "B": [0.2]})
    npos = pd.DataFrame({"A": [150.0], "B": [110.0]})
    nneg = pd.DataFrame({"A": [80.0], "B": [120.0]})
    nobs = pd.DataFrame({"A": [240.0], "B": [240.0]})
    idd = dv.information_discreteness(pret, npos, nneg, nobs)
    assert idd["A"].iloc[0] < idd["B"].iloc[0]


def test_vwap_split_drops_out_of_range() -> None:
    """VWAP が高値・安値の外の日は欠損。"""
    idx = pd.bdate_range("2020-01-01", periods=2)

    def f(*v: float) -> pd.DataFrame:
        return pd.DataFrame({"A": list(v)}, index=idx)

    d = dv.vwap_split(
        f(100.0, 100.0),
        f(110.0, 110.0),
        f(104.0, 130.0),
        f(111.0, 111.0),
        f(99.0, 99.0),
        f(True, True),
    )
    assert d["ok"]["A"].tolist() == [True, False]
    assert np.isnan(d["early"]["A"].iloc[1])


def test_trade_flows_and_bh_by_family() -> None:
    """売買の流れと族ごとの BH。"""
    m = pd.DataFrame({"A": [True, True, False], "B": [False, True, True]})
    buys, sells = dv.trade_flows(m)
    assert buys["B"].tolist() == [False, True, False]
    assert sells["A"].tolist() == [False, False, True]
    t = pd.DataFrame({"p": [0.01, 0.02, 0.5], "family": ["a", "a", "b"]})
    q = dv.bh_by_family(t)
    assert q.tolist() == pytest.approx([0.02, 0.02, 0.5])
