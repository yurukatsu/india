"""``scripts/factor_timing.py`` のテスト（合成データ）。"""

from __future__ import annotations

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


ft = _load_module("factor_timing")


def _months(n: int, start: str = "2008-01-31") -> pd.DatetimeIndex:
    """月末の暦日。

    Args:
        n (int): 月数。
        start (str): 最初の月末。

    Returns:
        pd.DatetimeIndex: 月末。
    """
    return pd.date_range(start, periods=n, freq="M")


# ---------------------------------------------------------------------------- PLS


def test_pls1_first_component_is_covariance_direction() -> None:
    """1 成分の係数は :math:`v_1 (v_1'X'Xv_1)^{-1} v_1'X'y`（論文の閉形式）。"""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 5))
    X -= X.mean(0)
    y = X @ rng.normal(size=5) + rng.normal(size=300)
    y -= y.mean()
    v = X.T @ y
    v /= np.linalg.norm(v)
    z = X @ v
    expected = v * (z @ y) / (z @ z)
    np.testing.assert_allclose(ft.pls1_coefficients(X, y, 1), expected, rtol=1e-10)


def test_pls_full_rank_equals_ols() -> None:
    """成分数 = 列数なら OLS と一致する。"""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 4))
    X -= X.mean(0)
    y = rng.normal(size=200)
    y -= y.mean()
    ols = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(ft.pls1_coefficients(X, y, 4), ols, atol=1e-10)


def test_fit_predict_pls_scale_dependence() -> None:
    """標準化すると予測はシグナルのスケールに依存せず、しないと依存する。"""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 3))
    y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(size=120)
    xn = rng.normal(size=3)
    scale = np.array([1.0, 100.0, 0.01])
    f1, _ = ft.fit_predict_pls(X, y, xn, 1, standardize=True)
    f2, _ = ft.fit_predict_pls(X * scale, y, xn * scale, 1, standardize=True)
    g1, _ = ft.fit_predict_pls(X, y, xn, 1, standardize=False)
    g2, _ = ft.fit_predict_pls(X * scale, y, xn * scale, 1, standardize=False)
    assert f1 == pytest.approx(f2)
    assert g1 != pytest.approx(g2)


def test_fit_predict_pls_drops_sparse_and_constant_columns() -> None:
    """非欠損率の低い列と定数列は使わず、ウェイトは NaN になる。"""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 3))
    X[:80, 1] = np.nan
    X[:, 2] = 1.0
    y = X[:, 0] + 0.1 * rng.normal(size=100)
    f, w = ft.fit_predict_pls(X, y, np.array([1.0, 5.0, 1.0]), 1)
    assert np.isnan(w[1]) and np.isnan(w[2])
    assert w[0] == pytest.approx(1.0)
    assert f == pytest.approx(y.mean() + 1.0 - X[:, 0].mean(), abs=0.1)


# ---------------------------------------------------------------------------- 予測の時点整合


def test_expanding_forecasts_no_lookahead() -> None:
    """月 :math:`t` の予測は :math:`t+1` 以降のリターンを変えても変わらない。"""
    rng = np.random.default_rng(5)
    idx = _months(120)
    ret = pd.DataFrame(
        rng.normal(0, 0.03, size=(120, 2)), index=idx, columns=["a", "b"]
    )
    sig = {"S1": ret.rolling(3).mean(), "S2": ret.rolling(6).std()}
    base = ft.expanding_forecasts(sig, ret, oos_start=idx[70], min_train=40)["forecast"]
    t = 90
    ret2 = ret.copy()
    ret2.iloc[t + 1 :] = rng.normal(0, 0.03, size=ret2.iloc[t + 1 :].shape)
    sig2 = {"S1": ret2.rolling(3).mean(), "S2": ret2.rolling(6).std()}
    alt = ft.expanding_forecasts(sig2, ret2, oos_start=idx[70], min_train=40)[
        "forecast"
    ]
    pd.testing.assert_frame_equal(base.iloc[: t + 1], alt.iloc[: t + 1])
    assert base.iloc[:70].isna().all().all()
    assert base.iloc[70:-1].notna().all().all()


def test_expanding_forecasts_recovers_predictable_factor() -> None:
    """シグナルが翌月のリターンを予測する合成データで、OOS :math:`R^2` が正になる。"""
    rng = np.random.default_rng(6)
    n = 240
    idx = _months(n)
    s = rng.normal(size=n)
    r = np.r_[0.0, 0.01 + 0.02 * s[:-1]] + rng.normal(0, 0.02, size=n)
    ret = pd.DataFrame({"a": r}, index=idx)
    sig = {
        "S": pd.DataFrame({"a": s}, index=idx),
        "N": pd.DataFrame({"a": rng.normal(size=n)}, index=idx),
    }
    out = ft.expanding_forecasts(sig, ret, oos_start=idx[100], min_train=60)
    tab = ft.timing_table(ret, out["forecast"], out["hist_mean"])
    assert tab.loc["a", "r2_oos"] > 0.2
    assert tab.loc["a", "cw_t"] > 3


def test_pooled_forecasts_shape_and_no_lookahead() -> None:
    """パネル PLS の予測は月 :math:`t` までの情報だけで決まる。"""
    rng = np.random.default_rng(7)
    idx = _months(100)
    ret = pd.DataFrame(
        rng.normal(0, 0.03, size=(100, 3)), index=idx, columns=list("abc")
    )
    sig = {"S1": ret.rolling(3).mean()}
    out = ft.pooled_forecasts(sig, ret, oos_start=idx[60], min_train=30)
    ret2 = ret.copy()
    ret2.iloc[81:] = 0.5
    sig2 = {"S1": ret2.rolling(3).mean()}
    out2 = ft.pooled_forecasts(sig2, ret2, oos_start=idx[60], min_train=30)
    pd.testing.assert_frame_equal(out["forecast"].iloc[:81], out2["forecast"].iloc[:81])
    assert out["coef"].shape == (40, 1)


# ---------------------------------------------------------------------------- シグナル


def test_momentum_signals_use_past_only() -> None:
    """MOM7 は直近 1 か月を除き、MOM12 は過去 12 か月の和の符号。"""
    idx = _months(40)
    r = pd.Series(0.01, index=idx)
    r.iloc[-1] = -1.0
    ret = r.to_frame("a")
    sig = ft.momentum_signals(ret)
    assert sig["MOM7"]["a"].iloc[-1] > 0  # 最後の月を含まない
    assert sig["MOM9"]["a"].iloc[-1] == -1.0
    assert sig["MOM12"]["a"].iloc[-1] == -1.0
    assert sig["MOM1"]["a"].abs().max() <= 2.0


def test_volatility_signals_inverse_variance() -> None:
    """ボラが高い月は VOL1 が 1 未満、低い月は 1 超になる。"""
    rng = np.random.default_rng(8)
    days = pd.bdate_range("2008-01-01", "2010-12-31")
    sd = np.where(days.month % 2 == 0, 0.02, 0.005)
    daily = pd.DataFrame({"a": rng.normal(0, sd)}, index=days)
    months = pd.date_range("2008-01-31", "2010-12-31", freq="M")
    ret = pd.DataFrame({"a": rng.normal(size=len(months))}, index=months)
    market = pd.Series(rng.normal(0, 0.01, size=len(days)), index=days)
    out = ft.volatility_signals(ret, daily, market)
    v = out["VOL1"]["a"].dropna()
    even = v[v.index.month % 2 == 0]
    odd = v[v.index.month % 2 == 1]
    assert (even < 1).all() and (odd > 1).all()
    assert out["VOL5"].nunique(axis=1).max() == 1  # 市場系は全ファクター共通


def test_ar1_log_forecast_matches_ols() -> None:
    """拡大窓の AR(1) 予測が、同じ窓の OLS と一致する。"""
    rng = np.random.default_rng(9)
    x = pd.DataFrame({"a": np.exp(rng.normal(size=60))})
    f = ar1 = ft.ar1_log_forecast(x, 10)["a"]
    y = np.log(x["a"].to_numpy())
    t = 40
    b, a = np.polyfit(y[:t], y[1 : t + 1], 1)
    assert np.log(f.iloc[t]) == pytest.approx(a + b * y[t])
    assert ar1.iloc[:10].isna().all()


def test_spread_z_expanding() -> None:
    """拡大窓 z は :math:`t` までの平均・標準偏差を使う。"""
    x = pd.DataFrame({"a": np.arange(50, dtype=float)})
    z = ft.expanding_z(x, 36)["a"]
    assert z.iloc[35] == pytest.approx((35 - 17.5) / np.std(np.arange(36), ddof=1))
    assert z.iloc[:35].isna().all()


def test_net_issuance_cancels_split() -> None:
    """分割は純発行に現れず、発行だけが残る。"""
    idx = _months(3)
    sh = pd.DataFrame({"A": [10.0, 20.0, 22.0]}, index=idx)
    px = pd.DataFrame({"A": [100.0, 50.0, 50.0]}, index=idx)
    adj = pd.DataFrame({"A": [50.0, 50.0, 50.0]}, index=idx)
    ni = ft.net_issuance(sh, px, adj, 2)["A"]
    assert ni.iloc[2] == pytest.approx(np.log(1.1))


def test_leg_masks_respects_universe_and_min_stocks() -> None:
    """ユニバース外の銘柄は脚に入らず、銘柄数が足りない月は空。"""
    score = pd.DataFrame([np.arange(10.0), np.arange(10.0)])
    univ = pd.DataFrame(True, index=score.index, columns=score.columns)
    univ.iloc[0, 9] = False
    top, bot = ft.leg_masks(score, univ, min_stocks=5)
    assert not top.iloc[0, 9] and top.iloc[0, 8]
    univ.iloc[1, 5:] = False
    top, bot = ft.leg_masks(score, univ, min_stocks=6)
    assert not top.iloc[1].any() and not bot.iloc[1].any()


# ---------------------------------------------------------------------------- 評価


def test_quantile_sort_labels_return_month() -> None:
    """分位ソートのリターンは翌月のラベルで、H-L は最上位 − 最下位。"""
    idx = _months(3)
    ret = pd.DataFrame(
        [[0.0] * 4, [0.01, 0.02, 0.03, 0.04], [0.0] * 4],
        index=idx,
        columns=list("abcd"),
    )
    fc = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0], [np.nan] * 4, [np.nan] * 4],
        index=idx,
        columns=list("abcd"),
    )
    q = ft.quantile_sort(ret, fc, 2, 4)
    assert q.index[0] == idx[1]
    assert q.loc[idx[1], "H-L"] == pytest.approx(0.035 - 0.015)


def test_single_signal_alpha_for_constant_weight_is_zero() -> None:
    """定数ウェイトのタイミングはアルファ 0。"""
    rng = np.random.default_rng(10)
    idx = _months(80)
    ret = pd.DataFrame({"a": rng.normal(0.01, 0.03, size=80)}, index=idx)
    w = {"K": pd.DataFrame({"a": 2.0}, index=idx)}
    tab = ft.single_signal_table(w, ret)
    assert tab.loc[("K", "a"), "alpha"] == pytest.approx(0.0, abs=1e-12)
    assert tab.loc[("K", "a"), "d_sr"] == pytest.approx(0.0, abs=1e-12)


def test_clark_west_and_r2_on_perfect_forecast() -> None:
    """完全な予測は :math:`R^2=1`、CW t は正。"""
    rng = np.random.default_rng(11)
    a = rng.normal(size=100)
    assert ft.oos_r2(a, a, np.zeros(100)) == 1.0
    assert ft.clark_west_t(a, a, np.zeros(100)) > 5


def test_factor_returns_long_only_series() -> None:
    """Q5 − ユニバース EW は月次・日次とも、ロング脚の平均 − ユニバースの平均。"""
    rng = np.random.default_rng(12)
    months = _months(3)
    cols = list("abcdefghij")
    univ = pd.DataFrame(True, index=months, columns=cols)
    univ.iloc[:, -1] = False
    score = pd.DataFrame(np.tile(np.arange(10.0), (3, 1)), index=months, columns=cols)
    top, bot = ft.leg_masks(score, univ, min_stocks=5)
    fwd = pd.DataFrame(rng.normal(size=(3, 10)), index=months, columns=cols)
    days = pd.bdate_range("2008-02-01", "2008-03-31")
    ret_d = pd.DataFrame(rng.normal(size=(len(days), 10)), index=days, columns=cols)
    r = ft.factor_returns(top, bot, fwd, univ, ret_d)
    exp_m = fwd.iloc[0, 7:9].mean() - fwd.iloc[0, :9].mean()
    assert r["q5x"].loc[months[1]] == pytest.approx(exp_m)
    d0 = days[0]
    exp_d = ret_d.loc[d0].iloc[7:9].mean() - ret_d.loc[d0].iloc[:9].mean()
    assert r["daily_q5x"].loc[d0] == pytest.approx(exp_d)
    ud = ft.universe_daily_return(univ, ret_d)
    assert ud.loc[d0] == pytest.approx(ret_d.loc[d0].iloc[:9].mean())
