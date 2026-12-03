"""``scripts/macro_regime.py`` のテスト（合成データ）。"""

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


mr = _load_module("macro_regime")


def _synthetic_daily(seed: int = 0, n_years: int = 3) -> pd.DataFrame:
    """``build_states`` に渡せる合成の日次マクロ系列（平日のみ）。

    Args:
        seed (int): 乱数シード。
        n_years (int): 年数。

    Returns:
        pd.DataFrame: 日付 × (``co3``, ``cl3``, ``usdinr``, ``usgg10yr``, ``gind5yr``, ``nifty``)。
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2013-01-01", periods=260 * n_years)
    n = len(idx)

    def walk(start: float, sd: float, log: bool) -> np.ndarray:
        steps = rng.normal(scale=sd, size=n)
        return start * np.exp(np.cumsum(steps)) if log else start + np.cumsum(steps)

    return pd.DataFrame(
        {
            "co3": walk(80.0, 0.02, True),
            "cl3": walk(75.0, 0.02, True),
            "usdinr": walk(60.0, 0.004, True),
            "usgg10yr": walk(2.5, 0.05, False),
            "gind5yr": walk(7.5, 0.03, False),
            "nifty": walk(6000.0, 0.01, True),
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# 状態
# ---------------------------------------------------------------------------


def test_expanding_percentile_has_no_lookahead() -> None:
    """将来の値を変えても過去のパーセンタイルは変わらない。"""
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=300))
    p1 = mr.expanding_percentile(x, 50)
    y = x.copy()
    y.iloc[200:] = 100.0
    p2 = mr.expanding_percentile(y, 50)
    pd.testing.assert_series_equal(p1.iloc[:200], p2.iloc[:200])
    assert p1.iloc[:49].isna().all() and p1.iloc[49:].notna().all()
    assert p2.iloc[200] == 1.0


def test_observation_changes_drops_holiday_copies() -> None:
    """前日と同じ値の行（休場日のコピー）は変化に入らない。"""
    idx = pd.bdate_range("2020-01-01", periods=5)
    s = pd.Series([100.0, 100.0, 110.0, 110.0, 99.0], index=idx)
    r = mr.observation_changes(s, "log")
    assert list(r.index) == [idx[2], idx[4]]
    assert r.iloc[1] == pytest.approx(np.log(99 / 110))
    with pytest.raises(ValueError):
        mr.observation_changes(s, "pct")


def test_build_states_no_lookahead_and_foreign_lag() -> None:
    """月末 t の状態は L_t より後のデータに依存せず、海外系列は L_t 当日の値にも依存しない。"""
    daily = _synthetic_daily()
    days = daily.index
    st1 = mr.build_states(daily, days, pct_min_obs=60)
    t = pd.Timestamp("2014-06-30")
    lt = days[days <= t][-1]
    changed = daily.copy()
    changed.loc[changed.index > lt, ["co3", "usdinr", "usgg10yr", "gind5yr"]] *= 1.5
    st2 = mr.build_states(changed, days, pct_min_obs=60)
    for k in ("level", "dir", "z6", "z12", "vol_pct", "rv", "chg"):
        a = st1[k].loc[:t]
        b = st2[k].loc[:t]
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)
    # L_t 当日の海外系列を変えても t の値は同じ（1 営業日ずらし）、インドの金利は変わる
    same_day = daily.copy()
    same_day.loc[lt, ["usgg10yr", "usdinr"]] += 1.0
    same_day.loc[lt, "gind5yr"] += 1.0
    st3 = mr.build_states(same_day, days, pct_min_obs=60)
    assert st3["level"].loc[t, "us_rate"] == pytest.approx(
        st1["level"].loc[t, "us_rate"]
    )
    assert st3["level"].loc[t, "inr"] == pytest.approx(st1["level"].loc[t, "inr"])
    assert st3["level"].loc[t, "in_rate"] == pytest.approx(
        st1["level"].loc[t, "in_rate"] + 1.0
    )


def test_build_states_momentum_definition() -> None:
    """z_k = k か月の変化 / (日次 SD × √(21k))、dir = 平均。"""
    st = mr.build_states(_synthetic_daily(), None, pct_min_obs=60)
    t = pd.Timestamp("2015-03-31")
    lv = st["level"]["us_rate"]
    expect6 = (lv.loc[t] - lv.shift(6).loc[t]) / (
        st["sigma_d"].loc[t, "us_rate"] * np.sqrt(21 * 6)
    )
    assert st["z6"].loc[t, "us_rate"] == pytest.approx(expect6)
    assert st["dir"].loc[t, "oil"] == pytest.approx(
        (st["z6"].loc[t, "oil"] + st["z12"].loc[t, "oil"]) / 2
    )
    assert st["chg"].loc[t, "oil"] == pytest.approx(
        np.log(st["level"]["oil"].loc[t] / st["level"]["oil"].shift(1).loc[t])
    )


def test_external_vulnerability_aligns_adverse_direction() -> None:
    """合成の方向は不利な向きに揃えた平均。"""
    me = pd.to_datetime(["2020-01-31"])
    st = {
        "dir": pd.DataFrame(
            {"oil_inr": [1.0], "us_rate": [1.0], "inr": [-1.0]}, index=me
        ),
        "vol_pct": pd.DataFrame(
            {"oil_inr": [0.9], "us_rate": [0.9], "inr": [0.6]}, index=me
        ),
    }
    ev = mr.external_vulnerability(st)
    assert ev.loc[me[0], "dir"] == pytest.approx(1 / 3)
    assert ev.loc[me[0], "vol_pct"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# レジーム
# ---------------------------------------------------------------------------


def test_trend_state_hysteresis_and_reset() -> None:
    """入り 0.5 / 抜け 0.3、逆向きへの直接の切り替え、NaN で 0 に戻る。"""
    z = pd.Series([0.4, 0.6, 0.35, 0.25, -0.7, -0.1, np.nan, 0.4, 0.6])
    assert mr.trend_state(z).tolist()[:6] == [0.0, 1.0, 1.0, 0.0, -1.0, 0.0]
    out = mr.trend_state(z)
    assert np.isnan(out.iloc[6]) and out.iloc[7] == 0.0 and out.iloc[8] == 1.0
    flip = pd.Series([0.6, -0.6])
    assert mr.trend_state(flip).tolist() == [1.0, -1.0]
    with pytest.raises(ValueError):
        mr.trend_state(z, 0.3, 0.5)


def test_high_vol_state_hysteresis() -> None:
    """70 で入り 60 で抜ける。ヒステリシスなしは 70 で両方。"""
    p = pd.Series([0.5, 0.71, 0.65, 0.59, 0.69, 0.7])
    assert mr.high_vol_state(p).tolist() == [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert mr.high_vol_state(p, 0.7, 0.7).tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def test_classify_regime_table() -> None:
    """PM の表: トレンド・低ボラ → trend、高ボラ・不利 → stress、高ボラ・有利 → none、方向なし → none。"""
    d = pd.Series([0.8, 0.8, -0.8, 0.2, -0.8, np.nan])
    v = pd.Series([0.3, 0.9, 0.9, 0.9, 0.3, 0.3])
    r = mr.classify_regime(d, v, adverse_sign=1.0, hysteresis=False)
    assert r["regime"].iloc[:5].tolist() == ["trend", "stress", "none", "none", "trend"]
    assert pd.isna(r["regime"].iloc[5])
    # 不利な向きが下落（−1）の系列なら、下落トレンドの高ボラがストレス
    r2 = mr.classify_regime(d, v, adverse_sign=-1.0, hysteresis=False)
    assert r2["regime"].iloc[1] == "none" and r2["regime"].iloc[2] == "stress"


def test_hysteresis_reduces_switches() -> None:
    """閾値付近で揺れる z ではヒステリシスで切り替えが減る。"""
    z = pd.Series([0.6, 0.45, 0.55, 0.4, 0.6, 0.45] * 4)
    v = pd.Series(0.2, index=z.index)
    with_h = mr.classify_regime(z, v, hysteresis=True)["regime"]
    without = mr.classify_regime(z, v, hysteresis=False)["regime"]
    assert mr.switches_per_year(with_h) < mr.switches_per_year(without)
    assert mr.switches_per_year(with_h) == 0.0


# ---------------------------------------------------------------------------
# 1 段目・2 段目
# ---------------------------------------------------------------------------


def test_cross_section_coefs_recovers_lambda() -> None:
    """y = a + λ β + γ m のとき、各月の λ を復元する。"""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2020-01-31", periods=6, freq="M")
    b = pd.DataFrame(rng.normal(size=(6, 300)), index=idx)
    m = pd.DataFrame(rng.normal(size=(6, 300)), index=idx)
    lam = pd.Series(np.arange(6) / 10, index=idx)
    y = b.mul(lam, axis=0) + 0.5 * m + 0.01
    co = mr.cross_section_coefs(y, {"b": b, "m": m})
    np.testing.assert_allclose(co["b"].to_numpy(), lam.to_numpy(), atol=1e-10)
    u = b * np.nan
    u.iloc[:, :100] = 1.0
    co2 = mr.cross_section_coefs(y, {"b": b}, universe=u, min_obs=150)
    assert co2.empty


def test_expanding_oos_uses_only_past() -> None:
    """t の予測は s < t の組だけで決まる（将来の y を変えても変わらない）。"""
    rng = np.random.default_rng(4)
    idx = pd.date_range("2015-01-31", periods=80, freq="M")
    x = pd.DataFrame({"a": rng.normal(size=80)}, index=idx)
    y = 0.3 * x["a"] + rng.normal(scale=0.5, size=80)
    r1 = mr.expanding_oos(y, x, 36)
    y2 = y.copy()
    y2.iloc[60:] = 50.0
    r2 = mr.expanding_oos(y2, x, 36)
    pd.testing.assert_series_equal(r1["model"].iloc[:25], r2["model"].iloc[:25])
    assert r1.index[0] == idx[36]
    assert r1["mean"].iloc[0] == pytest.approx(y.iloc[:36].mean())
    assert (r1["zero"] == 0).all()


def test_oos_r2_and_clark_west() -> None:
    """予測力のあるモデルは OOS R² > 0、CW の p が小さい。ノイズのモデルは CW が有意にならない。"""
    rng = np.random.default_rng(5)
    x = pd.Series(rng.normal(size=400))
    y = 0.5 * x + rng.normal(size=400)
    zero = y * 0.0
    assert mr.oos_r2(y, 0.5 * x, zero) > 0.1
    _, p = mr.clark_west(y, 0.5 * x, zero)
    assert p < 0.001
    noise = pd.Series(rng.normal(scale=1.0, size=400))
    assert mr.oos_r2(y, noise, zero) < 0.0


def test_hac_regression_reports_r2() -> None:
    """係数・R²・観測数。"""
    rng = np.random.default_rng(6)
    x = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    y = 1.0 + 2.0 * x["a"] + rng.normal(scale=0.1, size=500)
    res = mr.hac_regression(y, x)
    assert res.loc["a", "coef"] == pytest.approx(2.0, abs=0.02)
    assert abs(res.loc["b", "t"]) < 4
    assert res.attrs["r2"] > 0.99 and res.attrs["n"] == 500


def test_moreira_muir_scale_only_scales_down() -> None:
    """高ボラで縮め、低ボラでは 1 を超えない。"""
    rv = pd.Series([0.1] * 12 + [0.2, 0.05])
    s = mr.moreira_muir_scale(rv)
    assert s.iloc[:11].isna().all()
    assert s.iloc[12] == pytest.approx(0.25)
    assert s.iloc[12] < 1.0 and s.iloc[13] == 1.0


# ---------------------------------------------------------------------------
# シグナル・オーバーレイ
# ---------------------------------------------------------------------------


def test_stress_penalty_is_asymmetric() -> None:
    """不利な動きで損をする銘柄（β·a < 0）だけに負の値。中立・得をする銘柄は 0。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    b = pd.DataFrame([[1.0, 0.0, -2.0], [1.0, 0.0, -2.0]], index=idx)
    p = mr.stress_penalty(b, pd.Series([1.0, 0.0], index=idx))
    assert p.iloc[0].tolist() == [0.0, 0.0, -2.0]
    assert (p.iloc[1] == 0).all()
    p_down = mr.stress_penalty(b, pd.Series([1.0, 1.0], index=idx), adverse_sign=-1.0)
    assert p_down.iloc[0].tolist() == [-1.0, 0.0, 0.0]


def test_trend_tilt_cap_and_asymmetry() -> None:
    """|Dir| は 2 で頭打ち、非対称は負の部分だけ。"""
    idx = [0, 1]
    b = pd.DataFrame([[1.0, -1.0], [1.0, -1.0]], index=idx)
    d = pd.Series([4.0, -1.0], index=idx)
    a = pd.Series([1.0, 1.0], index=idx)
    t = mr.trend_tilt(b, d, a)
    assert t.iloc[0].tolist() == [1.0, -1.0]
    assert t.iloc[1].tolist() == [-0.5, 0.5]
    ta = mr.trend_tilt(b, d, a, asymmetric=True)
    assert (ta.iloc[0] + 0.0).tolist() == [0.0, -1.0]
    assert (ta.iloc[1] + 0.0).tolist() == [-0.5, 0.0]


def test_apply_overlay_zero_weight_keeps_ranks() -> None:
    """重み 0 なら元のスコアと同じ順位。重みが大きいとペナルティの銘柄が下がる。"""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-31", periods=3, freq="M")
    base = pd.DataFrame(rng.normal(size=(3, 50)), index=idx)
    univ = base * 0 + 1.0
    pen = base * 0.0
    pen.iloc[:, 0] = -3.0
    s0 = mr.apply_overlay(base, pen, 0.0, univ)
    pd.testing.assert_frame_equal(s0.rank(axis=1), base.rank(axis=1))
    s1 = mr.apply_overlay(base, pen, 10.0, univ)
    assert (s1.rank(axis=1).iloc[:, 0] == 1).all()


def test_regime_overlays_combines_factors() -> None:
    """トレンド局面の傾斜とストレス局面のペナルティを系列ごとに作って足す。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"])
    b = {
        "oil": pd.DataFrame([[1.0, -1.0]] * 3, index=idx),
        "inr": pd.DataFrame([[-1.0, 1.0]] * 3, index=idx),
    }
    st = {
        "dir": pd.DataFrame(
            {"oil": [1.0, 1.0, 0.0], "inr": [0.0, 1.0, 1.0]}, index=idx
        ),
        "vol_pct": pd.DataFrame(
            {"oil": [0.2, 0.9, 0.2], "inr": [0.2, 0.9, 0.9]}, index=idx
        ),
    }
    o = mr.regime_overlays(b, st, ["oil", "inr"], ["oil", "inr"], hysteresis=False)
    assert o["regime"].loc[idx[1]].tolist() == ["stress", "stress"]
    assert o["tilt"].iloc[0].tolist() == [0.5, -0.5]
    assert (o["penalty"].iloc[1] + 0.0).tolist() == [-1.0, -1.0]
    assert (o["penalty"].iloc[2] + 0.0).tolist() == [-1.0, 0.0]


def test_leverage_penalty_excludes_financials() -> None:
    """金融（40）は対象外、局面外は 0。"""
    idx = [0, 1]
    lev = pd.DataFrame([[0.1, 0.9, 0.9], [0.1, 0.9, 0.9]], index=idx)
    sec = pd.DataFrame([[20, 20, 40], [20, 20, 40]], index=idx)
    p = mr.leverage_penalty(lev, sec, pd.Series([1.0, 0.0], index=idx))
    assert p.iloc[0, 1] < 0 and p.iloc[0, 0] == 0 and p.iloc[0, 2] == 0
    assert (p.iloc[1] == 0).all()


def test_continuous_signal_and_normalization() -> None:
    """S = Σ β E[λ] c、予測の無い月は 0（ベータのある銘柄）。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    b = {
        "a": pd.DataFrame([[1.0, -1.0], [1.0, -1.0]], index=idx),
        "b": pd.DataFrame([[2.0, 0.0], [2.0, 0.0]], index=idx),
    }
    e = pd.DataFrame({"a": [0.01, np.nan], "b": [0.01, 0.02]}, index=idx)
    c = pd.DataFrame({"a": [1.0, 1.0], "b": [0.5, 0.5]}, index=idx)
    s = mr.continuous_signal(b, e, c)
    np.testing.assert_allclose(s.iloc[0].to_numpy(), [0.02, -0.01])
    np.testing.assert_allclose(s.iloc[1].to_numpy(), [0.02, 0.0])
    n = mr.normalize_by_history(s, 1)
    assert n.iloc[0].std() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 評価
# ---------------------------------------------------------------------------


def test_cvar_and_drawdown() -> None:
    """下側 10% の平均と累和の最大ドローダウン。"""
    x = pd.Series(np.arange(-5.0, 15.0))
    assert mr.cvar(x, 0.1) == pytest.approx(-4.5)
    assert mr.drawdown_additive(pd.Series([-0.1, 0.05, -0.2])) == pytest.approx(-0.25)


def test_leave_one_episode_out_shares() -> None:
    """エピソードの寄与率と、除いた平均。スコア月はリターン月の 1 か月前。"""
    idx = pd.date_range("2020-01-31", periods=12, freq="M")
    d = pd.Series(0.0, index=idx)
    d.loc["2020-02-29"] = 3.0  # リターン月 2020-03
    d.loc["2020-08-31"] = 1.0  # リターン月 2020-09
    eps = {"covid": ("2020-02", "2020-06"), "none": ("2025-01", "2025-02")}
    res = mr.leave_one_episode_out(d, eps)
    assert res.loc["covid", "寄与率"] == pytest.approx(0.75)
    assert res.loc["covid", "月数"] == 5
    assert res.loc["covid", "除いた平均"] == pytest.approx(1.0 / 7)
    assert res.loc["none", "月数"] == 0
    ret_idx = mr.leave_one_episode_out(d, eps, score_month=False)
    assert ret_idx.loc["covid", "寄与率"] == pytest.approx(0.75)
