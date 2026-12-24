"""``scripts/build_holding_age.py`` のテスト。

小さな日次パネルで、年齢分布の漸化式（割合の和が 1、一定回転率なら幾何分布）、課税区分の層、上場日の扱い、
含み益・含み損の量、浮動株比率の展開を確かめる。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_holding_age import (
    IPO_MIN_DAYS,
    age_weights,
    build_signals,
    daily_ff,
    daily_turnover_float,
    fill_monthly_ff,
    month_end_profile,
    write_scores,
)


def test_age_weights_sum_to_one() -> None:
    """どんな回転率でも、窓内の割合と残りの和は 1。"""
    rng = np.random.default_rng(0)
    v = rng.uniform(0, 0.2, size=(300, 5))
    w, r = age_weights(v)
    np.testing.assert_allclose(w.sum(axis=0) + r, 1.0)
    assert (w >= 0).all() and (r >= 0).all()


def test_age_weights_geometric() -> None:
    """一定の回転率 v なら、k 日前の割合は v (1 − v)^k。"""
    v = np.full((50, 1), 0.1)
    w, r = age_weights(v)
    k = np.arange(49, -1, -1)
    np.testing.assert_allclose(w[:, 0], 0.1 * 0.9**k)
    assert r[0] == pytest.approx(0.9**50)


def test_ipo_day_resets_history() -> None:
    """V = 1 の日より前の割合は 0 で、残りも 0。"""
    v = np.array([[0.3], [0.3], [1.0], [0.1], [0.1]])
    w, r = age_weights(v)
    assert w[:2, 0].tolist() == [0.0, 0.0]
    assert r[0] == 0.0
    assert w[2, 0] == pytest.approx(0.81)


def _flat_panel(n_days: int, v: float, price: float = 10.0) -> tuple:
    d = pd.bdate_range("2018-01-01", periods=n_days)
    return (
        np.full((n_days, 1), v),
        np.full((n_days, 1), price),
        np.ones((n_days, 1), dtype=bool),
        d,
    )


def test_lt_share_equals_survival_over_12_months() -> None:
    """長期層の割合 = 直近 12 か月に一度も売買されない確率 Π (1 − V)。"""
    v, p, ok, d = _flat_panel(700, 0.01)
    out = month_end_profile(v, p, ok, d)
    t = d[-1]
    n12 = int((d >= t - pd.DateOffset(months=12)).sum())
    assert out["lt_share"][0] == pytest.approx(0.99**n12)
    assert out["float_to"][0] == pytest.approx(0.01 * n12)
    # 一定価格なら含み益は 0
    for k in ["cgo_all", "cgo_st", "cgo_lt", "st_gain", "cross_gain", "cross_loss"]:
        assert out[k][0] == pytest.approx(0.0, abs=1e-12)


def test_gain_and_loss_by_cohort() -> None:
    """取得日の価格が月末より低い層は含み益、高い層は含み損として数える。"""
    v, p, ok, d = _flat_panel(400, 0.02)
    t = d[-1]
    p = p.copy()
    in_cross = (d >= t - pd.DateOffset(months=12)) & (d < t - pd.DateOffset(months=11))
    p[in_cross, 0] = 5.0  # 来月越える層は月末（10）の半値で取得 → 含み益率 0.5
    out = month_end_profile(v, p, ok, d, bands={"b11": (11, 12)})
    w, _ = age_weights(v)
    mass = w[in_cross, 0].sum()
    assert out["cross_share"][0] == pytest.approx(mass)
    assert out["cross_gain"][0] == pytest.approx(0.5 * mass)
    assert out["cross_loss"][0] == pytest.approx(0.0)
    assert out["b11_gain"][0] == pytest.approx(out["cross_gain"][0])
    assert out["b11_share"][0] == pytest.approx(out["cross_share"][0])
    p2 = np.full_like(p, 10.0)
    p2[in_cross, 0] = 20.0  # 倍の価格で取得 → 含み損率 1.0
    out2 = month_end_profile(v, p2, ok, d)
    assert out2["cross_loss"][0] == pytest.approx(mass)
    assert out2["cross_gain"][0] == pytest.approx(0.0)


def test_missing_month_end_price_is_nan() -> None:
    """月末付近に値が無い銘柄は欠損。"""
    v, p, ok, d = _flat_panel(400, 0.01)
    ok = ok.copy()
    ok[-10:] = False
    out = month_end_profile(v, p, ok, d)
    assert np.isnan(out["lt_share"][0])


def test_daily_turnover_float_scaling_and_ipo() -> None:
    """V = 回転率 / 浮動株比率 × kappa、上場日は 1、上場前は 0、上限で頭打ち。"""
    d = pd.bdate_range("2020-01-01", periods=60)
    close = pd.DataFrame({"OLD": 10.0, "IPO": [np.nan] * 40 + [20.0] * 20}, index=d)
    to = pd.DataFrame(
        {"OLD": 0.01, "IPO": [np.nan] * 40 + [0.5] + [0.01] * 19}, index=d
    )
    ff = pd.DataFrame({"OLD": 25.0, "IPO": 50.0}, index=d)
    v, price = daily_turnover_float(close, to, ff, kappa=0.5, vmax=0.3)
    assert v["OLD"].iloc[0] == pytest.approx(0.02)
    assert (d[40] - d[0]).days >= IPO_MIN_DAYS
    assert v["IPO"].iloc[39] == 0.0
    assert v["IPO"].iloc[40] == 1.0
    assert v["IPO"].iloc[41] == pytest.approx(0.01)
    assert price["IPO"].iloc[:40].isna().all()


def test_daily_ff_fill_rules() -> None:
    """月 m の値を月 m の営業日に使い、前方補完・後方補完・断面の中央値で埋める。"""
    m = pd.DataFrame(
        {"A": [np.nan, 40.0, np.nan], "B": [np.nan, 60.0, 80.0], "C": np.nan},
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    d = pd.DatetimeIndex(pd.to_datetime(["2020-01-15", "2020-02-14", "2020-03-16"]))
    out = daily_ff(m, d, pd.Index(["A", "B", "C"]))
    assert out["A"].tolist() == [40.0, 40.0, 40.0]  # 1 月は後方補完、3 月は前方補完
    assert out["B"].tolist() == [60.0, 60.0, 80.0]
    assert out["C"].tolist() == [50.0, 50.0, 60.0]  # 断面の中央値


def test_build_signals_month_ends() -> None:
    """月末ごとに 1 行、銘柄ごとに 1 列で、全スコアがそろう。"""
    d = pd.bdate_range("2019-01-01", "2020-06-30")
    close = pd.DataFrame({"A": 10.0, "B": np.linspace(10, 20, len(d))}, index=d)
    to = pd.DataFrame({"A": 0.005, "B": 0.01}, index=d)
    ff_m = pd.DataFrame(
        {"A": 50.0, "B": 100.0}, index=pd.date_range("2019-01-31", periods=18, freq="M")
    )
    sig = build_signals(close, to, ff_m, bands={"b6": (6, 7)})
    assert sig["lt_share"].index[-1] == pd.Timestamp("2020-06-30")
    assert len(sig["lt_share"]) == 18
    assert "b6_gain" in sig
    last = sig["cgo_all"].iloc[-1]
    assert last["A"] == pytest.approx(0.0)
    assert last["B"] > 0  # 値上がりが続いた銘柄は含み益


def _pit_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """時点のテスト用の合成データ。A は全期間、B は 2016-06 から浮動株比率があり、C は一度も無い。"""
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2014-01-01", "2016-12-30")
    cols = list("ABC")
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(d), 3)), axis=0)),
        index=d,
        columns=cols,
    )
    to = pd.DataFrame(rng.uniform(0.002, 0.02, (len(d), 3)), index=d, columns=cols)
    months = pd.date_range("2014-01-31", "2016-12-31", freq="M")
    ff_m = pd.DataFrame(np.nan, index=months, columns=cols)
    ff_m["A"] = 40.0
    ff_m.loc["2016-06-30":, "B"] = 10.0
    return close, to, ff_m


def test_build_signals_ignores_later_ff() -> None:
    """月末 t の値は、t より後の浮動株比率を変えても変わらない（2026-12 に直した先読み）。

    B は浮動株比率が t より後に始まり、C は一度も無い。直す前は B の過去の日に後の値が後方補完され、C には
    後の月を含む断面の中央値が入っていた。
    """
    close, to, ff_m = _pit_panel()
    t0 = pd.Timestamp("2016-03-31")
    base = build_signals(close, to, ff_m)
    ff2 = ff_m.copy()
    ff2.loc[ff2.index > t0] = [90.0, 5.0, np.nan]
    moved = build_signals(close, to, ff2)
    for k in ("st_gain", "lt_share", "float_to", "cgo_all"):
        assert base[k].loc["2014-06-30":t0].notna().all().all(), (
            k
        )  # 最初は値付き日が足りない
        pd.testing.assert_frame_equal(base[k].loc[:t0], moved[k].loc[:t0])
        assert not base[k].loc[t0:].iloc[1:].equals(moved[k].loc[t0:].iloc[1:]), k
    # 月 t0 の B・C は、t0 までの値（A の 40%）だけで埋めた浮動株比率と同じ
    ff_t0 = daily_ff(ff_m.loc[:t0], close.loc[:t0].index, close.columns)
    assert (ff_t0[["B", "C"]] == 40.0).all().all()
    # 対照: 全期間を一度に埋めると、B の t0 以前の日に後の値（10%）が入る
    assert (daily_ff(ff_m, close.index, close.columns).loc[:t0, "B"] == 10.0).all()


def test_build_signals_needs_ff() -> None:
    """浮動株比率が 1 つも無い月末の行は作らない（後の値で埋めない）。"""
    close, to, ff_m = _pit_panel()
    ff_m.loc[:"2014-12-31"] = np.nan
    sig = build_signals(close, to, ff_m)
    assert sig["st_gain"].index[0] == pd.Timestamp("2015-01-31")


def test_build_signals_rejects_daily_ff() -> None:
    """日次に展開した浮動株比率（直す前の渡し方）は受け付けない。"""
    close, to, ff_m = _pit_panel()
    with pytest.raises(ValueError, match="月末"):
        build_signals(close, to, daily_ff(ff_m, close.index, close.columns))


def test_fill_monthly_ff_uses_only_given_values() -> None:
    """後方補完と断面の中央値は、渡した月までの値だけで決まる。"""
    m = pd.DataFrame(
        {"A": [np.nan, 40.0, 90.0], "B": [20.0, 60.0, 10.0], "C": np.nan},
        index=pd.date_range("2020-01-31", periods=3, freq="M"),
    )
    months = pd.date_range("2020-01-31", periods=2, freq="M")
    out = fill_monthly_ff(m.iloc[:2], months, pd.Index(list("ABC")))
    assert out["A"].tolist() == [40.0, 40.0]
    assert out["C"].tolist() == [
        30.0,
        50.0,
    ]  # 1 月は (40 + 20) / 2、2 月は (40 + 60) / 2


def test_write_scores_removes_stale_months(tmp_path: Path) -> None:
    """値の無くなった月の前回のファイルは消える。"""
    univ = pd.DataFrame(
        {"A": 1.0, "B": 1.0}, index=pd.to_datetime(["2008-06-30", "2008-07-31"])
    )
    stale = tmp_path / "lt_share" / "200806.dat"
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")
    panel = pd.DataFrame({"A": [np.nan, 0.5], "B": [np.nan, 0.6]}, index=univ.index)
    summary = write_scores({"lt_share": panel}, univ, tmp_path)
    assert not stale.exists()
    assert (tmp_path / "lt_share" / "200807.dat").exists()
    assert summary.loc["lt_share", "files"] == 1


def _gf_panel(p_end: float) -> tuple:
    """2016〜2018-06 の日次。2018-01-31 までは 10、その日は 20、以降 ``p_end``。売買は 2017-12 まで。"""
    d = pd.bdate_range("2016-01-01", "2018-06-29")
    price = np.where(
        d < pd.Timestamp("2018-01-31"),
        10.0,
        np.where(d == pd.Timestamp("2018-01-31"), 20.0, p_end),
    )
    v = np.where(
        d < pd.Timestamp("2017-06-01"), 0.01, 0.0
    )  # 2017-06 以降は売買なし → すべて長期層
    return v[:, None], price[:, None], np.ones((len(d), 1), dtype=bool), d


@pytest.mark.parametrize(
    ("p_end", "tax_rate", "exempt_rate"),
    [
        (25.0, 1 - 20 / 25, 20 / 25 - 10 / 25),  # 経過措置後の含み益 0.2、非課税 0.4
        (15.0, 0.0, 1 - 10 / 15),  # 時価が基準日を下回る → 課税対象の含み益は 0
    ],
)
def test_grandfathered_lt_gain(
    p_end: float, tax_rate: float, exempt_rate: float
) -> None:
    """2018-01-31 以前の取得は、取得価格を max(P_d, min(P_GF, P_t)) に置き換える。"""
    v, p, ok, d = _gf_panel(p_end)
    out = month_end_profile(v, p, ok, d, p_gf=np.array([20.0]))
    mass = out["lt_share"][0]
    assert mass == pytest.approx(1.0)
    assert out["lt_gain"][0] == pytest.approx(1 - 10 / p_end)
    assert out["lt_gain_tax"][0] == pytest.approx(tax_rate)
    assert out["lt_gain_exempt"][0] == pytest.approx(exempt_rate)
    assert out["gain_all"][0] == pytest.approx(out["lt_gain"][0] + out["st_gain"][0])


def test_grandfathering_only_after_announcement() -> None:
    """2018-02 より前の月末では課税対象の含み益は計算しない。"""
    v, p, ok, d = _gf_panel(25.0)
    cut = d <= pd.Timestamp("2018-01-31")
    out = month_end_profile(v[cut], p[cut], ok[cut], d[cut], p_gf=np.array([20.0]))
    assert np.isnan(out["lt_gain_tax"][0])
