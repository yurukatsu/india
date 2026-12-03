"""``scripts/build_macro_beta.py`` のテスト（合成データ）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from alphaeval.dates import to_timestamp
from alphaeval.io import read_score_file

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


mb = _load_module("build_macro_beta")


# ---------------------------------------------------------------------------
# 原油のロール
# ---------------------------------------------------------------------------


def test_brent_expiry_old_and_new_rule() -> None:
    """2016 年 2 月限までは月半ば、3 月限からは 2 か月前の最終営業日。"""
    assert mb.brent_expiry(pd.Period("2015-06", "M")) == pd.Timestamp("2015-05-15")
    assert mb.brent_expiry(pd.Period("2016-03", "M")) == pd.Timestamp("2016-01-29")
    # 2 か月前の月末が土曜 → 金曜
    assert mb.brent_expiry(pd.Period("2020-10", "M")) == pd.Timestamp("2020-08-31")
    assert mb.brent_expiry(pd.Period("2021-01", "M")) == pd.Timestamp("2020-11-30")
    assert mb.brent_expiry(pd.Period("2020-04", "M")) == pd.Timestamp("2020-02-28")


def test_brent_roll_days_skips_holiday_copy_row() -> None:
    """満了翌日が祝日（値のコピー行）なら、次に値が変わった日をロール日にする。"""
    idx = pd.bdate_range("2017-01-25", "2017-02-08")
    co3 = pd.Series(np.arange(len(idx), dtype=float) + 50.0, index=idx)
    co3.loc["2017-02-01"] = co3.loc["2017-01-31"]  # 2/1 は休場（コピー）
    roll = mb.brent_roll_days(idx, co3)
    assert list(roll) == [pd.Timestamp("2017-02-02")]


def test_brent_roll_days_old_rule_window() -> None:
    """旧ルールの期間は満了日の 1 行前〜2 行後の 4 日をロール日とする。"""
    idx = pd.bdate_range("2015-05-05", "2015-05-26")
    co3 = pd.Series(np.arange(len(idx), dtype=float) + 50.0, index=idx)
    roll = mb.brent_roll_days(
        idx, co3
    )  # 6 月限の満了 2015-05-15（金。6/1 の 15 日前 = 5/17（日）の直前の営業日）
    assert [d.strftime("%m-%d") for d in roll] == ["05-14", "05-15", "05-18", "05-19"]


def test_roll_adjusted_brent_replaces_roll_day_with_wti() -> None:
    """ロール日の段差は消え、その日は cl3 の変化になる。他の日は co3 の変化。"""
    idx = pd.bdate_range("2017-01-25", "2017-02-08")
    co3 = pd.Series(50.0, index=idx)
    co3.loc["2017-02-01":] = 60.0  # ロールの段差（+20%）
    co3.loc["2017-02-06":] = 66.0  # 本物の値動き（+10%）
    cl3 = pd.Series(40.0, index=idx)
    cl3.loc["2017-02-01":] = 42.0  # ロール日の WTI の変化（+5%）
    lvl = mb.roll_adjusted_brent(pd.DataFrame({"co3": co3, "cl3": cl3}))
    r = np.log(lvl).diff()
    assert r.loc["2017-02-01"] == pytest.approx(np.log(42 / 40))
    assert r.loc["2017-02-06"] == pytest.approx(np.log(66 / 60))
    assert lvl.iloc[0] == 50.0


def test_roll_adjusted_brent_keeps_missing_days_missing() -> None:
    """co3 が欠損の日は水準も欠損（古い値の判定が効くように）。"""
    idx = pd.bdate_range("2017-03-06", "2017-03-10")
    co3 = pd.Series([50.0, np.nan, 51.0, 52.0, 53.0], index=idx)
    lvl = mb.roll_adjusted_brent(pd.DataFrame({"co3": co3, "cl3": 40.0}, index=idx))
    assert np.isnan(lvl.iloc[1])
    assert lvl.iloc[-1] == pytest.approx(53.0)


# ---------------------------------------------------------------------------
# 週次
# ---------------------------------------------------------------------------


def test_weekly_anchors_wednesday_and_holiday() -> None:
    """基準日は週内（木〜水）の最終営業日。水曜が休場なら火曜。"""
    days = pd.bdate_range("2020-01-02", "2020-01-22").drop(pd.Timestamp("2020-01-15"))
    a = mb.weekly_anchors(days)
    assert a.loc["2020-01-06"] == pd.Timestamp("2020-01-08")
    assert a.loc["2020-01-09"] == pd.Timestamp("2020-01-14")  # 1/15（水）が休場
    assert a.loc["2020-01-16"] == pd.Timestamp("2020-01-22")


def test_weekly_anchors_drops_incomplete_last_week() -> None:
    """データが金曜で切れていれば、その週（木・金だけ）は除く。"""
    days = pd.bdate_range("2020-01-02", "2020-01-17")
    a = mb.weekly_anchors(days)
    assert a.max() == pd.Timestamp("2020-01-15")
    assert pd.Timestamp("2020-01-16") not in a.index


def test_compound_weekly_and_missing_day() -> None:
    """週内の複利。1 日でも欠損があればその週は欠損。最初の週は除く。"""
    days = pd.bdate_range("2020-01-02", "2020-01-22")
    r = pd.DataFrame({"a": 0.01, "b": 0.0}, index=days)
    r.loc["2020-01-13", "b"] = np.nan
    w = mb.compound_weekly(r, mb.weekly_anchors(days))
    assert list(w.index.strftime("%m-%d")) == ["01-15", "01-22"]
    assert w.loc["2020-01-15", "a"] == pytest.approx(1.01**5 - 1)
    assert np.isnan(w.loc["2020-01-15", "b"])
    assert w.loc["2020-01-22", "b"] == 0.0


def _macro_daily(days: pd.DatetimeIndex) -> pd.DataFrame:
    """日付の通し番号を値にした合成のマクロ系列。

    Args:
        days (pd.DatetimeIndex): 平日の行。

    Returns:
        pd.DataFrame: ``FACTOR_SERIES`` の系列と ``cl3`` / ``nifty``。
    """
    k = np.arange(len(days), dtype=float)
    out = pd.DataFrame(index=days)
    for col in ("usdinr", "m1ef", "gc1", "hg1", "vix", "nifty", "cl3"):
        out[col] = 100.0 * np.exp(0.001 * k)
    out["co3"] = 100.0 * np.exp(0.002 * k)  # 2 倍の速さ
    out["gind5yr"] = 6.0 + 0.01 * k
    out["usgg10yr"] = 2.0 + 0.02 * k
    return out


def test_weekly_factor_returns_alignment() -> None:
    """海外系列は基準日の 1 営業日前、インド国債は基準日の値で週次の変化を作る。"""
    days = pd.bdate_range("2019-06-03", "2019-08-30")
    daily = _macro_daily(days)
    anchors = pd.DatetimeIndex(["2019-07-03", "2019-07-10", "2019-07-17"])
    f = mb.weekly_factor_returns(daily, anchors, global_lag=1)
    # 7/3 → 7/10: 海外は 7/2 → 7/9（どちらも 5 営業日差）、インドは 7/3 → 7/10
    assert f.loc["2019-07-10", "inr"] == pytest.approx(0.001 * 5)
    assert f.loc["2019-07-10", "in_rate"] == pytest.approx(0.01 * 5)
    assert f.loc["2019-07-10", "us_rate"] == pytest.approx(0.02 * 5)
    assert f.loc["2019-07-10", "oil_inr"] == pytest.approx(
        f.loc["2019-07-10", "oil"] + f.loc["2019-07-10", "inr"]
    )
    assert np.isnan(f.iloc[0]).all()
    assert list(f.columns) == list(mb.FACTORS)


def test_weekly_factor_returns_foreign_lag_uses_previous_day() -> None:
    """基準日当日の海外の値は使わない（その日の値だけ跳ねても変化に入らない）。"""
    days = pd.bdate_range("2019-06-03", "2019-08-30")
    daily = _macro_daily(days)
    daily.loc["2019-07-10", "usdinr"] *= 2.0  # 基準日当日（インドの引け後に確定）
    anchors = pd.DatetimeIndex(["2019-07-03", "2019-07-10"])
    f = mb.weekly_factor_returns(daily, anchors, global_lag=1)
    assert f.loc["2019-07-10", "inr"] == pytest.approx(0.005)
    f0 = mb.weekly_factor_returns(daily, anchors, global_lag=0)
    assert f0.loc["2019-07-10", "inr"] == pytest.approx(0.005 + np.log(2.0))


# ---------------------------------------------------------------------------
# 回帰と縮小
# ---------------------------------------------------------------------------


def test_masked_ols_matches_lstsq_with_missing() -> None:
    """欠損のある列も、欠損を除いた lstsq と同じ係数・標準誤差になる。"""
    rng = np.random.default_rng(1)
    t = 120
    x = np.column_stack([np.ones(t), rng.normal(size=t), rng.normal(size=t)])
    y = x @ np.array([[0.1, 0.2], [1.0, -0.5], [2.0, 0.3]]) + 0.3 * rng.normal(
        size=(t, 2)
    )
    y[:30, 1] = np.nan
    x[5, 2] = np.nan  # 説明変数の欠損行は全銘柄で除く
    b, cov, n = mb.masked_ols(x, y, 50)
    assert n.tolist() == [119, 90]
    for j in range(2):
        ok = np.isfinite(y[:, j]) & np.isfinite(x).all(axis=1)
        bb, res, *_ = np.linalg.lstsq(x[ok], y[ok, j], rcond=None)
        s2 = float(res[0]) / (ok.sum() - 3)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(x[ok].T @ x[ok])))
        np.testing.assert_allclose(b[j], bb, rtol=1e-8)
        np.testing.assert_allclose(np.sqrt(np.diag(cov[j])), se, rtol=1e-8)


def test_masked_ols_min_obs_and_constant_regressor() -> None:
    """観測数が足りない列と、説明変数が定数（ランク落ち）の場合は NaN。"""
    t = 60
    x = np.column_stack([np.ones(t), np.arange(t, dtype=float)])
    y = np.column_stack([np.arange(t, dtype=float), np.full(t, np.nan)])
    y[:10, 1] = 1.0
    b, _, _ = mb.masked_ols(x, y, 52)
    assert np.isfinite(b[0]).all() and np.isnan(b[1]).all()
    xc = np.column_stack([np.ones(t), np.ones(t)])
    b2, _, _ = mb.masked_ols(xc, y[:, :1], 52)
    assert np.isnan(b2).all()


def test_shrink_to_sector_weights_and_pooling() -> None:
    """ウェイトは tau2 / (tau2 + se2)。小さいセクターは全体の事前分布、tau2 の上書きも効く。"""
    b = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0], index=list("abcdefg"))
    se = pd.Series(0.5, index=b.index)
    sec = pd.Series([1, 1, 1, 1, 1, 1, 2], index=b.index)
    shr, w, table = mb.shrink_to_sector(b, se, sec, min_size=3, winsor_q=0.0)
    tau2 = b.iloc[:6].var() - 0.25
    assert w["a"] == pytest.approx(tau2 / (tau2 + 0.25))
    assert shr["f"] == pytest.approx(3.5 + w["f"] * 2.5)
    assert 2 not in table.index  # 1 銘柄のセクター → 全体（-1）
    assert shr["g"] == pytest.approx(
        table.loc[-1, "mean"] + w["g"] * (10.0 - table.loc[-1, "mean"])
    )
    shr0, w0, _ = mb.shrink_to_sector(
        b, se, sec, min_size=3, winsor_q=0.0, tau2=pd.Series({1: 0.0})
    )
    assert (w0.iloc[:6] == 0).all() and shr0.iloc[:6].eq(3.5).all()


def test_shrink_to_sector_noise_only_gives_sector_mean() -> None:
    """セクター内のばらつきが推定誤差より小さければ完全にセクター平均へ縮む。"""
    b = pd.Series([0.9, 1.1, 1.0, 0.95, 1.05])
    se = pd.Series(1.0, index=b.index)
    shr, w, table = mb.shrink_to_sector(
        b, se, pd.Series(7, index=b.index), min_size=3, winsor_q=0.0
    )
    assert (w == 0).all()
    assert shr.eq(1.0).all()
    assert table.loc[7, "excess"] < 0 and table.loc[7, "tau2"] == 0


def test_add_shrinkage_smooths_excess_over_history() -> None:
    """事前分散は直近の月の excess の平均（先に溜めた値 + 当月）。"""
    idx = list("abcdefgh")
    est = pd.DataFrame(
        {("raw", "inr"): np.linspace(-1, 1, 8), ("se", "inr"): 0.1}, index=idx
    )
    est.columns = pd.MultiIndex.from_tuples(est.columns, names=["kind", "factor"])
    sec = pd.Series(1, index=idx)
    hist = {"inr": [pd.Series({1: -10.0, -1: -10.0})]}
    out, prior = mb.add_shrinkage(est, sec, ["inr"], hist, smooth_months=2)
    assert len(hist["inr"]) == 2
    assert prior.loc[("inr", 1), "tau2"] == 0.0  # (-10 + 正の値) / 2 < 0
    assert (out[("weight", "inr")] == 0).all()


# ---------------------------------------------------------------------------
# 推定全体
# ---------------------------------------------------------------------------


def _synthetic(seed: int = 0) -> dict:
    """真のベータが既知の合成データ（2 セクター、40 銘柄、160 週）。

    Args:
        seed (int): 乱数の種。

    Returns:
        dict: ``ret``, ``mkt``, ``fac``, ``members``, ``sector``, ``ref``, ``true_inr``。
    """
    rng = np.random.default_rng(seed)
    anchors = pd.date_range("2015-01-07", periods=160, freq="W-WED")
    fac = pd.DataFrame(
        rng.normal(scale=0.01, size=(160, len(mb.FACTORS))),
        index=anchors,
        columns=list(mb.FACTORS),
    )
    fac["oil_inr"] = fac["oil"] + fac["inr"]
    mkt = pd.Series(rng.normal(scale=0.02, size=160), index=anchors)
    bids = [f"IND{i:03d}1" for i in range(40)]
    true_inr = pd.Series(np.where(np.arange(40) < 20, 1.0, -1.0), index=bids)
    eps = rng.normal(scale=0.005, size=(160, 40))
    ret = pd.DataFrame(
        mkt.to_numpy()[:, None]
        + fac["inr"].to_numpy()[:, None] * true_inr.to_numpy()
        + eps,
        index=anchors,
        columns=bids,
    )
    me = pd.date_range("2016-01-31", "2017-12-31", freq="M")
    members = pd.DataFrame(True, index=me, columns=bids)
    members.iloc[:, -2:] = False  # 非構成銘柄
    sector = pd.DataFrame(
        np.where(np.arange(40) < 20, 45.0, 40.0)[None, :].repeat(len(me), 0),
        index=me,
        columns=bids,
    )
    ref = pd.Series(me - pd.offsets.BDay(0), index=me)
    return {
        "ret": ret,
        "mkt": mkt,
        "fac": fac,
        "members": members,
        "sector": sector,
        "ref": ref,
        "true_inr": true_inr,
    }


def test_rolling_betas_recovers_true_betas() -> None:
    """生ベータは真の値に近く、他のファクターのベータは 0 に近い。非構成銘柄は出ない。"""
    s = _synthetic()
    uni, multi, prior = mb.rolling_betas(
        s["ret"], s["mkt"], s["fac"], s["members"], s["sector"], s["ref"]
    )
    last = uni.index.get_level_values("date").max()
    u = uni.loc[last]
    assert len(u) == 38
    err = (u[("raw", "inr")] - s["true_inr"].reindex(u.index)).abs()
    assert err.max() < 0.2
    assert u[("raw", "gold")].abs().max() < 0.2
    assert u[("bmkt", "inr")].sub(1.0).abs().max() < 0.1
    m = multi.loc[last]
    assert (m[("raw", "inr")] - s["true_inr"].reindex(m.index)).abs().max() < 0.2
    # 同じセクターの真のベータは等しいので、縮小後はセクター平均に寄る（誤差が減る）
    err_shr = (u[("shrunk", "inr")] - s["true_inr"].reindex(u.index)).abs()
    assert err_shr.mean() <= err.mean() + 1e-12
    assert {"uni", "multi"} == set(prior.index.get_level_values("method"))


def test_rolling_betas_window_and_no_lookahead() -> None:
    """月末 t の推定は基準日 ≤ L_t の直近 104 週だけを使う（後のデータを変えても不変）。"""
    s = _synthetic(1)
    uni, *_ = mb.rolling_betas(
        s["ret"], s["mkt"], s["fac"], s["members"], s["sector"], s["ref"]
    )
    t = pd.Timestamp("2016-06-30")
    ret2 = s["ret"].copy()
    ret2.loc[ret2.index > s["ref"][t]] *= -3.0
    fac2 = s["fac"].copy()
    fac2.loc[fac2.index > s["ref"][t]] = 0.5
    uni2, *_ = mb.rolling_betas(
        ret2, s["mkt"], fac2, s["members"], s["sector"], s["ref"]
    )
    pd.testing.assert_frame_equal(uni.loc[t][["raw", "se"]], uni2.loc[t][["raw", "se"]])
    n_weeks = int((s["ret"].index <= s["ref"][t]).sum())
    assert uni.loc[t][("nobs", "inr")].max() == min(n_weeks, mb.WINDOW_WEEKS)
    last = uni.index.get_level_values("date").max()
    assert uni.loc[last][("nobs", "inr")].max() == mb.WINDOW_WEEKS


def test_rolling_betas_drops_stale_stock() -> None:
    """週次リターンの 25% 超がちょうど 0 の銘柄は推定しない。"""
    s = _synthetic(2)
    ret = s["ret"].copy()
    ret.iloc[::2, 0] = 0.0
    uni, *_ = mb.rolling_betas(
        ret, s["mkt"], s["fac"], s["members"], s["sector"], s["ref"]
    )
    assert s["ret"].columns[0] not in uni.index.get_level_values("bid")


def test_write_scores_members_only(tmp_path: Path) -> None:
    """縮小後ベータを ``beta_<factor>/YYYYMM.dat`` に書く。"""
    s = _synthetic(3)
    uni, *_ = mb.rolling_betas(
        s["ret"], s["mkt"], s["fac"], s["members"], s["sector"], s["ref"]
    )
    written = mb.write_scores(uni, tmp_path, end=201712)
    assert set(written) == {f"beta_{f}" for f in mb.FACTORS}
    ym = written["beta_inr"][-1]
    sc = read_score_file(tmp_path / "beta_inr" / f"{ym}.dat")
    assert len(sc) == 38
    t = to_timestamp(ym)
    np.testing.assert_allclose(
        sc.sort_index().to_numpy(),
        uni.loc[t][("shrunk", "inr")].sort_index().to_numpy(),
    )
    cov = mb.coverage_table(uni, s["members"])
    assert cov.loc["inr", "coverage"] == pytest.approx(1.0)
