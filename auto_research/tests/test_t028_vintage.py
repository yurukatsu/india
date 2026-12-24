"""t028（四半期ごとの学び直しと、直近の世代の予測の平均）の部品のテスト。

確認 2（リークが無いこと）の単体テストを含む。合成データだけを使うので、数秒で終わる。

- 世代の日付・予測の窓・封印の境（2021-12-31 以降の世代は作らず、2021-12 より後は予測しない）。
- リーク: 学習の形成月は ``t_v − 3`` か月まで、予測は ``t_v`` より後だけ（学習器を記録用の偽物に差し替えて確かめる）。
- 12 月末・1 世代にすると ``ml.walkforward`` と完全に一致する（リッジと LightGBM、合成データ）。
- 世代の平均・判定・報告の部品。

実行: ``uv run pytest auto_research/tests/test_t028_vintage.py -q``
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from auto_research.common import ml
from auto_research.t028_vintage_average import report as rp
from auto_research.t028_vintage_average import vintage as vt
from auto_research.t028_vintage_average.guards import close_csv, same_frame

ME = pd.offsets.MonthEnd()


def _panel(
    start: str = "2004-01-31",
    end: str = "2010-12-31",
    n_bids: int = 40,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """合成の特徴量と目的変数。列 ``mnum`` は月の通し番号（学習器の偽物が月を読むため）。

    Args:
        start (str): 最初の月末。
        end (str): 最後の月末。
        n_bids (int): 銘柄数。
        seed (int): 乱数種。

    Returns:
        tuple[pd.DataFrame, pd.Series]: (月, 銘柄) × 特徴量（float32、欠損あり）と目的変数（月ごとの順位）。
    """
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="M")
    bids = [f"b{i:02d}" for i in range(n_bids)]
    idx = pd.MultiIndex.from_product([months, bids], names=["month", "bid"])
    X = pd.DataFrame(
        rng.random((len(idx), 4)), index=idx, columns=["f0", "f1", "f2", "f3"]
    )
    X.iloc[::7, 1] = np.nan
    X["mnum"] = np.asarray(vt.month_number(idx.get_level_values("month")), float)
    X = X.astype("float32")
    signal = X["f2"].astype(float) * 0.4 + rng.random(len(idx)) * 0.6
    y = signal.groupby(level="month").rank(pct=True)
    return X, y


def _months(start: str, end: str) -> pd.DatetimeIndex:
    """月末の並び。

    Args:
        start (str): 最初の月末。
        end (str): 最後の月末。

    Returns:
        pd.DatetimeIndex: 月末。
    """
    return pd.date_range(start, end, freq="M")


def test_vintage_dates_main_and_annual() -> None:
    """本命は 2007-03〜2021-09 の 59 世代（3 か月ごと）、年 1 回は 2007-12〜2020-12 の 14 世代。"""
    q = vt.vintage_dates(vt.FIRST, vt.STEP_MONTHS)
    assert len(q) == 59
    assert q[0] == pd.Timestamp("2007-03-31")
    assert q[-1] == pd.Timestamp("2021-09-30")
    assert (np.diff(np.asarray(vt.month_number(q))) == 3).all()
    assert (q < pd.Timestamp("2021-12-31")).all()
    a = vt.vintage_dates(vt.FIRST_ANNUAL, 12)
    assert len(a) == 14
    assert a[0] == pd.Timestamp("2007-12-31")
    assert a[-1] == pd.Timestamp("2020-12-31")


def test_seal_no_vintage_at_or_after_dev_end() -> None:
    """2021-12-31 以降の世代は作らず、渡しても学習しない。"""
    d = vt.vintage_dates(pd.Timestamp("2021-06-30"), 3)
    assert list(d) == [pd.Timestamp("2021-06-30"), pd.Timestamp("2021-09-30")]
    X, y = _panel("2019-01-31", "2021-12-31")
    with pytest.raises(ValueError):
        vt.fit_vintages(
            X,
            y,
            pd.DatetimeIndex([pd.Timestamp("2021-12-31")]),
            12,
            "ridge",
            months=_months("2020-01-31", "2021-12-31"),
        )


def test_predict_months_window_and_seal() -> None:
    """予測の窓は (t_v + lo, t_v + hi] で、封印の境（2021-12）より後の月は入らない。"""
    m = _months("2020-01-31", "2022-12-31")
    w = vt.predict_months(pd.Timestamp("2021-09-30"), 0, 12, m)
    assert list(w.strftime("%Y-%m")) == ["2021-10", "2021-11", "2021-12"]
    w2 = vt.predict_months(pd.Timestamp("2020-03-31"), 12, 24, m)
    assert w2[0] == pd.Timestamp("2021-04-30") and w2[-1] == pd.Timestamp("2021-12-31")
    assert vt.predict_months(pd.Timestamp("2020-12-31"), 0, 3, m)[0] == pd.Timestamp(
        "2021-01-31"
    )


class _RidgeSpy:
    """``ml._ridge_predict`` の代わりに、学習と予測の月（列 ``mnum``）を記録する偽物。"""

    def __init__(self, col: int) -> None:
        """記録の入れ物を作る。

        Args:
            col (int): 月の通し番号の列の位置。

        Returns:
            None
        """
        self.col = col
        self.calls: list[tuple[float, float, float]] = []

    def __call__(self, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        """学習の最後の月と、予測の最初・最後の月を記録し、適当な予測を返す。

        Args:
            Xtr (np.ndarray): 学習の特徴量。
            ytr (np.ndarray): 学習の目的変数。
            Xte (np.ndarray): 予測する特徴量。

        Returns:
            np.ndarray: 予測（特徴量の 1 列目）。
        """
        assert len(Xtr) == len(ytr)
        c = self.col
        self.calls.append((Xtr[:, c].max(), Xte[:, c].min(), Xte[:, c].max()))
        return np.nan_to_num(Xte[:, 0])


def _expected_vintages(
    dates: pd.DatetimeIndex, months: pd.DatetimeIndex, window: int
) -> list[pd.Timestamp]:
    """予測する月がある（学習される）世代。

    Args:
        dates (pd.DatetimeIndex): 世代の日付。
        months (pd.DatetimeIndex): スコア月。
        window (int): 予測の窓（月）。

    Returns:
        list[pd.Timestamp]: 学習される世代。
    """
    return [t for t in dates if len(vt.predict_months(t, 0, window, months))]


def test_no_leak_ridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """どの世代も t_v − 3 か月より後の形成月で学習せず、t_v 以前や窓の外を予測しない（リッジ）。"""
    X, y = _panel()
    months = _months("2006-01-31", "2010-12-31")
    spy = _RidgeSpy(list(X.columns).index("mnum"))
    monkeypatch.setattr(ml, "_ridge_predict", spy)
    dates = vt.vintage_dates(pd.Timestamp("2005-03-31"), 3)
    pct, log = vt.fit_vintages(X, y, dates, 12, "ridge", months=months)
    expect = _expected_vintages(dates, months, 12)
    assert len(spy.calls) == len(expect) == len(log)
    for t_v, (tr_max, te_min, te_max) in zip(expect, spy.calls, strict=True):
        n = vt.month_number(t_v)
        assert tr_max <= n - 3
        assert te_min >= n + 1
        assert te_max <= n + 12
    assert all(vt.leak_check(pct, log, 3, 12).values())


class _FakeLGBM:
    """``lgb.LGBMRegressor`` の代わりに、学習と予測の月を記録する偽物。"""

    fits: ClassVar[list[float]] = []
    predicts: ClassVar[list[tuple[float, float]]] = []
    col: ClassVar[int] = 0

    def __init__(self, **kwargs: object) -> None:
        """設定を受け取る（使わない）。

        Args:
            **kwargs (object): LightGBM の設定。

        Returns:
            None
        """
        self.kwargs = kwargs

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> _FakeLGBM:
        """学習の最後の月を記録する。

        Args:
            X (np.ndarray): 学習の特徴量。
            y (np.ndarray): 目的変数。
            sample_weight (np.ndarray | None): 重み（使わない）。

        Returns:
            _FakeLGBM: 自分。
        """
        _FakeLGBM.fits.append(float(X[:, _FakeLGBM.col].max()))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """予測の月を記録し、適当な予測を返す。

        Args:
            X (np.ndarray): 予測する特徴量。

        Returns:
            np.ndarray: 予測。
        """
        c = _FakeLGBM.col
        _FakeLGBM.predicts.append((float(X[:, c].min()), float(X[:, c].max())))
        return np.nan_to_num(X[:, 0])


def test_no_leak_lgbm_and_extension_is_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LightGBM でもリークが無く、先の予測（extend）は本命の窓とは別の呼び出しになる。"""
    X, y = _panel()
    months = _months("2006-01-31", "2010-12-31")
    _FakeLGBM.fits, _FakeLGBM.predicts = [], []
    _FakeLGBM.col = list(X.columns).index("mnum")
    monkeypatch.setattr(vt.lgb, "LGBMRegressor", _FakeLGBM)
    dates = vt.vintage_dates(pd.Timestamp("2005-12-31"), 12)
    seeds = (0, 1, 2)
    pct, log = vt.fit_vintages(
        X, y, dates, 12, "regression", extend=12, seeds=seeds, months=months
    )
    trained = [t for t in dates if len(vt.predict_months(t, 0, 24, months))]
    assert len(_FakeLGBM.fits) == len(trained) * len(seeds)
    for i, t_v in enumerate(trained):
        n = vt.month_number(t_v)
        assert max(_FakeLGBM.fits[i * 3 : i * 3 + 3]) <= n - 3
    # 予測の呼び出し: 各世代で、本命の窓（1〜12 か月先）と先の窓（13〜24 か月先）が別々
    k = 0
    for t_v in trained:
        n = vt.month_number(t_v)
        for lo, hi in ((0, 12), (12, 24)):
            if not len(vt.predict_months(t_v, lo, hi, months)):
                continue
            for _ in seeds:
                a, b = _FakeLGBM.predicts[k]
                assert n + lo + 1 <= a and b <= n + hi
                k += 1
    assert k == len(_FakeLGBM.predicts)
    assert all(vt.leak_check(pct, log, 3, 24).values())


def test_annual_single_vintage_matches_ml_walkforward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """12 月末・1 世代にすると ``ml.walkforward`` と完全に一致する（リッジと LightGBM）。"""
    X, y = _panel(n_bids=60)
    X = X.drop(columns="mnum")
    months = _months("2006-01-31", "2009-12-31")
    monkeypatch.setattr(ml.data, "score_months", lambda start=None: months)
    params = {"n_estimators": 20, "min_child_samples": 20, "n_jobs": 1}
    for objective in ("ridge", "regression"):
        ref = ml.walkforward(X, y, 3, objective=objective, params=params, seeds=(0, 1))
        score, pct, _ = vt.walkforward_vintages(
            X,
            y,
            objective=objective,
            step_months=12,
            n_vintages=1,
            first=pd.Timestamp("2005-12-31"),
            extend=12,
            seeds=(0, 1),
            params=params,
            months=months,
        )
        res = same_frame(score, ref)
        assert res["exact"], (objective, res)
        # 先の予測（13〜24 か月先）も残っている（診断 2 で使う）
        age = np.asarray(vt.month_number(pct.index.get_level_values("month"))) - (
            np.asarray(vt.month_number(pct.index.get_level_values("vintage")))
        )
        assert age.max() > 12


def test_average_vintages_quarterly_k4() -> None:
    """月 m は t_v ∈ [m − 12, m − 1] の 4 世代の平均。2008-01 以降は常に 4 世代、平均の古さは 6.5 か月。"""
    dates = vt.vintage_dates(vt.FIRST, 3)
    months = _months("2008-01-31", "2021-12-31")
    rows = []
    for t_v in dates:
        for m in vt.predict_months(t_v, 0, 12, months):
            age = vt.month_number(m) - vt.month_number(t_v)
            rows.append((t_v, m, "x", float(age)))
    df = pd.DataFrame(rows, columns=["vintage", "month", "bid", "age"])
    pct = df.set_index(["vintage", "month", "bid"])["age"]
    score, count = vt.average_vintages(pct, 4, 3)
    assert (count == 4).all()
    assert len(score) == len(months)
    ages = score["x"]
    # 1 月は 1・4・7・10 か月（平均 5.5）、2 月 6.5、3 月 7.5 → 年平均 6.5
    assert ages.loc["2015-01-31"] == pytest.approx(5.5)
    assert ages.loc["2015-03-31"] == pytest.approx(7.5)
    assert ages.mean() == pytest.approx(6.5)
    # 1 世代（平均しない）は直近の四半期末だけ: 古さ 1〜3 か月、平均 2
    s1, c1 = vt.average_vintages(pct, 1, 3)
    assert (c1 == 1).all() and s1["x"].mean() == pytest.approx(2.0)


def test_average_vintages_annual_k2() -> None:
    """年 1 回・2 世代は前年と前々年の 12 月の世代（古さの平均 12.5 か月）。最初の年は 1 世代だけ。"""
    dates = vt.vintage_dates(vt.FIRST_ANNUAL, 12)
    months = _months("2008-01-31", "2021-12-31")
    rows = []
    for t_v in dates:
        for m in vt.predict_months(t_v, 0, 24, months):
            age = vt.month_number(m) - vt.month_number(t_v)
            rows.append((t_v, m, "x", float(age)))
    df = pd.DataFrame(rows, columns=["vintage", "month", "bid", "age"])
    pct = df.set_index(["vintage", "month", "bid"])["age"]
    score, count = vt.average_vintages(pct, 2, 12)
    assert (count.loc[:"2008-12-31"] == 1).all()
    assert (count.loc["2009-01-31":] == 2).all()
    assert score["x"].loc["2009-01-31":].mean() == pytest.approx(12.5)
    s1, _ = vt.average_vintages(pct, 1, 12)
    assert s1["x"].mean() == pytest.approx(6.5)


def test_leak_check_flags_violations() -> None:
    """予測が世代以前、窓の外、学習が t_v − 3 か月より後なら、確認が落ちる。"""
    t_v = pd.Timestamp("2015-12-31")
    idx = pd.MultiIndex.from_tuples(
        [
            (t_v, pd.Timestamp("2015-12-31"), "a"),
            (t_v, pd.Timestamp("2017-01-31"), "a"),
        ],
        names=["vintage", "month", "bid"],
    )
    res = vt.leak_check(pd.Series([0.5, 0.5], index=idx), None, 3, 12)
    assert not res["predict_after_vintage"]
    assert not res["predict_within_window"]
    log = pd.DataFrame(
        {"vintage": [t_v], "max_train_month": [pd.Timestamp("2015-10-31")]}
    )
    ok_idx = pd.MultiIndex.from_tuples(
        [(t_v, pd.Timestamp("2016-01-31"), "a")], names=["vintage", "month", "bid"]
    )
    res2 = vt.leak_check(pd.Series([0.5], index=ok_idx), log, 3, 12)
    assert not res2["train_until_vintage_minus_h"]


def test_pooled_decision_rules() -> None:
    """5 条件と、そろっていないときの不採用。"""
    idx = _months("2009-01-31", "2021-12-31")
    rng = np.random.default_rng(1)
    good = {
        k: pd.Series(0.002 + rng.normal(0, 0.001, len(idx)), index=idx)
        for k in vt.SPECS
    }
    dec = rp.pooled_decision(good, {k: 0.1 for k in good})
    assert dec["adopted"] and dec["n_positive"] == 6 and dec["wins"] == 3
    # 2 つが負なら (4) が落ちる
    two_neg = dict(good)
    for k in ("t016", "t017"):
        two_neg[k] = -good[k]
    dec2 = rp.pooled_decision(two_neg, {k: 0.1 for k in good})
    assert not dec2["c4"] and not dec2["adopted"]
    # 清算後の差の平均が負なら (5) が落ちる
    dec3 = rp.pooled_decision(good, {k: -0.1 for k in good})
    assert not dec3["c5"] and not dec3["adopted"]
    # そろっていない（早期の打ち切り）なら不採用
    part = {k: good[k] for k in ("t014", "t021")}
    dec4 = rp.pooled_decision(part, {k: 0.1 for k in part})
    assert not dec4["complete"] and not dec4["adopted"]
    # D の平均と t は、6 つの差の平均の系列から
    D = pd.DataFrame(good).mean(axis=1)
    assert dec["mean"] == pytest.approx(D.mean() * 1200)


def test_early_stop() -> None:
    """負が 2 つで打ち切る。"""
    assert not rp.early_stop({"t014": -0.1, "t021": 0.2, "t019": 0.0})
    assert rp.early_stop({"t014": -0.1, "t021": 0.2, "t019": -0.3})


def test_turnover_and_mechanism_check() -> None:
    """暦月ごとの回転率と、仕組みの確認（1 月 −30% 以上、1・4・7・10 月の合計が下がる）。"""
    idx = _months("2009-01-31", "2010-12-31")
    base = pd.Series(0.05, index=idx)
    base[base.index.month == 1] = 0.20
    tb = rp.turnover_by_month(pd.DataFrame({"turnover": base}))
    assert tb["jan"] == pytest.approx(0.20) and tb["other"] == pytest.approx(0.05)
    assert tb["annual"] == pytest.approx(0.20 + 11 * 0.05)
    new = base.copy()
    new[new.index.month == 1] = 0.12
    new[new.index.month.isin([4, 7, 10])] = 0.07
    tn = rp.turnover_by_month(pd.DataFrame({"turnover": new}))
    mech = rp.mechanism_check(tb, tn)
    assert mech["jan_drop"] == pytest.approx(0.4)
    assert mech["delta_switch_sum"] == pytest.approx(-0.08 + 3 * 0.02)
    assert mech["ok"]
    absorbed = new.copy()
    absorbed[absorbed.index.month.isin([4, 7, 10])] = 0.09
    mech2 = rp.mechanism_check(
        tb, rp.turnover_by_month(pd.DataFrame({"turnover": absorbed}))
    )
    assert mech2["jan_ok"] and not mech2["not_absorbed"] and not mech2["ok"]


def test_rank_autocorr_and_top_overlap() -> None:
    """順位相関と上位 10% の重なり（逆順なら −1 と 0）。"""
    idx = _months("2008-12-31", "2009-02-28")
    vals = np.vstack([np.arange(50.0), np.arange(50.0)[::-1], np.arange(50.0)[::-1]])
    s = pd.DataFrame(vals, index=idx)
    ac = rp.rank_autocorr(s)
    assert ac.loc["2009-01-31"] == pytest.approx(-1.0)
    assert ac.loc["2009-02-28"] == pytest.approx(1.0)
    ov = rp.top_overlap(s)
    assert ov.loc["2009-01-31"] == 0.0 and ov.loc["2009-02-28"] == 1.0
    g = rp.by_group(ac)
    assert g["jan"] == pytest.approx(-1.0) and g["other"] == pytest.approx(1.0)


def test_guard_helpers() -> None:
    """完全一致の判定と、CSV（有効数字 6 桁）との比較。"""
    a = pd.DataFrame({"x": [0.1, np.nan], "y": [0.3, 0.4]})
    assert same_frame(a, a.copy())["exact"]
    b = a.copy()
    b.iloc[0, 0] = 0.1 + 1e-15
    assert not same_frame(b, a)["exact"]
    c = a.copy()
    c.iloc[1, 0] = 0.0
    assert not same_frame(c, a)["nan_match"]
    s = pd.Series([1.234567, 0.0, -2e-9, np.nan])
    saved = pd.Series([float(f"{v:.6g}") for v in s])
    assert close_csv(s, saved)["ok"]
    assert not close_csv(s * 1.001, saved)["ok"]
