"""第 3 ラウンドの部品（上場・暦・外国資金・局面・条件付け）のテスト（小さな合成データだけ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research_india.common import sig_calendar as sc
from auto_research_india.common import sig_flow as sf
from auto_research_india.common import sig_listing as sl
from auto_research_india.common import state as st


def _months(start: str, n: int) -> pd.DatetimeIndex:
    """``start`` から ``n`` か月の月末。"""
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


# --------------------------------------------------------------------------- s11 上場
def test_age_months_is_nan_before_listing() -> None:
    """上場前の月と上場日の分からない銘柄は NaN、上場後は月数が増える。"""
    first = pd.Series(pd.to_datetime(["2010-06-15", None]), index=["a", "b"])
    age = sl.age_months(first, _months("2010-05-31", 3))
    assert np.isnan(age.loc["2010-05-31", "a"])
    assert age.loc["2010-07-31", "a"] > age.loc["2010-06-30", "a"] >= 0
    assert age["b"].isna().all()


def test_lockin_dates_follow_the_2021_rule() -> None:
    """2021-08 より前の上場は 12・36 か月、以降は 6・18 か月。"""
    first = pd.Series(
        pd.to_datetime(["2021-07-31", "2021-08-01"]), index=["old", "new"]
    )
    short, long = sl.lockin_dates(first)
    assert short["old"] == pd.Timestamp("2022-07-31")
    assert long["old"] == pd.Timestamp("2024-07-31")
    assert short["new"] == pd.Timestamp("2022-02-01")
    assert long["new"] == pd.Timestamp("2023-02-01")


def test_falls_next_month_uses_only_the_next_month() -> None:
    """スコア月の月末ちょうどは入らず、翌月の月末は入る。"""
    d = pd.Series(
        pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-01"]), index=list("abc")
    )
    hit = sl.falls_next_month(d, pd.DatetimeIndex(["2010-01-31"])).iloc[0]
    assert hit.tolist() == [False, True, False]


# --------------------------------------------------------------------------- s12 暦
def test_same_month_mean_uses_only_past_years() -> None:
    """行 t の値は月 t+1 と同じ暦月の過去の値だけで決まり、月 t+1 以降を変えても変わらない。"""
    idx = _months("2000-01-31", 60)
    rng = np.random.default_rng(0)
    r = pd.DataFrame({"a": rng.normal(0, 0.05, 60)}, index=idx)
    t = pd.Timestamp("2004-01-31")
    base = sc.same_month_mean(r, max_years=4, min_years=3).loc[t, "a"]
    expect = r.loc[(r.index.month == 2) & (r.index.year <= 2003), "a"].mean()
    assert base == pytest.approx(expect)
    r2 = r.copy()
    r2.loc[r2.index > t] = 9.9
    assert sc.same_month_mean(r2, max_years=4, min_years=3).loc[
        t, "a"
    ] == pytest.approx(base)


def test_other_month_mean_excludes_the_same_month() -> None:
    """同じ暦月の値を変えても他の月の平均は変わらない。"""
    idx = _months("2000-01-31", 48)
    r = pd.DataFrame({"a": np.arange(48, dtype=float)}, index=idx)
    t = pd.Timestamp("2003-01-31")
    base = sc.other_month_mean(r, max_years=3, min_obs=30).loc[t, "a"]
    r2 = r.copy()
    r2.loc[r2.index.month == 2, "a"] = 1e6
    assert sc.other_month_mean(r2, max_years=3, min_obs=30).loc[
        t, "a"
    ] == pytest.approx(base)


def test_calendar_rejects_gaps() -> None:
    """行が連続した月末でなければ止まる（シフトで暦月を数えるため）。"""
    idx = _months("2000-01-31", 24).delete(5)
    r = pd.DataFrame({"a": 0.0}, index=idx)
    with pytest.raises(ValueError):
        sc.same_month_mean(r)


# --------------------------------------------------------------------------- s13 外国資金
def test_month_values_take_the_day_before_reference() -> None:
    """基準日（インドの最終取引日）当日の海外の値は使わない。"""
    d = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.to_datetime(["2020-01-29", "2020-01-30", "2020-01-31", "2020-02-27"]),
    )
    ref = pd.Series(
        pd.to_datetime(["2020-01-31", "2020-02-28"]),
        index=pd.to_datetime(["2020-01-31", "2020-02-29"]),
    )
    assert sf.month_values(d, ref).tolist() == [2.0, 4.0]


# --------------------------------------------------------------------------- s15 局面
def test_standardize_has_no_lookahead() -> None:
    """行 t の標準化値は t より後の値を変えても変わらない。"""
    x = pd.DataFrame({"a": np.arange(50, dtype=float) ** 0.5})
    z = st.standardize(x, min_history=10)
    x2 = x.copy()
    x2.iloc[30:] = 100.0
    z2 = st.standardize(x2, min_history=10)
    assert np.allclose(z.iloc[:30], z2.iloc[:30], equal_nan=True)


def test_state_regression_recovers_slope() -> None:
    """y = 0.002 z + ノイズ の傾きは約 2.4%/年 / 1 SD で、t は正。"""
    idx = _months("2010-01-31", 120)
    rng = np.random.default_rng(3)
    z = pd.Series(rng.normal(size=120), index=idx)
    y = 0.002 * z + rng.normal(0, 0.001, 120)
    r = st.state_regression(y, z, idx[0], idx[-1])
    assert r["slope"] == pytest.approx(2.4, abs=0.3)
    assert r["slope_t"] > 5
