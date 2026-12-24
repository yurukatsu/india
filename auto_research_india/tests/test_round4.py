"""第 4 ラウンド（RepRisk の新しい使い方）の部品のテスト（小さな合成データだけ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from auto_research_india.common import sig_reprisk as rr


def _months(start: str, n: int) -> pd.DatetimeIndex:
    """``start`` から ``n`` か月の月末。"""
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


def test_news_flags_use_only_past_values() -> None:
    """月 t のニュースの判定は、月 t + 1 以降の RRI を変えても変わらない。"""
    idx = _months("2015-01-31", 6)
    a = pd.DataFrame({"x": [0.0, 0.0, 8.0, 7.0, 7.0, 6.0]}, index=idx)
    b = a.copy()
    b.iloc[4:, 0] = [50.0, 0.0]
    na, qa, _ = rr.news_flags(a)
    nb, qb, _ = rr.news_flags(b)
    pd.testing.assert_frame_equal(na.iloc[:4], nb.iloc[:4])
    pd.testing.assert_frame_equal(qa.iloc[:4], qb.iloc[:4])
    assert bool(na.iloc[2, 0]) and not bool(qa.iloc[2, 0])


def test_news_and_quiet_are_disjoint_and_skip_small_rises() -> None:
    """0 < d1 < 5 はニュースあり・なしのどちらでもない。欠損の月も同じ。"""
    idx = _months("2015-01-31", 4)
    r = pd.DataFrame({"x": [10.0, 12.0, np.nan, 11.0]}, index=idx)
    n, q, d = rr.news_flags(r)
    assert not (n & q).any().any()
    assert not bool(n.iloc[1, 0]) and not bool(q.iloc[1, 0])
    assert not bool(n.iloc[3, 0]) and not bool(q.iloc[3, 0]) and np.isnan(d.iloc[3, 0])


def test_extremes_ignore_non_members() -> None:
    """構成外の銘柄は順位に入らない。"""
    idx = _months("2015-01-31", 1)
    ret = pd.DataFrame(
        [[-0.5] + [0.01 * i for i in range(10)]],
        index=idx,
        columns=["out"] + list("abcdefghij"),
    )
    mem = ret.notna()
    mem["out"] = False
    lo, hi = rr.extremes(ret, mem)
    assert not bool(lo.iloc[0]["out"])
    assert lo.iloc[0][list("ab")].all() and lo.iloc[0].sum() == 2
    assert hi.iloc[0].sum() == 2


def test_faded_requires_no_recent_rise() -> None:
    """過去 6 か月に RRI の上昇があれば、下がっていても風化とみなさない。"""
    idx = _months("2015-01-31", 16)
    path = [30.0] + [20.0 - i for i in range(15)]
    r = pd.DataFrame({"x": path, "y": path}, index=idx)
    r.iloc[12, 1] = r.iloc[11, 1] + 1.0  # y だけ 13 か月目に小さく上がる
    _, _, d = rr.news_flags(r)
    f = rr.faded_flag(r, d)
    assert bool(f.iloc[13, 0])
    assert not bool(f.iloc[13, 1])


def test_size_residual_removes_size_and_sector() -> None:
    """残差は各月の log 時価総額とセクターのダミーに直交する。"""
    idx = _months("2015-01-31", 1)
    rng = np.random.default_rng(1)
    cols = [f"s{i}" for i in range(60)]
    lcap = rng.normal(size=60)
    sec = np.repeat([10.0, 20.0, 30.0], 20)
    rri = np.clip(
        np.expm1(0.8 * lcap + sec / 10 + rng.normal(scale=0.5, size=60)), 0, None
    )
    res = rr.size_residual(
        pd.DataFrame([rri], index=idx, columns=cols),
        pd.DataFrame([np.exp(lcap)], index=idx, columns=cols),
        pd.DataFrame([sec], index=idx, columns=cols),
    ).iloc[0]
    assert abs(np.dot(res, lcap)) < 1e-8
    for s in (10.0, 20.0, 30.0):
        assert abs(res[sec == s].sum()) < 1e-8


def test_size_residual_needs_enough_names() -> None:
    """銘柄が足りない月は全て NaN。"""
    idx = _months("2015-01-31", 1)
    cols = list("abc")
    one = pd.DataFrame([[1.0, 2.0, 3.0]], index=idx, columns=cols)
    assert rr.size_residual(one, one, one * 0 + 10).isna().all().all()
