"""s12: インドの暦（Heston–Sadka の季節性）のシグナル（第 3 ラウンド）。

計画（[PLAN_round3.md](../PLAN_round3.md) の s12）の 4 本を作る。スコア月 ``t`` のシグナルは、翌月（``t+1``）と
同じ暦月の、過去の年（1〜:data:`MAX_YEARS` 年前、:data:`MIN_YEARS` 年以上あるもの）の月次リターンの平均。
リターンは :func:`data.returns`（封印つき）の、スコア月 ``t`` 以前の行だけを使う。

| シグナル | 種類 | 向き | 定義 |
| --- | --- | --- | --- |
| ``cal:hs_stock`` | rank | +1 | 自社の同じ暦月の平均リターン |
| ``cal:hs_gics`` | rank | +1 | 同じ GICS 産業（6 桁、その月の構成銘柄）の他社の ``hs_stock`` の等ウェイト平均（自社を除く、2 社以上） |
| ``cal:hs_rbics`` | rank | +1 | 事業構成の似た他社の ``hs_stock`` の類似度加重平均（第 1 ラウンドの類似度、2013-07〜） |
| ``cal:hs_other`` | rank | −1 | 自社の、同じ暦月以外の月の平均リターン（同じ 10 年、36 か月以上） |

Examples:
    >>> from auto_research_india.common import sig_calendar as sc
    >>> hs = sc.same_month_mean(r)  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.signals import gics

from . import standalone as sa
from . import structure
from .sig_hier import peer_return

FAMILY: str = "calendar"
#: 過去の年の最大数
MAX_YEARS: int = 10
#: 同じ暦月の平均に要る年数
MIN_YEARS: int = 3
#: 他の月の平均に要る月数
MIN_OTHER: int = 36

#: シグナル名 → (向き, 仮説)
SIGNALS: dict[str, tuple[int, str]] = {
    "cal:hs_stock": (1, "銘柄の季節性（決算の時期・配当の時期）"),
    "cal:hs_gics": (1, "産業の暦（祭事期・モンスーン・年度末）"),
    "cal:hs_rbics": (1, "事業の暦は GICS より事業構成の方が正確に捉える"),
    "cal:hs_other": (-1, "Heston–Sadka の対照（他の月が強い銘柄は翌月に弱い）"),
}


def same_month_mean(
    ret: pd.DataFrame, max_years: int = MAX_YEARS, min_years: int = MIN_YEARS
) -> pd.DataFrame:
    """行 ``t`` に、月 ``t+1`` と同じ暦月の過去の年のリターンの平均を置く。

    月 ``t+1−12k``（k = 1..``max_years``）のリターンは、行 ``t`` から見て ``12k−1`` か月前の行にある。

    Args:
        ret (pd.DataFrame): 月末 × 銘柄の当月リターン（行は連続した月末であること）。
        max_years (int): 遡る年数。
        min_years (int): 平均に要る年数。

    Returns:
        pd.DataFrame: ``ret`` と同じ形。

    Examples:
        >>> idx = pd.date_range("2000-01-31", periods=48, freq="M")
        >>> r = pd.DataFrame({"a": [1.0 if m.month == 2 else 0.0 for m in idx]}, index=idx)
        >>> s = same_month_mean(r, max_years=3, min_years=3)
        >>> s.loc["2003-01-31", "a"], s.loc["2003-02-28", "a"]
        (1.0, 0.0)
    """
    _check_monthly(ret)
    lags = [ret.shift(12 * k - 1) for k in range(1, max_years + 1)]
    stack = np.stack([x.to_numpy(dtype=float) for x in lags])
    ok = np.isfinite(stack)
    n = ok.sum(axis=0)
    total = np.where(ok, stack, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n >= min_years, total / n, np.nan)
    return pd.DataFrame(m, index=ret.index, columns=ret.columns)


def other_month_mean(
    ret: pd.DataFrame, max_years: int = MAX_YEARS, min_obs: int = MIN_OTHER
) -> pd.DataFrame:
    """行 ``t`` に、過去 ``12·max_years`` か月（月 ``t+1−j``、j = 1..120）のうち、月 ``t+1`` と同じ暦月を除いた
    月のリターンの平均を置く。

    Args:
        ret (pd.DataFrame): 月末 × 銘柄の当月リターン（行は連続した月末）。
        max_years (int): 遡る年数。
        min_obs (int): 平均に要る月数。

    Returns:
        pd.DataFrame: ``ret`` と同じ形。

    Examples:
        >>> idx = pd.date_range("2000-01-31", periods=48, freq="M")
        >>> r = pd.DataFrame({"a": [1.0 if m.month == 2 else 0.0 for m in idx]}, index=idx)
        >>> other_month_mean(r, max_years=3, min_obs=30).loc["2003-01-31", "a"]
        0.0
    """
    _check_monthly(ret)
    s = np.zeros(ret.shape)
    n = np.zeros(ret.shape)
    for j in range(1, 12 * max_years + 1):
        if j % 12 == 0:
            continue
        xs = ret.shift(j - 1).to_numpy(dtype=float)
        ok = np.isfinite(xs)
        s += np.where(ok, xs, 0.0)
        n += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n >= min_obs, s / n, np.nan)
    return pd.DataFrame(m, index=ret.index, columns=ret.columns)


def _check_monthly(ret: pd.DataFrame) -> None:
    """行が連続した月末であることを確かめる（シフトで暦月を数えるため）。"""
    idx = pd.DatetimeIndex(ret.index)
    full = pd.date_range(idx.min(), idx.max(), freq="M")
    if len(full) != len(idx) or not (full == idx).all():
        raise ValueError("ret の行は連続した月末でなければならない")


def gics_peer_mean(x: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """同じ GICS 産業（6 桁）の他社の平均（自社を除く、その月の構成銘柄、2 社以上）。

    Args:
        x (pd.DataFrame): スコア月 × 銘柄の値。
        members (pd.DataFrame): スコア月 × 銘柄の構成フラグ。

    Returns:
        pd.DataFrame: ``members`` と同じ形（構成外は NaN）。
    """
    mem = members.astype(bool)
    ind = (gics().reindex(index=mem.index, columns=mem.columns) // 100).where(mem)
    xv = x.reindex(index=mem.index, columns=mem.columns).where(mem)
    rows = {}
    for t in mem.index:
        rows[t] = structure._gics_average(ind.loc[t], xv.loc[t])
    out = pd.DataFrame(rows).T.reindex(index=mem.index, columns=mem.columns)
    return out.astype(float).where(mem)


def _returns() -> pd.DataFrame:
    """スコア月までの月次リターン（行は連続した月末）。"""
    r = data.returns("rtn")
    r = r.loc[r.index <= config.last_score_month()]
    full = pd.date_range(r.index.min(), r.index.max(), freq="M")
    return r.reindex(full)


@lru_cache(maxsize=1)
def panels() -> dict[str, pd.DataFrame]:
    """s12 の全シグナルのパネル（スコア月 × 銘柄）。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 値。

    Examples:
        >>> p = panels()  # doctest: +SKIP
        >>> sorted(p) == sorted(SIGNALS)  # doctest: +SKIP
        True
    """
    r = _returns()
    hs = same_month_mean(r)
    mem = data.members()
    out = {
        "cal:hs_stock": hs,
        "cal:hs_other": other_month_mean(r),
        "cal:hs_gics": gics_peer_mean(hs, mem),
    }
    comp_months = set(structure.composition()["month"].unique())
    months = [t for t in mem.index if t in comp_months]
    out["cal:hs_rbics"] = peer_return(hs, mem, structure.similarity, months)
    return out


def specs() -> list[sa.Spec]:
    """s12 のシグナルを :class:`~auto_research_india.common.standalone.Spec` の一覧で返す。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順。

    Examples:
        >>> [s.name for s in specs()]  # doctest: +SKIP
        ['cal:hs_stock', 'cal:hs_gics', 'cal:hs_rbics', 'cal:hs_other']
    """
    p = panels()
    return [
        sa.Spec(name, FAMILY, p[name], sign=sign, kind="rank", hypothesis=hyp)
        for name, (sign, hyp) in SIGNALS.items()
    ]
