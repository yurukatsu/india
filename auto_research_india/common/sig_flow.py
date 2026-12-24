"""s13: 外国資金の価格圧力のシグナル（第 3 ラウンド）。

計画（[PLAN_round3.md](../PLAN_round3.md) の s13）の 3 本を作る。FPI の売買は EM 全体のリスク選好で一斉に動き、
国内の価格に一時的な圧力を残す、という仮説。感応度 × 先月のファクターの動きが大きい銘柄ほど、翌月に戻る（向き −1）。

- 感応度: ``alpha/macro_beta/beta_em`` / ``beta_inr``（104 週の部分ベータ、セクター平均への縮小、月末 ``t`` までの週、
  2014-01〜）。
- ファクター: ``data/macro/daily.pkl`` の ``m1ef``（MSCI EM、USD）と ``usdinr``（+ = ルピー安）。月 ``t`` の値は、
  インドの月の最終取引日より前の日（海外の引けはインドの引けの後なので 1 日前）の最後の値。最終スコア月より後は使わない。

| シグナル | 種類 | 向き | 定義 |
| --- | --- | --- | --- |
| ``flow:em1`` | rank | −1 | beta_em × EM の月 ``t`` の対数リターン |
| ``flow:em3`` | rank | −1 | beta_em × EM の 3 か月（``t−2``〜``t``）の対数リターン |
| ``flow:inr1`` | rank | −1 | beta_inr × USDINR の月 ``t`` の対数変化 |

Examples:
    >>> from auto_research_india.common import sig_flow as sf
    >>> f = sf.factor_changes()  # doctest: +SKIP
    >>> f.columns.tolist()  # doctest: +SKIP
    ['em1', 'em3', 'inr1']
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import config, data

from . import standalone as sa

FAMILY: str = "flow"
MACRO_DAILY = config.ROOT / "data" / "macro" / "daily.pkl"

#: シグナル名 → (ベータ, ファクターの変化の列, 向き, 仮説)
SIGNALS: dict[str, tuple[str, str, int, str]] = {
    "flow:em1": ("beta_em", "em1", -1, "FPI の一斉の売買の圧力が翌月に戻る"),
    "flow:em3": ("beta_em", "em3", -1, "同上（遅い版）"),
    "flow:inr1": (
        "beta_inr",
        "inr1",
        -1,
        "ルピー安（FPI の流出）と同時の売買の圧力が戻る",
    ),
}


def month_values(daily: pd.Series, ref: pd.Series) -> pd.Series:
    """各月の基準日より前（基準日の前日まで）の最後の値を、月末の日付で返す。

    Args:
        daily (pd.Series): 日付 → 値（NaN 可）。
        ref (pd.Series): 月末 → 基準日（インドの月の最終取引日）。

    Returns:
        pd.Series: 月末 → 値。

    Examples:
        >>> d = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2020-01-29", "2020-01-30", "2020-01-31"]))
        >>> ref = pd.Series(pd.to_datetime(["2020-01-31"]), index=pd.to_datetime(["2020-01-31"]))
        >>> month_values(d, ref).tolist()
        [2.0]
    """
    s = daily.dropna().sort_index()
    cut = pd.DatetimeIndex(ref.to_numpy()) - pd.Timedelta(days=1)
    pos = s.index.searchsorted(cut, side="right") - 1
    vals = np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return pd.Series(vals, index=ref.index)


def reference_days() -> pd.Series:
    """月末 → インドの月の最終取引日（:func:`data.daily` の営業日、最終スコア月まで）。

    Returns:
        pd.Series: 月末 → 日付。
    """
    days = pd.DatetimeIndex(data.daily("close").index)
    s = pd.Series(days, index=days)
    last = s.groupby(days.to_period("M")).max()
    last.index = last.index.to_timestamp(how="end").normalize()
    return last


@lru_cache(maxsize=1)
def factor_changes() -> pd.DataFrame:
    """ファクターの月次の対数変化（月末 × ``em1`` / ``em3`` / ``inr1``）。

    Returns:
        pd.DataFrame: 最終スコア月まで。
    """
    d = pd.read_pickle(MACRO_DAILY)
    d = d.loc[d.index <= config.last_score_month()]
    ref = reference_days()
    em = np.log(month_values(d["m1ef"], ref))
    inr = np.log(month_values(d["usdinr"], ref))
    return pd.DataFrame({"em1": em.diff(), "em3": em.diff(3), "inr1": inr.diff()})


@lru_cache(maxsize=1)
def panels() -> dict[str, pd.DataFrame]:
    """s13 の全シグナルのパネル（スコア月 × 銘柄、値 = 感応度 × ファクターの変化）。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 値。

    Examples:
        >>> p = panels()  # doctest: +SKIP
        >>> p["flow:em1"].first_valid_index()  # doctest: +SKIP
        Timestamp('2014-01-31 00:00:00')
    """
    f = factor_changes()
    out = {}
    for name, (beta, col, _, _) in SIGNALS.items():
        b = data.alpha(f"macro_beta/{beta}")
        out[name] = b.mul(f[col].reindex(b.index), axis=0)
    return out


def specs() -> list[sa.Spec]:
    """s13 のシグナルを :class:`~auto_research_india.common.standalone.Spec` の一覧で返す。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順。

    Examples:
        >>> [s.name for s in specs()]  # doctest: +SKIP
        ['flow:em1', 'flow:em3', 'flow:inr1']
    """
    p = panels()
    return [
        sa.Spec(name, FAMILY, p[name], sign=sign, kind="rank", hypothesis=hyp)
        for name, (_, _, sign, hyp) in SIGNALS.items()
    ]
