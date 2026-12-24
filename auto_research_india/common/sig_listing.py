"""s11: 上場のライフサイクル（SEBI のロックイン・IPO）のシグナル（第 3 ラウンド）。

計画（[PLAN_round3.md](../PLAN_round3.md) の s11）の 5 本を作る。上場日は日次の終値（:func:`data.daily` の
``close``、封印つき）の最初の日とする。データは 2003-01 から始まるので、:data:`CENSOR_BEFORE` より前に最初の値が
ある銘柄は上場日が分からない（「古い」とみなす）。会社分割で新しく上場した会社も新規上場に含まれる。

SEBI（ICDR）のロックイン（期間は上場日から）:

| 対象 | 2021-08 より前の上場 | 2021-08 以降の上場 |
| --- | --- | --- |
| アンカー投資家 | 30 日 | 30 日（2022-04 以降の割当は半分が 90 日） |
| 上場前の株主・プロモーターの超過分 | 12 か月 | 6 か月 |
| プロモーターの最低持分（20%） | 36 か月 | 18 か月 |

| シグナル | 種類 | 向き | 定義 |
| --- | --- | --- | --- |
| ``ipo:young12`` | flag | −1 | 上場から 12 か月以内 |
| ``ipo:young36`` | flag | −1 | 上場から 36 か月以内 |
| ``ipo:age`` | rank | +1 | log（上場からの月数）。上場日の分からない銘柄はデータの最初の月からの月数（下限） |
| ``ipo:anchor`` | flag | −1 | 翌月に、上場後 30 日目（2022-04 以降の上場は 90 日目も）が来る |
| ``ipo:lockin`` | flag | −1 | 翌月に、上場前の株主・プロモーターのロックインの解除日が来る |

Examples:
    >>> from auto_research_india.common import sig_listing as sl
    >>> p = sl.panels()  # doctest: +SKIP
    >>> p["ipo:young12"].loc["2018-06-30"].sum()  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import data

from . import standalone as sa

FAMILY: str = "listing"
#: これより前に最初の終値がある銘柄は上場日が分からない（データの始まりの 2003-01 から 1 四半期の余裕）
CENSOR_BEFORE: pd.Timestamp = pd.Timestamp("2003-04-01")
#: ロックインの期間が短くなった上場日（SEBI ICDR の改正、2021-08）
NEW_RULE_FROM: pd.Timestamp = pd.Timestamp("2021-08-01")
#: アンカー投資家の半分が 90 日になった上場日（2022-04）
ANCHOR90_FROM: pd.Timestamp = pd.Timestamp("2022-04-01")

#: シグナル名 → (種類, 向き, 仮説)
SIGNALS: dict[str, tuple[str, int, str]] = {
    "ipo:young12": ("flag", -1, "上場直後の熱狂の剥落とロックインの解除"),
    "ipo:young36": ("flag", -1, "IPO の長期の低迷（新規上場の供給・期待の行き過ぎ）"),
    "ipo:age": ("rank", 1, "上場から長いほど良い（上の 2 本の連続版）"),
    "ipo:anchor": ("flag", -1, "アンカー投資家のロックインの解除の売り"),
    "ipo:lockin": ("flag", -1, "上場前の株主・プロモーターのロックインの解除の供給"),
}


@lru_cache(maxsize=1)
def listing_dates() -> pd.Series:
    """銘柄ごとの上場日（日次の終値の最初の日。分からない銘柄は NaT）。

    Returns:
        pd.Series: BID → 上場日。:data:`CENSOR_BEFORE` より前に最初の値がある銘柄は NaT。

    Examples:
        >>> d = listing_dates()  # doctest: +SKIP
        >>> d.notna().sum() > 300  # doctest: +SKIP
        True
    """
    close = data.daily("close")
    first = close.apply(lambda s: s.first_valid_index())
    first = pd.to_datetime(first)
    return first.where(first >= CENSOR_BEFORE)


def age_months(first: pd.Series, months: pd.DatetimeIndex) -> pd.DataFrame:
    """スコア月ごとの上場からの経過月数（月末 − 上場日、30.44 日 = 1 か月）。

    上場日が分からない銘柄は NaN。まだ上場していない月（負）も NaN。

    Args:
        first (pd.Series): BID → 上場日（NaT 可）。
        months (pd.DatetimeIndex): スコア月（月末）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の経過月数（float）。

    Examples:
        >>> f = pd.Series(pd.to_datetime(["2010-01-15", None]), index=["a", "b"])
        >>> a = age_months(f, pd.DatetimeIndex(["2010-12-31"]))
        >>> round(a.loc["2010-12-31", "a"], 1), np.isnan(a.loc["2010-12-31", "b"])
        (11.5, True)
    """
    days = (
        (months.to_numpy()[:, None] - first.to_numpy()[None, :])
        .astype("timedelta64[D]")
        .astype(float)
    )
    out = pd.DataFrame(days / 30.44, index=months, columns=first.index)
    return out.where(out >= 0)


def falls_next_month(dates: pd.Series, months: pd.DatetimeIndex) -> pd.DataFrame:
    """日付が翌月（スコア月の翌日〜翌月の月末）に入るか。

    Args:
        dates (pd.Series): BID → 日付（NaT 可）。
        months (pd.DatetimeIndex): スコア月（月末）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の真偽。

    Examples:
        >>> d = pd.Series(pd.to_datetime(["2010-02-10", "2010-03-01"]), index=["a", "b"])
        >>> falls_next_month(d, pd.DatetimeIndex(["2010-01-31"])).iloc[0].tolist()
        [True, False]
    """
    nxt = months + pd.offsets.MonthEnd(1)
    d = dates.to_numpy()[None, :]
    lo = months.to_numpy()[:, None]
    hi = nxt.to_numpy()[:, None]
    hit = (d > lo) & (d <= hi)
    return pd.DataFrame(hit, index=months, columns=dates.index)


def lockin_dates(first: pd.Series) -> list[pd.Series]:
    """上場前の株主・プロモーターのロックインの解除日（上場日に期間を足したもの）の一覧。

    2021-08 より前の上場は 12 か月・36 か月、以降は 6 か月・18 か月。

    Args:
        first (pd.Series): BID → 上場日（NaT 可）。

    Returns:
        list[pd.Series]: 解除日の系列 2 本（短い方・長い方）。

    Examples:
        >>> f = pd.Series(pd.to_datetime(["2010-01-15", "2021-09-01"]), index=["a", "b"])
        >>> [s.dt.strftime("%Y-%m").tolist() for s in lockin_dates(f)]
        [['2011-01', '2022-03'], ['2013-01', '2023-03']]
    """
    new = first >= NEW_RULE_FROM
    short = first.where(new) + pd.DateOffset(months=6)
    short = short.fillna(first.where(~new) + pd.DateOffset(months=12))
    long = first.where(new) + pd.DateOffset(months=18)
    long = long.fillna(first.where(~new) + pd.DateOffset(months=36))
    return [short, long]


def anchor_dates(first: pd.Series) -> list[pd.Series]:
    """アンカー投資家のロックインの解除日（30 日、2022-04 以降の上場は 90 日も）。

    Args:
        first (pd.Series): BID → 上場日（NaT 可）。

    Returns:
        list[pd.Series]: 解除日の系列 2 本（30 日・90 日。90 日は 2022-04 以降の上場だけ、他は NaT）。

    Examples:
        >>> f = pd.Series(pd.to_datetime(["2010-01-15", "2022-05-02"]), index=["a", "b"])
        >>> d30, d90 = anchor_dates(f)
        >>> d30.dt.strftime("%Y-%m-%d").tolist(), d90.isna().tolist()
        (['2010-02-14', '2022-06-01'], [True, False])
    """
    d30 = first + pd.Timedelta(days=30)
    d90 = (first + pd.Timedelta(days=90)).where(first >= ANCHOR90_FROM)
    return [d30, d90]


@lru_cache(maxsize=1)
def panels() -> dict[str, pd.DataFrame]:
    """s11 の全シグナルのパネル（スコア月 × 全 BID）。

    Returns:
        dict[str, pd.DataFrame]: フラグは真偽、``ipo:age`` は float。

    Examples:
        >>> p = panels()  # doctest: +SKIP
        >>> sorted(p) == sorted(SIGNALS)  # doctest: +SKIP
        True
    """
    months = data.score_months(pd.Timestamp("2003-01-31"))
    first = listing_dates()
    age = age_months(first, months)
    # 上場日の分からない銘柄: データの最初の月からの月数（下限）
    close = data.daily("close")
    start = close.apply(lambda s: s.first_valid_index())
    lower = age_months(pd.to_datetime(start), months)
    age_all = age.fillna(lower)
    out: dict[str, pd.DataFrame] = {
        "ipo:young12": (age <= 12).fillna(False),
        "ipo:young36": (age <= 36).fillna(False),
        "ipo:age": np.log1p(age_all),
    }
    hit = pd.DataFrame(False, index=months, columns=first.index)
    for d in anchor_dates(first):
        hit |= falls_next_month(d, months)
    out["ipo:anchor"] = hit
    hit = pd.DataFrame(False, index=months, columns=first.index)
    for d in lockin_dates(first):
        hit |= falls_next_month(d, months)
    out["ipo:lockin"] = hit
    return out


def specs() -> list[sa.Spec]:
    """s11 のシグナルを :class:`~auto_research_india.common.standalone.Spec` の一覧で返す。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順。

    Examples:
        >>> [s.name for s in specs()]  # doctest: +SKIP
        ['ipo:young12', 'ipo:young36', 'ipo:age', 'ipo:anchor', 'ipo:lockin']
    """
    p = panels()
    return [
        sa.Spec(name, FAMILY, p[name], sign=sign, kind=kind, hypothesis=hyp)
        for name, (kind, sign, hyp) in SIGNALS.items()
    ]
