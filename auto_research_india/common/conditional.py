"""s14: 構造が効く場所（ファンダメンタルズの効き方を、構造で分けた部分集合の間で比べる。第 3 ラウンド）。

計画（[PLAN_round3.md](../PLAN_round3.md) の s14）。ファンダメンタルズのシグナル（``composite/sleeve_a`` 予想改訂、
``composite/sleeve_d`` 財務規律）を、スコア月 ``t`` に構造で分けた部分集合の中で順位付けし、
**部分集合の中の上位 20% の等ウェイト − 部分集合の等ウェイト**（翌月、%/年）を比べる。

| 分け方 | 「遅い」側 | 「速い」側 |
| --- | --- | --- |
| ``psu`` | PSU（政府 ≥ 50%） | それ以外 |
| ``promoter`` | プロモーター ≥ 50% | < 50% |
| ``size`` | 規模の下位 1/3 | 上位 2/3 |
| ``group`` | 企業グループの所属 | 所属なし |
| ``multiseg`` | 主力（hierarchy の L4 の最大ノード）の売上比 < 70% | ≥ 70% |
| ``retail`` | 過去 12 か月に値幅制限の上限か下限に張り付いた | 張り付いていない |

分け方の値が欠けている銘柄（保有者構成・事業構成の無い月など）はどちらにも入れない。部分集合のうちシグナルの
ある銘柄が :data:`MIN_SUBSET` 未満の月は、その側を欠損にする。

Examples:
    >>> from auto_research_india.common import conditional as cd
    >>> s = cd.within_spread(score, subset)  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from auto_research.common import data

from . import standalone as sa
from . import structure

#: 部分集合に要る、シグナルのある銘柄の数
MIN_SUBSET: int = 30
#: 「多角化」の境（主力の売上比）
CORE_SHARE_CUT: float = 0.7
#: ファンダメンタルズのシグナル
FUNDAMENTALS: dict[str, str] = {
    "rev": "composite/sleeve_a",
    "disc": "composite/sleeve_d",
}


def within_spread(
    score: pd.DataFrame, subset: pd.DataFrame, min_n: int = MIN_SUBSET
) -> pd.Series:
    """部分集合の中の上位 20% の等ウェイト − 部分集合の等ウェイト（翌月リターン、月次）。

    等ウェイトは、部分集合のうちシグナルのある構成銘柄で取る（翌月のリターンの欠損は 0 とみなす。
    :func:`standalone.rank_frame` と同じ）。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄（高いほど良い）。
        subset (pd.DataFrame): スコア月 × 銘柄の真偽（部分集合）。
        min_n (int): 部分集合のうちシグナルのある銘柄の最低数。

    Returns:
        pd.Series: スコア月 → 差（月次、小数）。足りない月は NaN。

    Examples:
        >>> s = within_spread(score, subset)  # doctest: +SKIP
        >>> s.loc["2009":"2021"].mean() * 1200  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    sub = subset.reindex_like(mem).fillna(False).astype(bool) & mem
    s = score.reindex_like(mem).where(sub)
    n = s.notna().sum(axis=1)
    pct = s.rank(axis=1, pct=True)
    top = pct > 1.0 - sa.TOP_SHARE
    r0 = nxt.fillna(0.0)
    valid = s.notna()
    ew = r0.where(valid).sum(axis=1) / n.where(n > 0)
    q5 = r0.where(top).sum(axis=1) / top.sum(axis=1).where(top.sum(axis=1) > 0)
    out = q5 - ew
    return out.where(n >= min_n)


@lru_cache(maxsize=1)
def splits() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """分け方ごとの（遅い側, 速い側）の真偽パネル（スコア月 × 銘柄）。

    Returns:
        dict[str, tuple[pd.DataFrame, pd.DataFrame]]: 分け方 → (遅い側, 速い側)。

    Examples:
        >>> sp = splits()  # doctest: +SKIP
        >>> list(sp)  # doctest: +SKIP
        ['psu', 'promoter', 'size', 'group', 'multiseg', 'retail']
    """
    from .sig_groups import group_signals
    from .sig_retail import load_source

    mem = data.members()
    own = structure.ownership_signals()
    sh = structure.shareholdings()
    out: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    psu = own["own:psu"]
    out["psu"] = (psu == 1, psu == 0)
    prom = sh["promoter_pct"]
    out["promoter"] = (prom >= 50, prom < 50)
    size = sa.size_groups()
    out["size"] = (size == 1, size >= 2)
    grp = group_signals()["grp:member"].reindex_like(mem)
    grp_valid = grp.notna() & mem
    out["group"] = (
        grp.fillna(False).astype(bool) & grp_valid,
        ~grp.fillna(False).astype(bool) & grp_valid,
    )
    comp = structure.composition()
    core = comp.groupby(["month", "bid"])["w"].max().unstack("bid")
    core = core.reindex(index=mem.index, columns=mem.columns)
    out["multiseg"] = (core < CORE_SHARE_CUT, core >= CORE_SHARE_CUT)
    uc = load_source("pf:uc_12m").reindex_like(mem)
    lc = load_source("pf:lc_12m").reindex_like(mem)
    hit_valid = uc.notna() & lc.notna()
    hit = (uc > 0) | (lc > 0)
    out["retail"] = (hit & hit_valid, ~hit & hit_valid)
    return {
        k: (
            a.reindex_like(mem).fillna(False).astype(bool) & mem,
            b.reindex_like(mem).fillna(False).astype(bool) & mem,
        )
        for k, (a, b) in out.items()
    }


def fundamental(name: str) -> pd.DataFrame:
    """ファンダメンタルズのシグナル（構成銘柄に絞ったもの）。

    Args:
        name (str): :data:`FUNDAMENTALS` のキー。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。
    """
    return data.mask_universe(data.alpha(FUNDAMENTALS[name]))
