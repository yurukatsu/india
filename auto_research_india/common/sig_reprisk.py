"""s16: RepRisk の新しい使い方（第 4 ラウンド）。

計画（[PLAN_round4.md](../PLAN_round4.md)）の 9 本と参考 1 本を作る。RRI の水準で「避ける」使い方（``experiments/reprisk``・
第 2 ラウンドの s04）は繰り返さず、RRI を次の役割で使う。

- **A ニュースの目印**: その月に RRI が上がった（新しい事案があった）かで、値動きの原因を分ける（Chan 2003）。
- **B 波及**: 事案を、同じ企業グループの他社・同じ GICS 産業の他社で見る。
- **C 事案の風化**: 大きな事案の後、新しい事案の無いまま RRI が半分以下に下がった。
- **D 規模に比べた注目**: 規模とセクターで期待される RRI に対する残差。

| シグナル | 種類 | 向き | 定義 |
| --- | --- | --- | --- |
| ``rr:news_loser`` | flag | −1 | ニュースあり かつ 負け組 |
| ``rr:quiet_loser`` | flag | +1 | ニュースなし かつ 負け組 |
| ``rr:quiet_winner`` | flag | −1 | ニュースなし かつ 勝ち組 |
| ``rr:rev_quiet`` | rank | +1 | −（月 t のリターン）、ニュースなしの銘柄だけ |
| ``rr:grp_spill`` | flag | −1 | 同じ企業グループの他の発行体にニュースあり、自社はニュースありでない |
| ``rr:ind_spill`` | flag | −1 | 同じ GICS 産業の他社に d1 ≥ 10、自社はニュースありでない |
| ``rr:faded`` | flag | +1 | 過去 24 か月の最大 ≥ 25、RRI ≤ 最大 × 0.5、過去 6 か月に上昇なし |
| ``rr:abn`` | rank | −1 | log(1 + RRI) を log 時価総額とセクターに回帰した残差 |
| ``rr:news_private`` | flag | −1 | ニュースあり かつ PSU でない かつ プロモーター ≥ 50% |
| ``ref:rev1``（参考） | rank | +1 | −（月 t のリターン）、全銘柄 |

時点の扱い:

- RRI はファイル ``t`` をスコア月 ``t`` に使う（月 ``t`` の末の値。第 2 ラウンドの s04 と同じ）。
- d1(t) = RRI(t) − RRI(t − 1)（両方の月に値があるときだけ）。**ニュースあり** = d1 ≥ :data:`NEWS_JUMP`、
  **ニュースなし** = d1 ≤ 0。どちらでもない（0 < d1 < 5 や値の無い）銘柄は、どちらにも入れない。
- 月 ``t`` のリターンは :func:`auto_research.common.data.returns` の行 ``t``（月 ``t`` の末に分かる）。
- プロモーターの持分はラグ済み（:func:`structure.shareholdings`、スコア月 ``t`` にファイル ``t − 1``）。

Examples:
    >>> from auto_research_india.common import sig_reprisk as rr
    >>> p = rr.panels()  # doctest: +SKIP
    >>> sorted(p)[:2]  # doctest: +SKIP
    ['ref:rev1', 'rr:abn']
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import data

from . import standalone as sa
from . import structure

FAMILY: str = "reprisk"
#: 「ニュースあり」の RRI の月次の上昇（開発期間の上昇の中央値）
NEWS_JUMP: float = 5.0
#: 産業への波及に数える大きな事案の上昇
BIG_JUMP: float = 10.0
#: 負け組・勝ち組の境（月 t のリターンの順位）
EXTREME: float = 0.2
#: 事案の風化: 過去の最大の下限・残っている割合の上限・見る月数（最大 / 上昇なし）
FADE_PEAK: float = 25.0
FADE_RATIO: float = 0.5
FADE_PEAK_WINDOW: int = 24
FADE_PEAK_MIN: int = 12
FADE_QUIET_WINDOW: int = 6
#: 残差の回帰に要る銘柄数
MIN_REG: int = 30

#: シグナル名 → (種類, 向き, 仮説)
SIGNALS: dict[str, tuple[str, int, str]] = {
    "rr:news_loser": ("flag", -1, "A: 悪材料（RRI の上昇）のある下落は続く"),
    "rr:quiet_loser": ("flag", 1, "A: 悪材料の無い下落は戻る（個人の行き過ぎ）"),
    "rr:quiet_winner": ("flag", -1, "A: 材料の無い上昇は戻る（個人の熱狂）"),
    "rr:rev_quiet": ("rank", 1, "A: ニュースの無い銘柄だけの 1 か月の逆張り"),
    "rr:grp_spill": (
        "flag",
        -1,
        "B: 同じ企業グループの他社の不祥事が評判として遅れて波及する",
    ),
    "rr:ind_spill": (
        "flag",
        -1,
        "B: 同じ産業の大きな事案が規制・評判として遅れて波及する",
    ),
    "rr:faded": (
        "flag",
        1,
        "C: 事案が風化した後も残る避けられ方（ESG の除外・外国の機関）の戻り",
    ),
    "rr:abn": ("rank", -1, "D: 規模とセクターの割に悪い報道が多い（統治の問題）"),
    "rr:news_private": ("flag", -1, "A・B: 支配株主のいる民間企業の不祥事は続く"),
    "ref:rev1": (
        "rank",
        1,
        "参考（判定に数えない）: 全銘柄の 1 か月の逆張り。A の基準",
    ),
}


# --------------------------------------------------------------------------- 部品（純粋な関数）
def news_flags(
    rri: pd.DataFrame, jump: float = NEWS_JUMP
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """RRI の月次の変化から「ニュースあり」「ニュースなし」と変化を作る。

    Args:
        rri (pd.DataFrame): 連続した月末 × 銘柄の RRI（欠損は NaN）。
        jump (float): 「ニュースあり」とする上昇の下限。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ``(news, quiet, d1)``。``news`` は d1 ≥ ``jump``、
        ``quiet`` は d1 ≤ 0（どちらも bool、d1 の欠損は False）。``d1`` は前月との差（どちらかの欠損は NaN）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> r = pd.DataFrame({"a": [0.0, 10.0, 9.0], "b": [5.0, np.nan, 7.0]}, index=idx)
        >>> n, q, d = news_flags(r)
        >>> n["a"].tolist(), q["a"].tolist(), n["b"].tolist()
        ([False, True, False], [False, False, True], [False, False, False])
    """
    d1 = rri - rri.shift(1)
    return (d1 >= jump).fillna(False) & d1.notna(), (d1 <= 0) & d1.notna(), d1


def extremes(
    ret: pd.DataFrame, members: pd.DataFrame, cut: float = EXTREME
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """月 t のリターンの、その月の構成銘柄の中の下位・上位 ``cut``。

    Args:
        ret (pd.DataFrame): 月末 × 銘柄の月 t のリターン。
        members (pd.DataFrame): 月末 × 銘柄の構成フラグ（``ret`` と同じ形）。
        cut (float): 端の割合。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(loser, winner)``（bool）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> r = pd.DataFrame([[0.01 * i for i in range(10)]], index=idx, columns=list("abcdefghij"))
        >>> lo, hi = extremes(r, r.notna())
        >>> lo.iloc[0].sum(), hi.iloc[0].sum(), bool(lo.iloc[0, 0]), bool(hi.iloc[0, -1])
        (2, 2, True, True)
    """
    pct = ret.where(members.astype(bool)).rank(axis=1, pct=True)
    return pct <= cut, pct > 1.0 - cut


def faded_flag(
    rri: pd.DataFrame,
    d1: pd.DataFrame,
    peak: float = FADE_PEAK,
    ratio: float = FADE_RATIO,
    window: int = FADE_PEAK_WINDOW,
    min_periods: int = FADE_PEAK_MIN,
    quiet: int = FADE_QUIET_WINDOW,
) -> pd.DataFrame:
    """事案の風化のフラグ（過去の大きな事案の後、新しい事案の無いまま RRI が下がった）。

    Args:
        rri (pd.DataFrame): 連続した月末 × 銘柄の RRI。
        d1 (pd.DataFrame): RRI の前月との差（:func:`news_flags`）。
        peak (float): 過去 ``window`` か月（t を含む）の最大の下限。
        ratio (float): RRI(t) ≤ 最大 × ``ratio``。
        window (int): 最大を取る月数。
        min_periods (int): 最大に要る値のある月数。
        quiet (int): t を含む過去 ``quiet`` か月に d1 > 0 が無いこと（値のある月が ``quiet`` 未満なら False）。

    Returns:
        pd.DataFrame: bool。

    Examples:
        >>> idx = pd.date_range("2019-01-31", periods=14, freq="M")
        >>> r = pd.DataFrame({"a": [30.0] + [28.0 - 2 * i for i in range(13)]}, index=idx)
        >>> _, _, d = news_flags(r)
        >>> f = faded_flag(r, d, window=14, min_periods=12, quiet=6)
        >>> f["a"].tolist()[-3:]  # 30 の後に 6 か月下がり続け、最後は 4 ≤ 15
        [True, True, True]
    """
    mx = rri.rolling(window, min_periods=min_periods).max()
    up = (d1 > 0).astype(float).where(d1.notna())
    n_up = up.rolling(quiet, min_periods=quiet).sum()
    out = (mx >= peak) & (rri <= mx * ratio) & (n_up == 0)
    return out.fillna(False).astype(bool)


def size_residual(
    rri: pd.DataFrame, cap: pd.DataFrame, sector: pd.DataFrame, min_n: int = MIN_REG
) -> pd.DataFrame:
    """各月の横断面で log(1 + RRI) を log 時価総額とセクターのダミーに回帰した残差。

    Args:
        rri (pd.DataFrame): 月末 × 銘柄の RRI（構成外は NaN にしておく）。
        cap (pd.DataFrame): 同じ形の時価総額。
        sector (pd.DataFrame): 同じ形のセクターコード。
        min_n (int): 回帰に要る銘柄数（足りない月は全て NaN）。

    Returns:
        pd.DataFrame: 残差（使えない銘柄は NaN）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> rng = np.random.default_rng(0)
        >>> cols = [f"s{i}" for i in range(40)]
        >>> cap = pd.DataFrame([np.exp(rng.normal(size=40))], index=idx, columns=cols)
        >>> rri = pd.DataFrame([np.expm1(2 * np.log(cap.iloc[0].to_numpy()) + 10)], index=idx, columns=cols)
        >>> sec = pd.DataFrame([[10.0] * 20 + [20.0] * 20], index=idx, columns=cols)
        >>> float(size_residual(rri, cap, sec).abs().max(axis=1).iloc[0]) < 1e-8  # 規模で完全に説明できる
        True
    """
    out = pd.DataFrame(np.nan, index=rri.index, columns=rri.columns)
    for t in rri.index:
        y = np.log1p(rri.loc[t].clip(lower=0))
        c = cap.loc[t]
        s = sector.loc[t]
        ok = y.notna() & (c > 0) & s.notna()
        if ok.sum() < min_n:
            continue
        X = pd.get_dummies(s[ok].astype(int), prefix="s", dtype=float)
        X["lcap"] = np.log(c[ok])
        beta, *_ = np.linalg.lstsq(X.to_numpy(), y[ok].to_numpy(), rcond=None)
        out.loc[t, ok[ok].index] = y[ok].to_numpy() - X.to_numpy() @ beta
    return out


# --------------------------------------------------------------------------- パネル
def _monthly(x: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """連続した月末に並べ直す（欠けた月は NaN の行）。"""
    full = pd.date_range(min(x.index.min(), months.min()), months.max(), freq="M")
    return x.reindex(full)


@lru_cache(maxsize=1)
def raw() -> dict[str, pd.DataFrame]:
    """部品のパネル（スコア月 × 銘柄、構成銘柄に絞ったもの）。

    Returns:
        dict[str, pd.DataFrame]: ``rri``・``d1``・``news``・``quiet``・``ret``・``loser``・``winner``・``members``。

    Examples:
        >>> r = raw()  # doctest: +SKIP
        >>> r["news"].loc["2009":"2021"].sum(axis=1).mean()  # doctest: +SKIP
    """
    mem, _ = sa._base()
    months = mem.index
    rri_all = data.alpha("reprisk/repr_current_rri").astype(float)
    rri_all = _monthly(rri_all, months)
    news, quiet, d1 = news_flags(rri_all)
    ret = data.returns("rtn").reindex(index=months, columns=mem.columns)
    out = {
        "rri": rri_all.reindex(index=months, columns=mem.columns).where(mem),
        "d1": d1.reindex(index=months, columns=mem.columns).where(mem),
        "news": news.reindex(index=months, columns=mem.columns)
        .fillna(False)
        .astype(bool)
        & mem,
        "quiet": quiet.reindex(index=months, columns=mem.columns)
        .fillna(False)
        .astype(bool)
        & mem,
        "ret": ret.where(mem),
        "members": mem,
    }
    out["loser"], out["winner"] = extremes(out["ret"], mem)
    out["faded"] = (
        faded_flag(rri_all, d1)
        .reindex(index=months, columns=mem.columns)
        .fillna(False)
        .astype(bool)
        & mem
    )
    return out


def _group_spill(news: pd.DataFrame, rri: pd.DataFrame) -> pd.DataFrame:
    """同じ企業グループの他の発行体にニュースがあったか（PSU を 1 つのグループにはしない）。"""
    from .sig_groups import assign_groups, peer_mean, qualify, universe_names

    named = qualify(assign_groups(universe_names()))
    x = news.astype(float).where(rri.notna())
    peer = peer_mean(named, x)
    return (peer.reindex_like(news) > 0).fillna(False)


def _industry_spill(d1: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """同じ GICS 産業（6 桁）の、RRI のある他社に d1 ≥ :data:`BIG_JUMP` がいたか。"""
    from .sig_calendar import gics_peer_mean

    big = (d1 >= BIG_JUMP).astype(float).where(d1.notna())
    peer = gics_peer_mean(big, members)
    return (peer > 0).fillna(False)


@lru_cache(maxsize=1)
def panels() -> dict[str, pd.DataFrame]:
    """s16 の全シグナルのパネル（スコア月 × 銘柄）。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 値（flag は bool、rank は float）。

    Examples:
        >>> p = panels()  # doctest: +SKIP
        >>> sorted(p) == sorted(SIGNALS)  # doctest: +SKIP
        True
    """
    r = raw()
    mem = r["members"]
    news, quiet, ret = r["news"], r["quiet"], r["ret"]
    not_news = ~news & mem
    psu = structure.ownership_signals()["own:psu"].reindex_like(mem)
    prom = structure.shareholdings()["promoter_pct"].reindex_like(mem)
    cap = data.monthly("cap").reindex_like(mem).where(mem)
    sec = data.monthly("sector").reindex_like(mem).where(mem)
    out: dict[str, pd.DataFrame] = {
        "rr:news_loser": news & r["loser"],
        "rr:quiet_loser": quiet & r["loser"],
        "rr:quiet_winner": quiet & r["winner"],
        "rr:rev_quiet": (-ret).where(quiet),
        "rr:grp_spill": _group_spill(news, r["rri"])
        .reindex_like(mem)
        .fillna(False)
        .astype(bool)
        & not_news,
        "rr:ind_spill": _industry_spill(r["d1"], mem)
        .reindex_like(mem)
        .fillna(False)
        .astype(bool)
        & not_news,
        "rr:faded": r["faded"],
        "rr:abn": size_residual(r["rri"], cap, sec),
        "rr:news_private": news & (psu == 0) & (prom >= 50),
        "ref:rev1": -ret,
    }
    return out


def specs() -> list[sa.Spec]:
    """s16 のシグナルを :class:`~auto_research_india.common.standalone.Spec` の一覧で返す。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順（最後が参考の ``ref:rev1``）。

    Examples:
        >>> [s.name for s in specs()][:2]  # doctest: +SKIP
        ['rr:news_loser', 'rr:quiet_loser']
    """
    p = panels()
    return [
        sa.Spec(name, FAMILY, p[name], sign=sign, kind=kind, hypothesis=hyp)
        for name, (kind, sign, hyp) in SIGNALS.items()
    ]


def loser_contrast() -> pd.DataFrame:
    """A の対比: ニュースなしの負け組と、ニュースありの負け組の翌月の等ウェイト（月次、小数）。

    翌月のリターンの欠損は 0 とみなす（:func:`standalone.rank_frame` と同じ）。ニュースありの負け組が
    いない月は ``news`` と ``diff`` が NaN。

    Returns:
        pd.DataFrame: スコア月 × 列 ``quiet``・``news``・``diff``（quiet − news）・``n_quiet``・``n_news``・``ew``。

    Examples:
        >>> c = loser_contrast()  # doctest: +SKIP
        >>> c["diff"].loc["2009":"2021"].mean() * 1200  # doctest: +SKIP
    """
    r = raw()
    mem, nxt = sa._base()
    r0 = nxt.fillna(0.0)
    q = r["quiet"] & r["loser"]
    n = r["news"] & r["loser"]
    nq, nn = q.sum(axis=1), n.sum(axis=1)
    out = pd.DataFrame(
        {
            "quiet": r0.where(q).sum(axis=1) / nq.where(nq > 0),
            "news": r0.where(n).sum(axis=1) / nn.where(nn > 0),
            "n_quiet": nq,
            "n_news": nn,
            "ew": r0.where(mem).sum(axis=1)
            / mem.sum(axis=1).where(mem.sum(axis=1) > 0),
        }
    )
    out["diff"] = out["quiet"] - out["news"]
    return out


def rri_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """E の分け方: （遅い側 = RRI = 0, 速い側 = RRI > 0）。RRI の無い銘柄はどちらにも入れない。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコア月 × 銘柄の bool。

    Examples:
        >>> slow, fast = rri_split()  # doctest: +SKIP
        >>> bool((slow & fast).any().any())  # doctest: +SKIP
        False
    """
    r = raw()
    rri, mem = r["rri"], r["members"]
    return (rri == 0) & mem, (rri > 0) & mem
