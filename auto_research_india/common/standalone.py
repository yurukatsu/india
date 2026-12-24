"""構造のシグナルの「単独の強さ」を、ロングオンリーの指標で測る部品（第 2 ラウンド）。

第 1 ラウンド（i001〜i006）は t014 への上乗せで判断した。第 2 ラウンドは「インド市場の構造の歪み」の軸
そのものの強さを見る。各シグナルを、**それだけで組んだロングオンリーのポートフォリオ**として評価する。
t014 や既存のスリーブとの関係は参考の列（``alpha_ref``・``corr_*``）として併記する。

日付の規約は auto_research と同じ: スコア月 ``t`` のスコアで組み、月 ``t+1`` のリターンを得る。指標は
開発期間（スコア月 2009-01〜2021-12）のうち、シグナルが有効な月（有効な銘柄が :data:`MIN_VALID` 以上）
だけで計算する。封印解除時は封印期間（2022-01〜2026-06）の ``h_*`` も計算する。

指標（%/年。t は Newey–West、ラグ 6）:

| 列 | 中身 |
| --- | --- |
| ``q5_ew`` | 上位 20%（Q5）の等ウェイト − ユニバース等ウェイト（税・コスト控除前）。ロングオンリーで取れる選択力 |
| ``q5_ew_sec`` / ``q5_ew_size`` | GICS セクター内・規模の三分位内で上位 20% を選んだ版（業種・規模の賭けでないか） |
| ``q5_ew_2009_13`` ほか・``wins`` | サブ期間ごとの ``q5_ew`` と、正のサブ期間の数（24 か月以上あるサブ期間だけ数える） |
| ``q1_ew``・``ls``・``ic1``・``mono`` | 参考: 下位 20% − EW、Q5 − Q1、翌月リターンとの順位 IC、5 分位の単調性 |
| ``lo_*`` | Q5 等ウェイトを毎月組み直すポートフォリオの税後評価（現行税率、FIFO、コスト 買 15bp / 売 25bp）。``lo_at_excess`` は BM 超過、``lo_vs_ew`` はユニバース等ウェイト（同じ税後評価）との月次の差 |
| ``hy_*`` | 同じく、上位 20% で買い上位 40% から落ちたら売る版（回転を抑えた実装の目安） |
| ``lo_vs_ew_rs`` / ``hy_vs_ew_rs`` | 参考: 税の台帳を 2009-01 の前に切り捨てた評価（auto_research の第 4 ラウンドの主指標）での、ユニバース等ウェイトとの差。判定には使わない |
| ``alpha_ref`` | ``q5_ew`` の月次系列を、既存の軸（``comp_ew`` の sleeve_a 予想改訂・sleeve_b モメンタム + CGO・sleeve_d 財務規律）と規模の Q5 − EW で回帰した切片（既存の軸そのものを評価するときは、自分自身で回帰することになるので NaN） |
| ``corr_a`` / ``corr_b`` / ``corr_d`` / ``corr_size`` | それらとの横断面の順位相関の平均（フラグは、フラグ銘柄の平均パーセンタイル − 全体の平均） |

フラグ（真偽のシグナル）は、向き ``sign`` が +1 なら「フラグの立った銘柄を持つ」、−1 なら「フラグの立った
銘柄を避ける」と読む。``q5_ew`` に当たる列は、フラグの立った銘柄の等ウェイト − ユニバース等ウェイトに
``sign`` を掛けたもの。ロングオンリーの評価は、+1 ならフラグ銘柄の等ウェイト（平均 30 銘柄以上のときだけ）、
−1 ならフラグ銘柄を除いたユニバース等ウェイト。

採用の判断（第 2 ラウンドの事前の基準、:func:`judge`）:

- ``pass``: (1) ``q5_ew`` の t ≥ 2.0、(2) 税後でユニバース等ウェイトを上回る（``lo_vs_ew`` > 0。ロングオンリーで
  組めないフラグは問わない）、(3) 判定できるサブ期間の 2 つ以上で正、(4) セクター内・規模内の版がどちらも正。
- ``strong``: ``pass`` に加えて、``q5_ew`` の t ≥ 3.0（多重検定に強い水準）かつ ``alpha_ref`` の t ≥ 2.0
  （既存の軸と規模で説明できない）。

Examples:
    >>> from auto_research_india.common import standalone as sa
    >>> spec = sa.Spec("own:govt", "ownership", data.alpha("shareholdings/govt_pct"), sign=-1)  # doctest: +SKIP
    >>> row = sa.evaluate_signal(spec)  # doctest: +SKIP
    >>> row.metrics["dev_q5_ew"], row.metrics["verdict"]  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research.common import evaluate as ev_mod
from auto_research.common.portfolio import (
    BuildState,
    cs_pct,
    run_builder,
    select_hysteresis,
)

from .record import CACHE_DIR

#: :func:`ols_alpha` で「y が x の線形結合」とみなす、残差の分散と y の分散の比の上限
DEGENERATE_RESID: float = 1e-10
#: Q5 の割合（上位 20%）
TOP_SHARE: float = 0.2
#: 分位の数
N_Q: int = 5
#: 分位を作るのに要る、その月の有効な銘柄数（未満の月はシグナルなし = 指標から除き、ロングオンリーでは等ウェイト）
MIN_VALID: int = 60
#: サブ期間を判定に数えるのに要る有効な月数
MIN_SUB_MONTHS: int = 24
#: 判定に要る開発期間の有効な月数
MIN_ACTIVE_MONTHS: int = 36
#: ロングオンリーで「フラグ銘柄を持つ」を評価するのに要る平均銘柄数
MIN_FLAG_HOLD: int = 30
#: ヒステリシス版の売りの閾値（パーセンタイル。上位 40% から落ちたら売る）
HY_EXIT: float = 0.6
#: 既存の軸（参考の回帰と相関に使う）
REF_AXES: dict[str, str] = {
    "a": "composite/sleeve_a",
    "b": "composite/sleeve_b",
    "d": "composite/sleeve_d",
}


@dataclass
class Spec:
    """評価する 1 本のシグナル。

    Attributes:
        name (str): シグナル名（``family:name`` の形を推奨）。
        family (str): 系統（``ownership``・``events`` など）。
        panel (pd.DataFrame): スコア月 × 銘柄の値（``kind="rank"``）または真偽（``kind="flag"``）。
            スコア月 ``t`` までの情報だけで作ること。
        sign (int): 事前の仮説の向き（+1 = 高いほど / フラグ銘柄ほど良い、−1 = 悪い）。
        kind (str): ``"rank"``（連続値）または ``"flag"``（真偽）。
        hypothesis (str): 仮説（インドの市場構造との関係）の 1 行説明。
        lo (bool): ロングオンリーの税後評価をするか（False なら税控除前の指標だけ。速い）。
        min_active (int): 判定に要る開発期間の有効な月数（季節性のシグナルは小さくする）。
        min_sub (int): サブ期間を判定に数えるのに要る有効な月数（同上）。
    """

    name: str
    family: str
    panel: pd.DataFrame
    sign: int = 1
    kind: str = "rank"
    hypothesis: str = ""
    lo: bool = True
    min_active: int = MIN_ACTIVE_MONTHS
    min_sub: int = MIN_SUB_MONTHS


@dataclass
class Result:
    """:func:`evaluate_signal` の結果。

    Attributes:
        name (str): シグナル名。
        metrics (dict[str, object]): 指標（``dev_*`` / ``h_*``）と判定（``verdict``・``reasons``）。
        monthly (pd.DataFrame): スコア月 × 系列（``q5_ew``・``q5_ew_sec``・``q5_ew_size``・``ls``・
            ``lo_at_excess``・``lo_vs_ew`` など。組み合わせの分析に使う）。
    """

    name: str
    metrics: dict[str, object]
    monthly: pd.DataFrame = field(default_factory=pd.DataFrame)


# --------------------------------------------------------------------------- 共通の下ごしらえ
@lru_cache(maxsize=1)
def _base() -> tuple[pd.DataFrame, pd.DataFrame]:
    """スコア月 × 銘柄の構成フラグと、翌月のリターンを返す。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(members, nxt)``。``nxt`` の行 ``t`` は月 ``t+1`` のリターン
        （欠損のまま。グループの平均では 0 とみなす = :func:`alphaeval.quantile.portfolio_returns` と同じ）。
    """
    months = data.score_months()
    mem = data.members().reindex(index=months).fillna(False).astype(bool)
    rtn = data.returns("rtn")
    nxt = rtn.reindex(index=months + pd.offsets.MonthEnd(1), columns=mem.columns)
    nxt.index = months
    return mem, nxt


@lru_cache(maxsize=1)
def sector_groups() -> pd.DataFrame:
    """GICS セクター（2 桁）をスコア月 × 銘柄で返す（構成銘柄のみ）。

    Returns:
        pd.DataFrame: セクターコード（float、構成外は NaN）。
    """
    mem, _ = _base()
    sec = data.monthly("sector").reindex(index=mem.index, columns=mem.columns)
    return sec.where(mem)


@lru_cache(maxsize=1)
def size_groups() -> pd.DataFrame:
    """各月のユニバース内の時価総額の三分位（1 = 小、3 = 大）を返す。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の三分位番号（float、構成外は NaN）。
    """
    mem, _ = _base()
    cap = data.monthly("cap").reindex(index=mem.index, columns=mem.columns).where(mem)
    pct = _pct(np.log(cap.where(cap > 0)))
    return np.floor(pct * 3).clip(upper=2) + 1


def _pct(x: pd.DataFrame) -> pd.DataFrame:
    """各月の中央順位パーセンタイル ``(rank − 0.5) / N``（欠損は NaN）。

    Args:
        x (pd.DataFrame): 月 × 銘柄の値。

    Returns:
        pd.DataFrame: 0〜1 のパーセンタイル。

    Examples:
        >>> _pct(pd.DataFrame([[3.0, 1.0, np.nan, 2.0]])).iloc[0].tolist()
        [0.8333333333333334, 0.16666666666666666, nan, 0.5]
    """
    r = x.rank(axis=1, method="average")
    n = x.notna().sum(axis=1)
    return r.sub(0.5).div(n.replace(0, np.nan), axis=0)


def _pct_within(x: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """各月・各グループの中での中央順位パーセンタイル。

    Args:
        x (pd.DataFrame): 月 × 銘柄の値。
        groups (pd.DataFrame): 同じ形のグループ番号（欠損の銘柄は NaN を返す）。

    Returns:
        pd.DataFrame: 0〜1 のパーセンタイル。

    Examples:
        >>> x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])
        >>> g = pd.DataFrame([[1, 1, 2, 2]])
        >>> _pct_within(x, g).iloc[0].tolist()
        [0.25, 0.75, 0.25, 0.75]
    """
    st = x.stack()
    g = groups.reindex_like(x).stack().reindex(st.index)
    df = pd.DataFrame({"v": st, "g": g}).dropna()
    if df.empty:
        return x * np.nan
    keys = [df.index.get_level_values(0), df["g"]]
    rank = df.groupby(keys)["v"].rank(method="average")
    n = df.groupby(keys)["v"].transform("count")
    pct = ((rank - 0.5) / n).unstack()
    return pct.reindex(index=x.index, columns=x.columns)


def _group_mean(r0: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """各行で ``mask`` が真の要素の平均（真が無い行は NaN）。

    Args:
        r0 (np.ndarray): 月 × 銘柄の値（欠損は 0 にしておく）。
        mask (np.ndarray): 同じ形の真偽。

    Returns:
        np.ndarray: 行ごとの平均。

    Examples:
        >>> _group_mean(np.array([[1.0, 3.0], [2.0, 4.0]]), np.array([[True, True], [False, False]])).tolist()
        [2.0, nan]
    """
    cnt = mask.sum(axis=1)
    s = np.where(mask, r0, 0.0).sum(axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def _demeaned(groups: pd.DataFrame) -> np.ndarray:
    """翌月のリターンから、同じグループ（セクター・規模の三分位）の等ウェイト平均を引いたもの。

    Args:
        groups (pd.DataFrame): スコア月 × 銘柄のグループ番号（構成銘柄のみ）。

    Returns:
        np.ndarray: 月 × 銘柄の超過リターン（欠損のリターンは 0 とみなした後で引く。グループが無い銘柄は NaN）。
    """
    mem, nxt = _base()
    r0 = np.nan_to_num(nxt.to_numpy(dtype=float))
    g = groups.reindex_like(mem).to_numpy(dtype=float)
    out = np.full_like(r0, np.nan)
    for v in np.unique(g[np.isfinite(g)]):
        m = g == v
        avg = _group_mean(r0, m)
        out = np.where(m, r0 - avg[:, None], out)
    return out


@lru_cache(maxsize=2)
def _demeaned_cached(kind: str) -> np.ndarray:
    """:func:`_demeaned` のキャッシュ。

    Args:
        kind (str): ``"sec"``（GICS セクター）または ``"size"``（規模の三分位）。

    Returns:
        np.ndarray: :func:`_demeaned` の結果（そのグループ分けでの、グループ内の平均を引いたリターン）。

    Examples:
        >>> r = _demeaned_cached("sec")  # doctest: +SKIP
    """
    return _demeaned(sector_groups() if kind == "sec" else size_groups())


def _signed_panel(spec: Spec) -> pd.DataFrame:
    """向きをそろえ、構成銘柄に絞ったパネル（rank は値 × sign、flag は真偽のまま）。

    Args:
        spec (Spec): シグナル。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。
    """
    mem, _ = _base()
    p = spec.panel.copy()
    p.index = data.to_month_end(p.index)
    p = p.reindex(index=mem.index, columns=mem.columns)
    if spec.kind == "flag":
        return p.fillna(False).astype(bool) & mem
    return (p.astype(float) * spec.sign).where(mem)


# --------------------------------------------------------------------------- 税控除前の分位・フラグの系列
def rank_frame(score: pd.DataFrame, min_valid: int = MIN_VALID) -> pd.DataFrame:
    """連続値のシグナルの月次系列（税・コスト控除前）を返す。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄（向きをそろえ、構成銘柄に絞ったもの。高いほど良い）。
        min_valid (int): 有効な銘柄がこれ未満の月はシグナルなし（全列 NaN）。

    Returns:
        pd.DataFrame: スコア月 × 列（``q1``〜``q5``・``ew``・``q5_ew``・``q1_ew``・``ls``・``q5_ew_sec``・
        ``q5_ew_size``・``ic``・``n_valid``・``n_q5``）。同順位が多いシグナル（大半が 0 など）は Q5 が空になり
        うる（``n_q5`` で確かめる。その場合はフラグにする）。

    Examples:
        >>> f = rank_frame(data.mask_universe(data.alpha("composite/sleeve_b")))  # doctest: +SKIP
        >>> f["q5_ew"].loc["2009":"2021"].mean() * 1200  # doctest: +SKIP
    """
    mem, nxt = _base()
    s = score.reindex_like(mem).where(mem)
    n_valid = s.notna().sum(axis=1)
    active = (n_valid >= min_valid).to_numpy()
    r = nxt.to_numpy(dtype=float)
    r0 = np.nan_to_num(r)
    q = np.floor(_pct(s).to_numpy() * N_Q).clip(max=N_Q - 1) + 1
    out: dict[str, np.ndarray] = {}
    for k in range(1, N_Q + 1):
        out[f"q{k}"] = _group_mean(r0, q == k)
    out["ew"] = _group_mean(r0, mem.to_numpy())
    out["q5_ew"] = out[f"q{N_Q}"] - out["ew"]
    out["q1_ew"] = out["q1"] - out["ew"]
    out["ls"] = out[f"q{N_Q}"] - out["q1"]
    top = 1.0 - TOP_SHARE
    for kind, groups in (("sec", sector_groups()), ("size", size_groups())):
        pw = _pct_within(s, groups).to_numpy()
        out[f"q5_ew_{kind}"] = _group_mean(_nz(_demeaned_cached(kind)), pw >= top)
    # 順位 IC（リターンの欠損は除く）
    ok = s.notna() & nxt.notna()
    ic = (
        s.where(ok)
        .rank(axis=1)
        .corrwith(nxt.where(ok).rank(axis=1), axis=1)
        .to_numpy(dtype=float)
    )
    out["ic"] = ic
    out["n_valid"] = n_valid.to_numpy(dtype=float)
    out["n_q5"] = (q == N_Q).sum(axis=1).astype(float)
    df = pd.DataFrame(out, index=mem.index)
    keep = ["n_valid", "n_q5"]
    df.loc[~active, [c for c in df.columns if c not in keep]] = np.nan
    return df


def _nz(x: np.ndarray) -> np.ndarray:
    """NaN を 0 にする（グループの無い銘柄はマスクの側で落ちる前提の補助）。

    Args:
        x (np.ndarray): 配列。

    Returns:
        np.ndarray: NaN を 0 にした配列。

    Examples:
        >>> _nz(np.array([1.0, np.nan])).tolist()
        [1.0, 0.0]
    """
    return np.nan_to_num(x)


def flag_frame(flag: pd.DataFrame, sign: int) -> pd.DataFrame:
    """真偽のシグナルの月次系列（税・コスト控除前）を返す。

    ``q5_ew`` に当たる列は ``sign ×``（フラグ銘柄の等ウェイト − ユニバース等ウェイト）。セクター・規模の版は、
    各銘柄のリターンから同じセクター・規模の三分位の等ウェイトを引いてからフラグ銘柄で平均したもの × ``sign``。

    Args:
        flag (pd.DataFrame): スコア月 × 銘柄の真偽（構成銘柄に絞ったもの）。
        sign (int): +1（持つ）/ −1（避ける）。

    Returns:
        pd.DataFrame: スコア月 × 列（``flagged``・``rest``・``ew``・``q5_ew``・``q5_ew_sec``・``q5_ew_size``・
        ``ls``（= sign × (flagged − rest)）・``n_flag``）。フラグ銘柄が 1 つも無い月は NaN。

    Examples:
        >>> f = flag_frame(psu_flag, sign=-1)  # doctest: +SKIP
    """
    mem, nxt = _base()
    f = flag.reindex_like(mem).fillna(False).astype(bool).to_numpy() & mem.to_numpy()
    r0 = np.nan_to_num(nxt.to_numpy(dtype=float))
    m = mem.to_numpy()
    n_flag = f.sum(axis=1).astype(float)
    flagged = _group_mean(r0, f)
    rest = _group_mean(r0, m & ~f)
    ew = _group_mean(r0, m)
    out = {
        "flagged": flagged,
        "rest": rest,
        "ew": ew,
        "q5_ew": sign * (flagged - ew),
        "ls": sign * (flagged - rest),
        "q5_ew_sec": sign * _group_mean(_nz(_demeaned_cached("sec")), f),
        "q5_ew_size": sign * _group_mean(_nz(_demeaned_cached("size")), f),
        "n_flag": n_flag,
    }
    df = pd.DataFrame(out, index=mem.index)
    df.loc[n_flag == 0, [c for c in df.columns if c != "n_flag"]] = np.nan
    return df


# --------------------------------------------------------------------------- 参考の軸
@lru_cache(maxsize=1)
def ref_frames() -> dict[str, pd.DataFrame]:
    """既存の軸（sleeve_a / b / d）と規模（小さいほど上）の :func:`rank_frame`。

    Returns:
        dict[str, pd.DataFrame]: ``"a"``・``"b"``・``"d"``・``"size"`` → 月次系列。
    """
    out = {
        k: rank_frame(data.mask_universe(data.alpha(p))) for k, p in REF_AXES.items()
    }
    cap = data.mask_universe(data.monthly("cap"))
    out["size"] = rank_frame(-np.log(cap.where(cap > 0)))
    return out


@lru_cache(maxsize=1)
def ref_ranks() -> dict[str, pd.DataFrame]:
    """参考の軸の横断面の順位（相関の計算用）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄の順位。
    """
    mem, _ = _base()
    out = {}
    for k, p in REF_AXES.items():
        out[k] = data.alpha(p).reindex_like(mem).where(mem).rank(axis=1)
    cap = data.monthly("cap").reindex_like(mem).where(mem)
    out["size"] = (-cap).rank(axis=1)
    return out


def ols_alpha(
    y: pd.Series, x: pd.DataFrame, lags: int = config.NW_LAGS
) -> tuple[float, float]:
    """``y`` を ``x`` で回帰した切片（%/年）と、その Newey–West t 値を返す。

    Args:
        y (pd.Series): 月次の系列（小数）。
        x (pd.DataFrame): 説明変数（同じインデックス）。
        lags (int): Newey–West のラグ。

    Returns:
        tuple[float, float]: ``(切片 × 1200, t)``。観測が 24 未満なら ``(nan, nan)``。``y`` が ``x`` の線形結合と
            みなせる（残差の分散が ``y`` の分散の :data:`DEGENERATE_RESID` 倍以下。既存の軸そのものを既存の軸で
            回帰したときなど）ときも ``(nan, nan)``。残差がほぼ 0 だと t 値が浮動小数点の誤差だけで決まるため。

    Examples:
        >>> idx = pd.RangeIndex(60)
        >>> x = pd.DataFrame({"f": np.sin(np.arange(60))}, index=idx)
        >>> a, t = ols_alpha(0.001 + 0.5 * x["f"] + 0.0001 * np.cos(np.arange(60)), x)
        >>> round(a, 2)
        1.2
        >>> ols_alpha(x["f"], x)  # 自分自身で回帰すると t は意味を持たない
        (nan, nan)
    """
    d = pd.concat([y.rename("_y"), x], axis=1).dropna()
    if len(d) < 24:
        return np.nan, np.nan
    yy = d["_y"].to_numpy(dtype=float)
    xm = np.column_stack([np.ones(len(d)), d.drop(columns="_y").to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(xm, yy, rcond=None)
    e = yy - xm @ beta
    if float(np.var(e)) <= DEGENERATE_RESID * float(np.var(yy)):
        return np.nan, np.nan
    xtx_inv = np.linalg.pinv(xm.T @ xm)
    u = xm * e[:, None]
    s = u.T @ u
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1)
        g = u[lag:].T @ u[:-lag]
        s += w * (g + g.T)
    v = xtx_inv @ s @ xtx_inv
    se = float(np.sqrt(v[0, 0])) if v[0, 0] > 0 else np.nan
    return float(beta[0] * 1200), float(beta[0] / se) if se and se > 0 else np.nan


# --------------------------------------------------------------------------- ロングオンリー
def topq_weights(
    score: pd.DataFrame,
    enter: float = 1.0 - TOP_SHARE,
    exit: float | None = None,
    min_valid: int = MIN_VALID,
) -> pd.DataFrame:
    """スコア上位の等ウェイト（毎月組み直す）。有効な銘柄が足りない月はユニバース等ウェイト。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄（高いほど良い）。
        enter (float): 組入のパーセンタイル（既定 0.8 = 上位 20%）。
        exit (float | None): 売りのパーセンタイル（既定は ``enter`` と同じ = 毎月 Q5 に入れ替える）。
        min_valid (int): 有効な銘柄数の下限。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト（:func:`auto_research.common.portfolio.run_builder`）。
            有効な銘柄が足りずユニバース等ウェイトで埋めた月の次の月は、前月の保有を「持ち続ける」候補に
            しない（上位 20% から組み直す）。

    Examples:
        >>> w = topq_weights(score)  # doctest: +SKIP
    """
    exit = enter if exit is None else exit
    pct_all = cs_pct(score)
    n_valid = pct_all.notna().sum(axis=1)
    # 前の月がユニバース等ウェイトで埋めた月だったか（その保有は「持ち続ける」候補にしない）
    state = {"fallback": False}

    def decide(s: BuildState) -> pd.Series:
        """1 か月分の目標ウェイト。

        Args:
            s (BuildState): その月の状態（前月の保有 ``pre``・構成銘柄 ``members`` など）。

        Returns:
            pd.Series: 銘柄 → 1.0（等ウェイト。正規化は ``run_builder`` がする）。
        """
        if s.t not in pct_all.index or n_valid.get(s.t, 0) < min_valid:
            state["fallback"] = True
            return pd.Series(1.0, index=s.members)
        pct = pct_all.loc[s.t].dropna()
        pct = pct[pct.index.isin(s.members)]
        held = pd.Index([]) if state["fallback"] else s.pre.index
        state["fallback"] = False
        chosen = select_hysteresis(pct, held, enter, exit, min_n=config.MIN_HOLDINGS)
        return pd.Series(1.0, index=chosen)

    return run_builder(decide)


def flag_weights(flag: pd.DataFrame, sign: int) -> pd.DataFrame | None:
    """フラグのロングオンリー版のウェイト（+1: フラグ銘柄の等ウェイト、−1: フラグ銘柄を除いた等ウェイト）。

    +1 でフラグ銘柄が 30 未満の月は、ユニバース等ウェイトで埋める。開発期間の平均が :data:`MIN_FLAG_HOLD`
    未満なら、ロングオンリーでは組めないとして ``None`` を返す。

    Args:
        flag (pd.DataFrame): スコア月 × 銘柄の真偽（構成銘柄に絞ったもの）。
        sign (int): +1 / −1。

    Returns:
        pd.DataFrame | None: ウェイト、または ``None``。

    Examples:
        >>> w = flag_weights(psu_flag, -1)  # doctest: +SKIP
    """
    mem, _ = _base()
    f = flag.reindex_like(mem).fillna(False).astype(bool) & mem
    n = f.sum(axis=1)
    if sign > 0 and n.loc[config.EVAL_START : config.DEV_END].mean() < MIN_FLAG_HOLD:
        return None

    def decide(s: BuildState) -> pd.Series:
        """1 か月分の目標ウェイト。

        Args:
            s (BuildState): その月の状態。

        Returns:
            pd.Series: 銘柄 → 1.0（等ウェイト。正規化は ``run_builder`` がする）。
        """
        row = f.loc[s.t] if s.t in f.index else pd.Series(False, index=mem.columns)
        picked = row[row].index.intersection(s.members)
        if sign > 0:
            if len(picked) < config.MIN_HOLDINGS:
                return pd.Series(1.0, index=s.members)
            return pd.Series(1.0, index=picked)
        rest = s.members.difference(picked)
        return pd.Series(
            1.0, index=rest if len(rest) >= config.MIN_HOLDINGS else s.members
        )

    return run_builder(decide)


@lru_cache(maxsize=1)
def ew_monthly() -> pd.DataFrame:
    """ユニバース等ウェイト（毎月組み直す）の税後評価の月次系列（比べる相手）。

    Returns:
        pd.DataFrame: :attr:`auto_research.common.evaluate.Evaluation.monthly` と同じ列。キャッシュは
            最後のスコア月（封印中 / 解除時）と評価のコードのハッシュごとに分ける。

    Examples:
        >>> ew = ew_monthly()  # doctest: +SKIP
        >>> "at_excess_rs" in ew.columns  # doctest: +SKIP
        True
    """
    path = (
        CACHE_DIR
        / f"ew_monthly_{config.last_score_month():%Y%m}_{_eval_code_hash()}.pkl"
    )
    if path.exists():
        return pd.read_pickle(path)
    w = run_builder(lambda s: pd.Series(1.0, index=s.members))
    m = ev_mod.evaluate(w, "universe_ew").monthly
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    m.to_pickle(tmp)
    os.replace(tmp, path)
    return m


def _eval_code_hash() -> str:
    """評価のコード（auto_research の ``portfolio.py``・``evaluate.py``・``ledger.py``）のハッシュ。

    auto_research は別のセッションでも更新されるので、評価のコードが変わったら比べる相手（ユニバース等
    ウェイト）のキャッシュも作り直す。

    Returns:
        str: 8 桁の 16 進数。

    Examples:
        >>> len(_eval_code_hash())
        8
    """
    root = Path(ev_mod.__file__).resolve().parent
    h = hashlib.sha1()
    for name in ("portfolio.py", "evaluate.py", "ledger.py"):
        f = root / name
        h.update(f.read_bytes() if f.exists() else b"")
    return h.hexdigest()[:8]


def _windows() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """評価する期間（開発期間と、封印解除時の封印期間）。

    Returns:
        list[tuple[str, pd.Timestamp, pd.Timestamp]]: ``(列名の頭, 最初のスコア月, 最後のスコア月)`` の並び。
            封印中は ``[("dev", ...)]`` だけ、解除時は ``("h", ...)`` も加える。

    Examples:
        >>> [w[0] for w in _windows()]  # 封印中
        ['dev']
    """
    out = [("dev", config.EVAL_START, config.DEV_END)]
    if config.unsealed():
        out.append(("h", config.HOLDOUT_START, config.HOLDOUT_END))
    return out


def _lo_metrics(
    weights: pd.DataFrame, name: str, active: pd.Series, prefix: str
) -> tuple[dict[str, float], pd.DataFrame]:
    """ロングオンリーの税後評価（有効な月だけで要約）。

    Args:
        weights (pd.DataFrame): ウェイト。
        name (str): 名前。
        active (pd.Series): スコア月 → シグナルが有効か。
        prefix (str): 列名の頭（``"lo"`` / ``"hy"``）。

    Returns:
        tuple[dict[str, float], pd.DataFrame]: 指標と、月次の ``{prefix}_at_excess``・``{prefix}_vs_ew``。
            両方に切り捨てた台帳の列（``at_excess_rs``、auto_research の第 4 ラウンドの主指標）があれば、
            同じ差を ``{prefix}_vs_ew_rs`` にも出す（判定には使わない。第 2 ラウンドの事前の基準は従来の台帳）。
    """
    ev = ev_mod.evaluate(weights, name)
    m = ev.monthly
    base = ew_monthly()
    vs = m["at_excess"] - base["at_excess"].reindex(m.index)
    has_rs = "at_excess_rs" in m.columns and "at_excess_rs" in base.columns
    vs_rs = (
        m["at_excess_rs"] - base["at_excess_rs"].reindex(m.index) if has_rs else None
    )
    out: dict[str, float] = {}
    for w, a, b in _windows():
        idx = m.index[(m.index >= a) & (m.index <= b)]
        idx = idx[active.reindex(idx).fillna(False).to_numpy(dtype=bool)]
        if len(idx) == 0:
            continue
        wm = ev_mod.window_metrics(m.loc[idx], idx[0], idx[-1])
        d = vs.reindex(idx).dropna()
        out[f"{w}_{prefix}_at_excess"] = wm.get("at_excess", np.nan)
        out[f"{w}_{prefix}_at_excess_t"] = wm.get("at_excess_t", np.nan)
        out[f"{w}_{prefix}_vs_ew"] = float(d.mean() * 1200) if len(d) else np.nan
        out[f"{w}_{prefix}_vs_ew_t"] = (
            float(newey_west_t(d, config.NW_LAGS)) if len(d) > 2 else np.nan
        )
        out[f"{w}_{prefix}_turnover"] = wm.get("turnover", np.nan)
        out[f"{w}_{prefix}_tax_drag"] = wm.get("tax_drag", np.nan)
        out[f"{w}_{prefix}_n_hold"] = wm.get("n_hold", np.nan)
        if vs_rs is not None:
            d = vs_rs.reindex(idx).dropna()
            out[f"{w}_{prefix}_vs_ew_rs"] = float(d.mean() * 1200) if len(d) else np.nan
            out[f"{w}_{prefix}_vs_ew_rs_t"] = (
                float(newey_west_t(d, config.NW_LAGS)) if len(d) > 2 else np.nan
            )
    monthly = pd.DataFrame(
        {f"{prefix}_at_excess": m["at_excess"], f"{prefix}_vs_ew": vs}
    )
    if vs_rs is not None:
        monthly[f"{prefix}_vs_ew_rs"] = vs_rs
    return out, monthly


# --------------------------------------------------------------------------- 1 本の評価
def _summary(
    frame: pd.DataFrame, prefix: str, a: pd.Timestamp, b: pd.Timestamp
) -> dict[str, float]:
    """税控除前の系列を 1 つの期間で要約する。

    Args:
        frame (pd.DataFrame): :func:`rank_frame` / :func:`flag_frame` の系列。
        prefix (str): 列名の頭（``"dev"`` / ``"h"``）。
        a (pd.Timestamp): 最初のスコア月。
        b (pd.Timestamp): 最後のスコア月。

    Returns:
        dict[str, float]: 指標。
    """
    f = frame.loc[a:b]
    act = f["q5_ew"].notna()
    f = f[act]
    out: dict[str, float] = {f"{prefix}_n_months": float(len(f))}
    if len(f) == 0:
        return out
    out[f"{prefix}_first"] = f.index[0].strftime("%Y-%m")
    for col in ("q5_ew", "q5_ew_sec", "q5_ew_size", "ls", "q1_ew"):
        if col in f:
            x = f[col].dropna()
            out[f"{prefix}_{col}"] = float(x.mean() * 1200) if len(x) else np.nan
            out[f"{prefix}_{col}_t"] = (
                float(newey_west_t(x, config.NW_LAGS)) if len(x) > 2 else np.nan
            )
    if "ic" in f:
        x = f["ic"].dropna()
        out[f"{prefix}_ic1"] = float(x.mean()) if len(x) else np.nan
        out[f"{prefix}_ic1_t"] = (
            float(newey_west_t(x, config.NW_LAGS)) if len(x) > 2 else np.nan
        )
    if "q1" in f:
        means = [f[f"q{k}"].mean() for k in range(1, N_Q + 1)]
        out[f"{prefix}_mono"] = float(
            pd.Series(means).corr(pd.Series(range(N_Q)), method="spearman")
        )
        out[f"{prefix}_n_valid"] = float(f["n_valid"].mean())
        out[f"{prefix}_n_q5"] = float(f["n_q5"].mean())
    if "n_flag" in f:
        out[f"{prefix}_n_flag"] = float(f["n_flag"].mean())
    return out


def evaluate_signal(spec: Spec, refs: bool = True) -> Result:
    """1 本のシグナルを単独で評価する（税控除前の系列・税後のロングオンリー・参考の回帰と相関・判定）。

    Args:
        spec (Spec): シグナル。
        refs (bool): 既存の軸との回帰・相関を計算するか。

    Returns:
        Result: 指標と月次系列。

    Examples:
        >>> res = evaluate_signal(Spec("x", "test", panel, sign=1))  # doctest: +SKIP
        >>> res.metrics["verdict"]  # doctest: +SKIP
        'pass'
    """
    p = _signed_panel(spec)
    if spec.kind == "flag":
        frame = flag_frame(p, spec.sign)
    else:
        frame = rank_frame(p)
    metrics: dict[str, object] = {
        "name": spec.name,
        "family": spec.family,
        "kind": spec.kind,
        "sign": spec.sign,
        "hypothesis": spec.hypothesis,
    }
    for w, a, b in _windows():
        metrics.update(_summary(frame, w, a, b))
    # サブ期間
    wins, n_sub = 0, 0
    for label, (a, b) in config.SUB_PERIODS.items():
        x = frame["q5_ew"].loc[pd.Timestamp(a) : pd.Timestamp(b)].dropna()
        metrics[f"dev_q5_ew_{label}"] = float(x.mean() * 1200) if len(x) else np.nan
        if len(x) >= spec.min_sub:
            n_sub += 1
            wins += int(x.mean() > 0)
    metrics["dev_wins"] = float(wins)
    metrics["dev_n_sub"] = float(n_sub)
    metrics["min_active"] = float(spec.min_active)
    monthly = frame[["q5_ew", "q5_ew_sec", "q5_ew_size", "ls"]].copy()
    # 参考: 既存の軸と規模
    if refs:
        rf = ref_frames()
        x = pd.DataFrame({k: v["q5_ew"] for k, v in rf.items()})
        dev = frame.loc[config.EVAL_START : config.DEV_END, "q5_ew"].dropna()
        a_, t_ = ols_alpha(dev, x.reindex(dev.index))
        metrics["dev_alpha_ref"], metrics["dev_alpha_ref_t"] = a_, t_
        act = frame["q5_ew"].notna()
        act = act[act].loc[config.EVAL_START : config.DEV_END].index
        if spec.kind == "rank":
            r = p.rank(axis=1)
            for k, rr in ref_ranks().items():
                c = r.corrwith(rr.reindex_like(r), axis=1)
                metrics[f"dev_corr_{k}"] = float(c.reindex(act).mean())
        else:
            # フラグは「フラグ銘柄の平均パーセンタイル − 全体の平均」（傾き）
            for k, rr in ref_ranks().items():
                pr = rr.div(rr.count(axis=1), axis=0)
                tilt = pr.where(p).mean(axis=1) - pr.mean(axis=1)
                metrics[f"dev_corr_{k}"] = float(tilt.reindex(act).mean())
    # ロングオンリー（税後）
    active = frame["q5_ew"].notna()
    if spec.lo:
        if spec.kind == "flag":
            w = flag_weights(p, spec.sign)
            if w is not None:
                lo, mm = _lo_metrics(w, spec.name, active, "lo")
                metrics.update(lo)
                monthly = monthly.join(mm)
        else:
            lo, mm = _lo_metrics(topq_weights(p), spec.name, active, "lo")
            metrics.update(lo)
            monthly = monthly.join(mm)
            hy, mh = _lo_metrics(topq_weights(p, exit=HY_EXIT), spec.name, active, "hy")
            metrics.update(hy)
            monthly = monthly.join(mh)
    verdict, reasons = judge(metrics)
    metrics["verdict"] = verdict
    metrics["reasons"] = reasons
    return Result(name=spec.name, metrics=metrics, monthly=monthly)


def judge(m: dict[str, object], prefix: str = "dev") -> tuple[str, str]:
    """事前の基準で判定する（モジュールの docstring の「採用の判断」）。

    Args:
        m (dict[str, object]): :func:`evaluate_signal` の指標。
        prefix (str): 期間の頭。

    Returns:
        tuple[str, str]: ``("strong" | "pass" | "fail" | "n/a", 満たさなかった条件)``。

    Examples:
        >>> judge({"dev_n_months": 120, "dev_q5_ew": 3.0, "dev_q5_ew_t": 3.5, "dev_lo_vs_ew": 1.0,
        ...        "dev_wins": 3, "dev_n_sub": 3, "dev_q5_ew_sec": 1.0, "dev_q5_ew_size": 1.0,
        ...        "dev_alpha_ref_t": 2.5})
        ('strong', '')
    """

    def g(k: str) -> float:
        """指標を float で取り出す（無い・数でないものは NaN）。

        Args:
            k (str): 列名から ``{prefix}_`` を除いた名前。

        Returns:
            float: 値。
        """
        v = m.get(f"{prefix}_{k}", np.nan)
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.nan

    min_active = float(m.get("min_active", MIN_ACTIVE_MONTHS))
    if not g("n_months") >= min_active:
        return "n/a", f"有効な月が {min_active:.0f} 未満"
    fails = []
    if not g("q5_ew_t") >= 2.0:
        fails.append("t<2")
    lo = g("lo_vs_ew")
    if np.isfinite(lo) and not lo > 0:
        fails.append("税後でEW以下")
    if not (g("n_sub") >= 2 and g("wins") >= 2):
        fails.append("サブ期間<2勝")
    if not (g("q5_ew_sec") > 0 and g("q5_ew_size") > 0):
        fails.append("セクター/規模内で負")
    if fails:
        return "fail", "、".join(fails)
    if g("q5_ew_t") >= 3.0 and g("alpha_ref_t") >= 2.0:
        return "strong", ""
    return "pass", ""


def _worker(spec: Spec) -> Result:
    """並列評価用の 1 本分（例外は結果に書く）。

    Args:
        spec (Spec): シグナル。

    Returns:
        Result: :func:`evaluate_signal` の結果。例外が出たら、``metrics`` に ``error`` を入れた結果。

    Examples:
        >>> r = _worker(spec)  # doctest: +SKIP
    """
    try:
        return evaluate_signal(spec)
    except Exception as e:  # noqa: BLE001
        return Result(
            name=spec.name,
            metrics={
                "name": spec.name,
                "family": spec.family,
                "verdict": "error",
                "reasons": repr(e),
            },
        )


def scan(
    specs: list[Spec], n_jobs: int = 2
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """複数のシグナルを単独で評価し、1 行 1 シグナルの表と月次系列を返す。

    親プロセスで共通のデータ（ユニバース・リターン・参考の軸・ユニバース等ウェイトの税後評価）を読んでから
    fork する。メモリと CPU を考えて ``n_jobs`` は 2〜4 程度にする。

    Args:
        specs (list[Spec]): シグナル。
        n_jobs (int): プロセス数（1 なら逐次）。

    Returns:
        tuple[pd.DataFrame, dict[str, pd.DataFrame]]: 表（行 = シグナル）と、名前 → 月次系列。

    Examples:
        >>> table, monthly = scan([Spec("x", "test", panel)])  # doctest: +SKIP
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    (
        _base(),
        sector_groups(),
        size_groups(),
        _demeaned_cached("sec"),
        _demeaned_cached("size"),
    )
    ref_frames(), ref_ranks(), ew_monthly()
    data.benchmark(), data.returns("rtn"), ev_mod.liquidity(), data.fx()
    if n_jobs <= 1 or len(specs) <= 1:
        results = [_worker(s) for s in specs]
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(n_jobs, len(specs)), mp_context=ctx
        ) as ex:
            results = list(ex.map(_worker, specs))
    table = pd.DataFrame([r.metrics for r in results]).set_index("name")
    return table, {r.name: r.monthly for r in results}


#: 表に出す主な列（この順）
MAIN_COLS: list[str] = [
    "family",
    "kind",
    "sign",
    "verdict",
    "reasons",
    "dev_first",
    "dev_n_months",
    "dev_q5_ew",
    "dev_q5_ew_t",
    "dev_q5_ew_sec",
    "dev_q5_ew_sec_t",
    "dev_q5_ew_size",
    "dev_q5_ew_size_t",
    "dev_q5_ew_2009_13",
    "dev_q5_ew_2014_17",
    "dev_q5_ew_2018_21",
    "dev_wins",
    "dev_lo_at_excess",
    "dev_lo_vs_ew",
    "dev_lo_vs_ew_t",
    "dev_lo_turnover",
    "dev_lo_tax_drag",
    "dev_hy_vs_ew",
    "dev_hy_turnover",
    "dev_ls",
    "dev_ls_t",
    "dev_ic1",
    "dev_mono",
    "dev_alpha_ref",
    "dev_alpha_ref_t",
    "dev_corr_a",
    "dev_corr_b",
    "dev_corr_d",
    "dev_corr_size",
    "dev_n_valid",
    "dev_n_q5",
    "dev_n_flag",
]


def save_scan(
    table: pd.DataFrame,
    monthly: dict[str, pd.DataFrame],
    out_dir: Path,
    stem: str = "standalone",
) -> None:
    """走査の結果を保存する（表は CSV、月次系列は pickle = git 管理外）。

    Args:
        table (pd.DataFrame): :func:`scan` の表。
        monthly (dict[str, pd.DataFrame]): :func:`scan` の月次系列。
        out_dir (Path): 出力先。
        stem (str): ファイル名の頭。

    Returns:
        None

    Examples:
        >>> save_scan(table, monthly, Path("auto_research_india/analysis/s04_x/output"))  # doctest: +SKIP
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in MAIN_COLS if c in table.columns]
    rest = [c for c in table.columns if c not in cols]
    t = table[cols + rest]
    num = t.select_dtypes("number").columns
    t = t.copy()
    t[num] = t[num].round(4)
    t.to_csv(out_dir / f"{stem}.csv")
    pd.to_pickle(monthly, out_dir / f"{stem}_monthly.pkl")
