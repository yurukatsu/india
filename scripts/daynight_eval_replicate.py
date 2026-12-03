r"""日中 / 夜間シグナルの論文再現（Barardehi, Bogousslavsky & Muravyev 2026, RFS）用の評価ヘルパー。

``experiments/daynight/01_replication.ipynb`` から使う。データの読み込みはノートブック側で行い、ここには
月次の分位ソート・ロングショート・因子アルファ・Jegadeesh–Titman の重複コホート・条件付き二重ソート・
Fama–MacBeth・週次のイベントタイム利益といった、日付 × 銘柄のワイドパネルに対する計算だけを置く。

規約（``alphaeval`` と同じ）:

- パネルは月末 × 銘柄の ``DataFrame``。リターン ``ret`` の行 :math:`m` は「月 :math:`m` のリターン」。
- シグナル・ウェイト・ユニバースの行 :math:`t` は月末 :math:`t` に確定した値で、月 :math:`t+1` を保有する。
- 分位ソートの戻り値（ポートフォリオのリターン）は **保有月** を index にする（月末 :math:`t` の分位 →
  行 :math:`t+1`）。部分期間（IS / OOS、板寄せ前後、2020 年除外）は保有月で切る（:func:`period_masks`）。
- 分位番号は ``n`` が最上位（シグナルが高い）、``1`` が最下位。ロングショートは ``Q_n − Q_1``。
- 保有月に欠損リターンの銘柄（上場廃止など）はウェイトを残りの銘柄で正規化し直す。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        import daynight_eval_replicate as dr
        lab = dr.group_labels(sig, univ_mask, 10)
        port = dr.group_returns(lab, ret.shift(-1), cap, 10)
        dr.summarize(port[10] - port[1], factors)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.event import newey_west_t, ols_newey_west

#: 2013-04-01 に板寄せ（プレオープン）が全銘柄に拡大。12-2 の形成期間が全部その後に入る最初の保有月は 2014-04。
AUCTION_ALL_STOCKS = pd.Timestamp("2013-04-01")
PRE_AUCTION_LAST_HOLD = pd.Timestamp("2013-03-31")
POST_AUCTION_FIRST_HOLD = pd.Timestamp("2014-04-30")
IS_LAST_HOLD = pd.Timestamp("2017-12-31")

#: GIND3M（Bloomberg の 3 か月国債利回り）が無い 2012 年までの無リスク金利の近似（年率 %）。
#: RBI Annual Report の付表にある 91 日 T-bill 利回りの会計年度（4 月〜翌 3 月）の値。
#: 2008-01〜03 は FY2007-08 の代わりに FY2008-09 の値、2012-04〜12 は GIND3M の 2012-12-31 の値で近似する。
RF_FISCAL_APPROX: dict[tuple[str, str], float] = {
    ("2008-01", "2009-03"): 7.1,
    ("2009-04", "2010-03"): 3.6,
    ("2010-04", "2011-03"): 6.2,
    ("2011-04", "2012-03"): 8.4,
    ("2012-04", "2012-12"): 8.2,
}


# ---------------------------------------------------------------------------
# 小道具
# ---------------------------------------------------------------------------
def blom(values: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """各行（月末）内で Blom 正規スコア :math:`\\Phi^{-1}((r - 3/8)/(N + 1/4))` に変換する。

    Args:
        values (pd.DataFrame): 月末 × 銘柄の値（欠損は NaN のまま）。
        mask (pd.DataFrame | None): 真の銘柄だけで順位付けする（ユニバース）。``None`` なら全銘柄。

    Returns:
        pd.DataFrame: 同じ形の正規スコア（行ごとに平均 0、ほぼ分散 1）。

    Examples:
        >>> df = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=[0])
        >>> blom(df).round(3).iloc[0].tolist()
        [-0.869, 0.0, 0.869]
    """
    v = (
        values
        if mask is None
        else values.where(mask.reindex_like(values).fillna(False))
    )
    ranks = v.rank(axis=1, method="average")
    n = v.notna().sum(axis=1)
    u = ranks.sub(3.0 / 8.0).div(n.add(1.0 / 4.0), axis=0)
    return pd.DataFrame(
        norm.ppf(u.to_numpy(dtype=float)), index=v.index, columns=v.columns
    )


def to_holding_index(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """月末 :math:`t` の index を保有月 :math:`t+1` の月末に付け替える。

    Args:
        df (pd.DataFrame | pd.Series): 月末 index のパネルまたは系列。

    Returns:
        pd.DataFrame | pd.Series: index を 1 か月後の月末にしたコピー。

    Examples:
        >>> s = pd.Series([1.0], index=pd.to_datetime(["2020-01-31"]))
        >>> to_holding_index(s).index[0].date()
        datetime.date(2020, 2, 29)
    """
    out = df.copy()
    out.index = pd.DatetimeIndex(df.index) + pd.offsets.MonthEnd(1)
    return out


def period_masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """保有月の index に部分期間のマスクを付ける。

    - ``all``: 全期間
    - ``IS`` / ``OOS``: 保有月 ≤ 2017-12 / ≥ 2018-01（ユニバース拡大の前後）
    - ``pre_auction``: 保有月 ≤ 2013-03（形成期間の始値の多くが最初の約定）
    - ``post_auction``: 保有月 ≥ 2014-04（12-2 の形成期間が全部、全銘柄の板寄せ導入後）
    - ``ex2020``: 2020 年の保有月を除く
    - ``ex2008_09``: 2008〜2009 年（世界金融危機とモメンタム・クラッシュ）の保有月を除く

    Args:
        index (pd.DatetimeIndex): 保有月の月末。

    Returns:
        dict[str, np.ndarray]: 名前 → bool 配列。

    Examples:
        >>> idx = pd.to_datetime(["2012-01-31", "2014-05-31", "2020-03-31"])
        >>> {k: v.tolist() for k, v in period_masks(idx).items()}["post_auction"]
        [False, True, True]
    """
    idx = pd.DatetimeIndex(index)
    return {
        "all": np.ones(len(idx), dtype=bool),
        "IS": np.asarray(idx <= IS_LAST_HOLD),
        "OOS": np.asarray(idx > IS_LAST_HOLD),
        "pre_auction": np.asarray(idx <= PRE_AUCTION_LAST_HOLD),
        "post_auction": np.asarray(idx >= POST_AUCTION_FIRST_HOLD),
        "ex2020": np.asarray(idx.year != 2020),
        "ex2008_09": np.asarray(~idx.year.isin([2008, 2009])),
    }


def nw_mean(x: pd.Series, lags: int = 3) -> tuple[float, float]:
    """平均と Newey–West t 値。

    Args:
        x (pd.Series): 時系列（NaN は除く）。
        lags (int): ラグ数。

    Returns:
        tuple[float, float]: ``(平均, t 値)``。

    Examples:
        >>> m, t = nw_mean(pd.Series([1.0, 2.0, 3.0] * 10), lags=0)
        >>> round(m, 2), round(t, 2)
        (2.0, 13.42)
    """
    v = pd.Series(x).dropna()
    return float(v.mean()) if len(v) else float("nan"), newey_west_t(v, lags=lags)


# ---------------------------------------------------------------------------
# 分位ソート
# ---------------------------------------------------------------------------
def group_labels(
    score: pd.DataFrame,
    mask: pd.DataFrame,
    n: int,
    segments: pd.DataFrame | None = None,
    min_per_group: int = 3,
) -> pd.DataFrame:
    """月ごとにユニバース内で ``n`` 分位の番号（``n`` = 最上位）を付ける。

    パーセンタイルは中央順位 :math:`(\\mathrm{rank} - 0.5)/N`（``alphaeval.quantile`` と同じ）で、
    分位は :math:`\\lfloor p\\,n \\rfloor + 1`。``segments`` を渡すと各区分の中で別々に分位を付ける
    （サイズ区分内のソートや、条件付き二重ソートの 2 段目）。区分の銘柄数が ``n × min_per_group`` 未満の
    月・区分は欠損にする。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のシグナル。
        mask (pd.DataFrame): 月末 × 銘柄の bool（ユニバース）。
        n (int): 分位数。
        segments (pd.DataFrame | None): 月末 × 銘柄の区分ラベル（数値）。``None`` なら全体で 1 区分。
        min_per_group (int): 1 分位あたりの最低銘柄数。

    Returns:
        pd.DataFrame: 月末 × 銘柄の分位番号（float、1..n、欠損は NaN）。

    Examples:
        >>> s = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=list("abcd"))
        >>> m = s.notna()
        >>> group_labels(s, m, 2, min_per_group=1).iloc[0].tolist()
        [1.0, 1.0, 2.0, 2.0]
    """
    m = mask.reindex_like(score).fillna(False).astype(bool)
    s = score.where(m)
    if segments is None:
        segs = pd.DataFrame(0.0, index=s.index, columns=s.columns).where(s.notna())
    else:
        segs = segments.reindex_like(s).where(s.notna())
    out = pd.DataFrame(np.nan, index=s.index, columns=s.columns)
    for g in np.unique(segs.stack().dropna().to_numpy()):
        sg = s.where(segs == g)
        cnt = sg.notna().sum(axis=1)
        pct = (sg.rank(axis=1, method="average") - 0.5).div(cnt.where(cnt > 0), axis=0)
        lab = np.floor(pct * n) + 1
        lab = lab.clip(upper=n).where(cnt.ge(n * min_per_group), axis=0)
        out = out.fillna(lab)
    return out


def weighted_return(weight: pd.DataFrame, ret_next: pd.DataFrame) -> pd.Series:
    """ウェイト（月末 :math:`t`）と翌月リターンからポートフォリオのリターンを作る（欠損リターンは除いて正規化）。

    Args:
        weight (pd.DataFrame): 月末 × 銘柄の非負のウェイト（正規化前でよい、NaN は 0 扱い）。
        ret_next (pd.DataFrame): 月末 :math:`t` の行に月 :math:`t+1` のリターンを置いたもの（``ret.shift(-1)``）。

    Returns:
        pd.Series: 月末 :math:`t` index のリターン（ウェイトが無い月は NaN）。

    Examples:
        >>> w = pd.DataFrame([[1.0, 3.0]], columns=["a", "b"])
        >>> r = pd.DataFrame([[0.1, np.nan]], columns=["a", "b"])
        >>> weighted_return(w, r).tolist()
        [0.1]
    """
    r = ret_next.reindex_like(weight)
    w = weight.where(r.notna()).fillna(0.0)
    den = w.sum(axis=1)
    num = (w * r.fillna(0.0)).sum(axis=1)
    return num.div(den.where(den > 0))


def group_returns(
    labels: pd.DataFrame,
    ret_next: pd.DataFrame,
    weight: pd.DataFrame | None,
    n: int,
) -> pd.DataFrame:
    """分位ごとのポートフォリオのリターン（保有月 index）。

    Args:
        labels (pd.DataFrame): :func:`group_labels` の戻り値。
        ret_next (pd.DataFrame): 月末 :math:`t` の行に月 :math:`t+1` のリターン。
        weight (pd.DataFrame | None): 月末 :math:`t` の時価総額など（``None`` なら等ウェイト）。
        n (int): 分位数。

    Returns:
        pd.DataFrame: 保有月 × 分位（列 1..n）のリターン。

    Examples:
        >>> lab = pd.DataFrame([[1.0, 2.0]], columns=["a", "b"], index=pd.to_datetime(["2020-01-31"]))
        >>> r = pd.DataFrame([[0.01, 0.03]], columns=["a", "b"], index=lab.index)
        >>> group_returns(lab, r, None, 2).iloc[0].tolist()
        [0.01, 0.03]
    """
    base = (
        pd.DataFrame(1.0, index=labels.index, columns=labels.columns)
        if weight is None
        else weight.reindex_like(labels)
    )
    cols = {
        q: weighted_return(base.where(labels == q), ret_next) for q in range(1, n + 1)
    }
    return to_holding_index(pd.DataFrame(cols))


def turnover_top(labels: pd.DataFrame, q: int) -> pd.Series:
    """分位 ``q`` を等ウェイトで持ったときの片道回転率（ドリフト無視、:math:`\\tfrac12\\sum|w_t - w_{t-1}|`）。

    Args:
        labels (pd.DataFrame): :func:`group_labels` の戻り値。
        q (int): 分位番号。

    Returns:
        pd.Series: 月末 index の片道回転率（最初の月は NaN）。

    Examples:
        >>> lab = pd.DataFrame([[2.0, 1.0], [1.0, 2.0]], columns=["a", "b"])
        >>> turnover_top(lab, 2).tolist()
        [nan, 1.0]
    """
    w = (labels == q).astype(float)
    w = w.div(w.sum(axis=1).where(lambda x: x > 0), axis=0).fillna(0.0)
    to = 0.5 * w.diff().abs().sum(axis=1)
    to.iloc[0] = np.nan
    return to


# ---------------------------------------------------------------------------
# 因子
# ---------------------------------------------------------------------------
def load_rf(
    hold_index: pd.DatetimeIndex,
    macro_daily: str = "../../data/macro/daily.pkl",
    column: str = "gind3m",
) -> pd.Series:
    """保有月ごとの月次の無リスク金利（小数）を作る。

    保有月 :math:`m` の金利は、前月末（月 :math:`m-1` の最終営業日）の 3 か月国債利回り（年率 %）を
    12 で割ったもの。GIND3M が無い 2012 年までは :data:`RF_FISCAL_APPROX`（RBI の 91 日 T-bill の
    会計年度の値）で埋める。近似の誤差は L/S のアルファに「市場ベータ × 誤差」でしか効かない。

    Args:
        hold_index (pd.DatetimeIndex): 保有月の月末。
        macro_daily (str): ``data/macro/daily.pkl`` のパス。
        column (str): 利回りの列名。

    Returns:
        pd.Series: 保有月 index の月次無リスク金利（例 0.005 = 0.5%/月）。

    Examples:
        >>> rf = load_rf(pd.date_range("2008-01-31", periods=3, freq="M"))  # doctest: +SKIP
        >>> round(rf.iloc[0] * 1200, 1)  # doctest: +SKIP
        7.1
    """
    idx = pd.DatetimeIndex(hold_index)
    y = pd.read_pickle(macro_daily)[column].dropna()
    y_me = y.resample("M").last()
    y_me.index = y_me.index + pd.offsets.MonthEnd(1)  # 前月末の利回り → 保有月
    out = y_me.reindex(idx)
    for (a, b), v in RF_FISCAL_APPROX.items():
        sel = (idx >= pd.Timestamp(a)) & (
            idx <= pd.Timestamp(b) + pd.offsets.MonthEnd(0)
        )
        out[sel & out.isna().to_numpy()] = v
    return (out.ffill() / 1200.0).rename("RF")


def _two_by_three(
    size: pd.DataFrame,
    char: pd.DataFrame,
    mask: pd.DataFrame,
    cap: pd.DataFrame,
    ret_next: pd.DataFrame,
) -> pd.Series:
    """サイズ中央値 × 特性 30/70% の 2×3 ソートで (高 − 低) の因子リターン（時価総額加重、保有月 index）。"""
    m = mask & size.notna() & char.notna()
    small = size.where(m).rank(axis=1, pct=True) <= 0.5
    cpct = char.where(m).rank(axis=1, pct=True)
    lo, hi = cpct <= 0.3, cpct > 0.7
    legs = {}
    for sname, sm in (("S", small), ("B", ~small & m)):
        for cname, cm in (("L", lo), ("H", hi)):
            legs[sname + cname] = weighted_return(cap.where(sm & cm & m), ret_next)
    f = 0.5 * (legs["SH"] + legs["BH"]) - 0.5 * (legs["SL"] + legs["BL"])
    return to_holding_index(f)


def build_factors(
    mask: pd.DataFrame,
    cap: pd.DataFrame,
    ret: pd.DataFrame,
    btm: pd.DataFrame,
    mom: pd.DataFrame,
    rf: pd.Series | None = None,
) -> pd.DataFrame:
    """ユニバースから簡易の市場・SMB・HML・UMD を作る（保有月 index）。

    - ``MKT``: ユニバースの時価総額加重リターン（総リターン）。``MKT_EW`` は等ウェイト。
      ``RF`` は無リスク金利、``MKT_RF = MKT − RF`` は回帰に使う市場の超過リターン。
      自己資金ゼロの L/S でも、因子側の市場が総リターンだと切片に「ベータ × rf」が入る
      （L/S = α + β·MKT = (α + β·rf) + β·(MKT − rf)）。モメンタムの L/S はベータが負なので、
      rf を引かないと α を過大に出す。
    - ``SMB``: 時価総額の中央値で 2 分割した (小型 − 大型) の等平均（B/M の 3 分割で平均）。
    - ``HML`` / ``UMD``: 2×3（サイズ中央値 × 特性 30/70%）の (高 − 低)。

    Args:
        mask (pd.DataFrame): 月末 × 銘柄のユニバース（bool）。
        cap (pd.DataFrame): 月末の時価総額。
        ret (pd.DataFrame): 月次リターン（行 :math:`m` = 月 :math:`m`）。
        btm (pd.DataFrame): 簿価時価比率（正の値だけ使う）。
        mom (pd.DataFrame): 12-1 モメンタム。
        rf (pd.Series | None): 保有月 index の月次無リスク金利（:func:`load_rf`）。``None`` なら 0。

    Returns:
        pd.DataFrame: 保有月 × ``MKT`` / ``MKT_EW`` / ``RF`` / ``MKT_RF`` / ``SMB`` / ``HML`` / ``UMD``。

    Examples:
        >>> f = build_factors(mask, cap, ret, 1 / pbr, mom12_1)  # doctest: +SKIP
    """
    ret_next = ret.shift(-1).reindex_like(mask)
    m = mask.astype(bool)
    mkt = to_holding_index(weighted_return(cap.where(m), ret_next))
    mkt_ew = to_holding_index(
        weighted_return(
            pd.DataFrame(1.0, index=m.index, columns=m.columns).where(m), ret_next
        )
    )
    size = cap.where(m)
    b = btm.where(btm > 0)
    hml = _two_by_three(size, b, m, cap, ret_next)
    umd = _two_by_three(size, mom, m, cap, ret_next)
    # SMB: B/M の 3 分割それぞれで (小 − 大) を取り平均
    small = size.rank(axis=1, pct=True) <= 0.5
    bp = b.where(m).rank(axis=1, pct=True)
    parts = []
    for cm in (bp <= 0.3, (bp > 0.3) & (bp <= 0.7), bp > 0.7):
        s_ = weighted_return(cap.where(small & cm & m), ret_next)
        b_ = weighted_return(cap.where(~small & cm & m & size.notna()), ret_next)
        parts.append(s_ - b_)
    smb = to_holding_index(sum(parts) / 3.0)
    out = pd.DataFrame(
        {"MKT": mkt, "MKT_EW": mkt_ew, "SMB": smb, "HML": hml, "UMD": umd}
    )
    out["RF"] = 0.0 if rf is None else rf.reindex(out.index)
    out["MKT_RF"] = out["MKT"] - out["RF"]
    return out


FACTOR_MODELS: dict[str, tuple[str, ...]] = {
    "capm": ("MKT_RF",),
    "ff3": ("MKT_RF", "SMB", "HML"),
    "ff4": ("MKT_RF", "SMB", "HML", "UMD"),
}


def summarize(
    x: pd.Series,
    factors: pd.DataFrame | None = None,
    lags: int = 3,
    scale: float = 100.0,
    models: Mapping[str, Sequence[str]] = FACTOR_MODELS,
) -> pd.Series:
    """ロングショート（または超過）系列の平均・t 値と因子アルファ。

    Args:
        x (pd.Series): 保有月 index のリターン系列。
        factors (pd.DataFrame | None): :func:`build_factors` の戻り値。``None`` ならアルファを出さない。
        lags (int): Newey–West のラグ数。
        scale (float): 表示の倍率（100 で %/月）。
        models (Mapping[str, Sequence[str]]): モデル名 → 因子の列名。

    Returns:
        pd.Series: ``mean`` / ``t`` / ``{model}_a`` / ``{model}_t`` / ``capm_b``（CAPM の市場ベータ）/ ``n``。

    Examples:
        >>> s = pd.Series([0.01, 0.02, 0.0] * 20, index=pd.date_range("2010-01-31", periods=60, freq="M"))
        >>> round(summarize(s)["mean"], 2)
        1.0
    """
    v = x.dropna()
    m, t = nw_mean(v, lags)
    out = {"mean": m * scale, "t": t}
    if factors is not None:
        for name, cols in models.items():
            res = ols_newey_west(v, factors.reindex(v.index)[list(cols)], lags=lags)
            out[f"{name}_a"] = res.loc["const", "coef"] * scale
            out[f"{name}_t"] = res.loc["const", "t"]
            if name == "capm":
                out["capm_b"] = res.loc[cols[0], "coef"]
    out["n"] = float(len(v))
    return pd.Series(out)


def sort_summary(
    port: pd.DataFrame,
    factors: pd.DataFrame | None,
    market: pd.Series | None = None,
    lags: int = 3,
    subset: np.ndarray | None = None,
) -> pd.Series:
    """分位ポートフォリオから L/S（最上位 − 最下位）と両脚の対市場超過を要約する。

    Args:
        port (pd.DataFrame): :func:`group_returns` の戻り値（列 1..n）。
        factors (pd.DataFrame | None): 因子（:func:`build_factors`）。
        market (pd.Series | None): 両脚の超過を測る基準（VW ソートなら ``MKT``、EW なら ``MKT_EW``）。
        lags (int): Newey–West のラグ数。
        subset (np.ndarray | None): ``port`` の行に対する bool マスク（部分期間）。

    Returns:
        pd.Series: L/S の ``mean`` / ``t`` / アルファ、``top_x`` / ``top_t``（最上位 − 基準）、
        ``bot_x`` / ``bot_t``（最下位 − 基準）。

    Examples:
        >>> sort_summary(port, factors, factors["MKT"])  # doctest: +SKIP
    """
    p = port if subset is None else port.loc[subset]
    n = int(p.columns.max())
    s = summarize(p[n] - p[1], factors, lags=lags)
    if market is not None:
        mk = market.reindex(p.index)
        for leg, q in (("top", n), ("bot", 1)):
            m, t = nw_mean(p[q] - mk, lags)
            s[f"{leg}_x"], s[f"{leg}_t"] = 100 * m, t
    return s


# ---------------------------------------------------------------------------
# 二重ソート
# ---------------------------------------------------------------------------
def conditional_double_sort(
    first: pd.DataFrame,
    second: pd.DataFrame,
    mask: pd.DataFrame,
    n1: int,
    n2: int,
    ret_next: pd.DataFrame,
    weight: pd.DataFrame | None,
    min_per_group: int = 3,
) -> pd.DataFrame:
    """条件付き二重ソート: ``first`` で ``n1`` 分位に分け、その中で ``second`` で ``n2`` 分位に分ける。

    Args:
        first (pd.DataFrame): 1 段目のシグナル（例: 日中 / 夜間のボラティリティ比、夜間シグナル）。
        second (pd.DataFrame): 2 段目のシグナル（例: 日中シグナル）。
        mask (pd.DataFrame): ユニバース。
        n1 (int): 1 段目の分位数。
        n2 (int): 2 段目の分位数。
        ret_next (pd.DataFrame): 翌月リターン（``ret.shift(-1)``）。
        weight (pd.DataFrame | None): 時価総額（``None`` なら等ウェイト）。
        min_per_group (int): セルあたりの最低銘柄数。

    Returns:
        pd.DataFrame: 保有月 × 列 ``(g1, "ls")``（各 1 段目の分位内の ``second`` の L/S）と ``("avg", "ls")``
        （1 段目で平均した L/S）。

    Examples:
        >>> conditional_double_sort(vr, idsig, mask, 5, 5, ret.shift(-1), cap)  # doctest: +SKIP
    """
    both = mask & first.notna() & second.notna()
    l1 = group_labels(first, both, n1, min_per_group=min_per_group * n2)
    l2 = group_labels(
        second, both & l1.notna(), n2, segments=l1, min_per_group=min_per_group
    )
    cols = {}
    for g in range(1, n1 + 1):
        lab = l2.where(l1 == g)
        p = group_returns(lab, ret_next, weight, n2)
        cols[(g, "ls")] = p[n2] - p[1]
    out = pd.DataFrame(cols)
    out[("avg", "ls")] = out.mean(axis=1, skipna=False)
    return out


# ---------------------------------------------------------------------------
# Jegadeesh–Titman の重複コホート
# ---------------------------------------------------------------------------
def cohort_ls(
    labels: pd.DataFrame,
    ret: pd.DataFrame,
    weight: pd.DataFrame | None,
    n: int,
    max_h: int,
) -> pd.DataFrame:
    """月末 :math:`t` に作った L/S（固定ウェイト）の :math:`h` か月後（月 :math:`t+h`）のリターン。

    形成後のユニバース脱落は問わない（リターンがある限り持ち続ける）。リターンが欠けた銘柄は除いて正規化する。

    Args:
        labels (pd.DataFrame): :func:`group_labels` の戻り値（月末 :math:`t`）。
        ret (pd.DataFrame): 月次リターン（行 :math:`m` = 月 :math:`m`）。
        weight (pd.DataFrame | None): 形成時の時価総額（``None`` なら等ウェイト）。
        n (int): 分位数。
        max_h (int): 最長の保有月数。

    Returns:
        pd.DataFrame: 形成月 :math:`t` × 経過月数 :math:`h = 1..max\\_h` の L/S リターン。

    Examples:
        >>> cohort_ls(lab, ret, None, 5, 60)  # doctest: +SKIP
    """
    base = (
        pd.DataFrame(1.0, index=labels.index, columns=labels.columns)
        if weight is None
        else weight.reindex_like(labels)
    )
    wl, ws = base.where(labels == n), base.where(labels == 1)
    r = ret.reindex(columns=labels.columns)
    out = {}
    for h in range(1, max_h + 1):
        rh = r.shift(-h).reindex(labels.index)
        out[h] = weighted_return(wl, rh) - weighted_return(ws, rh)
    return pd.DataFrame(out)


def jt_calendar(
    cohorts: pd.DataFrame, h_from: int, h_to: int, min_cohorts: int | None = None
) -> pd.Series:
    """重複コホートの暦月リターン: 保有月 :math:`m` で :math:`h \\in [h\\_from, h\\_to]` 前に作った L/S の平均。

    Args:
        cohorts (pd.DataFrame): :func:`cohort_ls` の戻り値。
        h_from (int): 最短の経過月数。
        h_to (int): 最長の経過月数。
        min_cohorts (int | None): 最低コホート数（既定は窓の長さの全部）。

    Returns:
        pd.Series: 保有月 index の平均 L/S リターン。

    Examples:
        >>> jt_calendar(coh, 13, 60)  # doctest: +SKIP
    """
    need = (h_to - h_from + 1) if min_cohorts is None else min_cohorts
    cols = []
    for h in range(h_from, h_to + 1):
        s = cohorts[h].copy()
        s.index = pd.DatetimeIndex(s.index) + pd.offsets.MonthEnd(h)
        cols.append(s.rename(h))
    df = pd.concat(cols, axis=1)
    return df.mean(axis=1).where(df.notna().sum(axis=1) >= need)


# ---------------------------------------------------------------------------
# Fama–MacBeth
# ---------------------------------------------------------------------------
def fama_macbeth(
    y_next: pd.DataFrame,
    regressors: Mapping[str, pd.DataFrame],
    mask: pd.DataFrame,
    sector: pd.DataFrame | None = None,
    min_obs: int = 50,
) -> pd.DataFrame:
    """月ごとの横断面 OLS（定数項 + 説明変数 + セクターダミー）の係数（保有月 index）。

    Args:
        y_next (pd.DataFrame): 月末 :math:`t` の行に月 :math:`t+1` のリターン（``ret.shift(-1)``）。
        regressors (Mapping[str, pd.DataFrame]): 名前 → 月末 × 銘柄の説明変数（欠損の銘柄は除く）。
        mask (pd.DataFrame): ユニバース。
        sector (pd.DataFrame | None): セクターコード（ダミーにする。最初のコードを基準に落とす）。
        min_obs (int): 月の最低銘柄数。

    Returns:
        pd.DataFrame: 保有月 × 説明変数の係数（セクターダミーと定数項は返さない）。

    Examples:
        >>> fama_macbeth(ret.shift(-1), {"id": blom(id12)}, mask)  # doctest: +SKIP
    """
    names = list(regressors)
    rows = {}
    for t in mask.index:
        m = mask.loc[t].fillna(False).astype(bool)
        if t not in y_next.index:
            continue
        cols = [y_next.loc[t].rename("y")] + [
            regressors[k].loc[t].rename(k) for k in names
        ]
        if sector is not None:
            cols.append(sector.loc[t].rename("__sec"))
        df = pd.concat(cols, axis=1)[
            m.reindex(y_next.columns).fillna(False).to_numpy()
        ].dropna()
        if len(df) < min_obs:
            continue
        x = [np.ones(len(df)), *[df[k].to_numpy(float) for k in names]]
        if sector is not None:
            d = pd.get_dummies(df["__sec"].astype(int), drop_first=True, dtype=float)
            x.extend(d[c].to_numpy() for c in d.columns)
        xx = np.column_stack(x)
        b, *_ = np.linalg.lstsq(xx, df["y"].to_numpy(float), rcond=None)
        rows[t] = b[1 : 1 + len(names)]
    out = pd.DataFrame.from_dict(rows, orient="index", columns=names)
    return to_holding_index(out)


def fm_table(coefs: pd.DataFrame, lags: int = 3, scale: float = 100.0) -> pd.DataFrame:
    """Fama–MacBeth の係数の時系列平均と Newey–West t 値。

    Args:
        coefs (pd.DataFrame): :func:`fama_macbeth` の戻り値。
        lags (int): ラグ数。
        scale (float): 係数の倍率（100 で %/月）。

    Returns:
        pd.DataFrame: 行 = 説明変数、列 = ``coef`` / ``t``。

    Examples:
        >>> fm_table(coefs)  # doctest: +SKIP
    """
    return pd.DataFrame(
        {
            c: {
                "coef": nw_mean(coefs[c], lags)[0] * scale,
                "t": nw_mean(coefs[c], lags)[1],
            }
            for c in coefs
        }
    ).T


# ---------------------------------------------------------------------------
# 週次
# ---------------------------------------------------------------------------
def weekly_sum(
    daily_log: pd.DataFrame, valid: pd.DataFrame, min_days: int = 3
) -> pd.DataFrame:
    """日次の対数リターンを金曜締めの週で足す（有効日が ``min_days`` 未満の週は欠損）。

    Args:
        daily_log (pd.DataFrame): 営業日 × 銘柄の対数リターン。
        valid (pd.DataFrame): 有効日の bool。
        min_days (int): 週の最低有効日数。

    Returns:
        pd.DataFrame: 週末（金曜）× 銘柄。

    Examples:
        >>> weekly_sum(dn["daily"]["lid"], dn["daily"]["valid"])  # doctest: +SKIP
    """
    v = valid.reindex_like(daily_log).fillna(False)
    x = daily_log.where(v)
    key = daily_log.index.to_period("W-FRI").to_timestamp(how="end").normalize()
    s = x.groupby(key).sum(min_count=1)
    c = v.groupby(key).sum()
    return s.where(c >= min_days)


def weekly_event_profile(
    signal_w: pd.DataFrame,
    ret_w: pd.DataFrame,
    member_w: pd.DataFrame,
    n: int,
    horizon: int,
) -> pd.DataFrame:
    """週次シグナルで等ウェイト ``n`` 分位に分けた L/S の、形成後 ``k`` 週目のリターン（:math:`k = 1..horizon`）。

    Args:
        signal_w (pd.DataFrame): 週 × 銘柄のシグナル（週の対数リターンの和）。
        ret_w (pd.DataFrame): 週 × 銘柄の単純リターン。
        member_w (pd.DataFrame): 週 × 銘柄のユニバース（bool、形成週の時点で分かるもの）。
        n (int): 分位数。
        horizon (int): 最長の週数。

    Returns:
        pd.DataFrame: 形成週 × ``k`` の L/S リターン。

    Examples:
        >>> weekly_event_profile(wid, wret, wmem, 5, 52)  # doctest: +SKIP
    """
    lab = group_labels(signal_w, member_w, n)
    return cohort_ls(lab, ret_w, None, n, horizon)
