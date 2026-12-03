r"""日中 / 夜間シグナルの変種（低出来高日モメンタム、FIP、インド固有の頑健性、執行時点）の評価用ヘルパー。

``experiments/daynight/03_variants.ipynb`` から使う。データの読み込みは ``build_daynight.load_panels``
（``data/daynight``）と ``alphaeval.InputStore`` に任せ、ここでは横断面の統計量・窓の集計・売買の流れなど、
ノートブックで何度も使う小さな関数だけを置く。

記号（月末 :math:`t`、銘柄 :math:`i`、営業日 :math:`d`）:

- 日次の対数リターン :math:`\ell^r_d = \ell^{id}_d + \ell^{on}_d`（``build_daynight.decompose_daily``）。
- 情報の離散度（Da, Gurun & Warachka 2014 "Frog in the Pan"）:
  :math:`ID_{i,t} = \mathrm{sgn}(PRET_{i,t}) \cdot (\%neg_{i,t} - \%pos_{i,t})`。:math:`PRET` は形成期間の累積
  リターン、:math:`\%pos` / :math:`\%neg` は形成期間の有効日のうち上昇 / 下落した日の割合。小さいほど
  「連続的な」情報（小さな値動きの積み重ね）。
- 日中の前半 / 後半の代理: 日次の VWAP :math:`V_d` で日中を
  :math:`\ell^{id}_d = \log(V_d / O_d) + \log(C_d / V_d)` に分ける（同じ日の比なので分割調整は不要）。
  NSE の終値は最後の 30 分の VWAP なので、後半 :math:`\log(C_d / V_d)` は「1 日の平均値 → 引けの 30 分の平均値」。

t 値はすべて Newey–West（Bartlett、既定ラグ 6）。IS は 2017 年まで、OOS は 2018 年から。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.event import newey_west_t

IS_END = "2017-12-31"
OOS_START = "2018-01-01"
NW_LAGS = 6


# ---------------------------------------------------------------------------
# 統計の小道具
# ---------------------------------------------------------------------------


def p_from_t(t: float) -> float:
    """t 値から両側 p 値（標準正規近似）を返す。

    Args:
        t (float): t 値（NaN 可）。

    Returns:
        float: 両側 p 値（``t`` が NaN なら NaN）。

    Examples:
        >>> round(p_from_t(1.96), 3)
        0.05
        >>> np.isnan(p_from_t(float("nan")))
        True
    """
    if t is None or not np.isfinite(t):
        return float("nan")
    return float(2 * norm.sf(abs(t)))


def is_oos_stats(
    x: pd.Series,
    start: str | pd.Timestamp | None = None,
    is_end: str = IS_END,
    oos_start: str = OOS_START,
    lags: int = NW_LAGS,
) -> dict[str, float]:
    """月次系列の平均と NW t 値を全期間・IS・OOS で返す。

    Args:
        x (pd.Series): 月末の日付を持つ月次系列。
        start (str | pd.Timestamp | None): 評価の開始日（``None`` なら全期間）。
        is_end (str): IS の最終日。
        oos_start (str): OOS の開始日。
        lags (int): NW のラグ数。

    Returns:
        dict[str, float]: ``平均`` / ``t`` / ``p`` / ``IS 平均`` / ``IS t`` / ``OOS 平均`` / ``OOS t``。

    Examples:
        >>> idx = pd.date_range("2016-01-31", periods=48, freq="M")
        >>> s = pd.Series(np.r_[np.ones(24), np.ones(24) * 3.0], index=idx) + np.tile([0.5, -0.5], 24)
        >>> r = is_oos_stats(s)
        >>> round(r["IS 平均"], 1), round(r["OOS 平均"], 1)
        (1.0, 3.0)
    """
    s = pd.Series(x).dropna()
    if start is not None:
        s = s.loc[pd.Timestamp(start) :]
    a, b = s.loc[:is_end], s.loc[oos_start:]
    t = newey_west_t(s, lags)
    return {
        "平均": float(s.mean()) if len(s) else np.nan,
        "t": t,
        "p": p_from_t(t),
        "IS 平均": float(a.mean()) if len(a) else np.nan,
        "IS t": newey_west_t(a, lags),
        "OOS 平均": float(b.mean()) if len(b) else np.nan,
        "OOS t": newey_west_t(b, lags),
    }


def row_rank_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """各行（月）の横断面の順位相関（両方ある銘柄のみ）。

    Args:
        a (pd.DataFrame): 日付 × 銘柄。
        b (pd.DataFrame): 日付 × 銘柄（``a`` と同じ形にそろえて使う）。

    Returns:
        pd.Series: 日付ごとの Spearman 相関。

    Examples:
        >>> x = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]})
        >>> float(row_rank_corr(x, -x).iloc[0])
        -1.0
    """
    b = b.reindex_like(a)
    m = a.notna() & b.notna()
    ra, rb = a.where(m).rank(axis=1), b.where(m).rank(axis=1)
    ra, rb = ra.sub(ra.mean(axis=1), axis=0), rb.sub(rb.mean(axis=1), axis=0)
    return (ra * rb).sum(axis=1) / np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))


def pct_rank(x: pd.DataFrame) -> pd.DataFrame:
    """各行の中央順位パーセンタイル :math:`(\\mathrm{rank} - 0.5) / N`（欠損は NaN）。

    Args:
        x (pd.DataFrame): 日付 × 銘柄。

    Returns:
        pd.DataFrame: 0〜1 のパーセンタイル。

    Examples:
        >>> pct_rank(pd.DataFrame({"A": [1.0], "B": [2.0]})).iloc[0].tolist()
        [0.25, 0.75]
    """
    return x.rank(axis=1).sub(0.5).div(x.notna().sum(axis=1), axis=0)


# ---------------------------------------------------------------------------
# 分位・回帰
# ---------------------------------------------------------------------------


def quantile_spreads(
    score: pd.DataFrame,
    fwd: pd.DataFrame,
    mask: pd.DataFrame | None = None,
    n_q: int = 5,
    min_n: int = 30,
) -> pd.DataFrame:
    """等ウェイトの分位リターン、``Q{n}−Q1``、``Q{n}−EW``（ロングオンリーの代理）を月ごとに返す。

    分位は「スコアと翌月リターンの両方がある、``mask`` 内の銘柄」で、中央順位パーセンタイルから付ける
    （上位 :math:`p \\ge 1 - 1/n`、下位 :math:`p < 1/n`）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほど良い）。
        fwd (pd.DataFrame): 同じ行の翌月リターン（:func:`alphaeval.forward_returns`）。
        mask (pd.DataFrame | None): 対象銘柄（非 NaN かつ False でない値）。``None`` なら全銘柄。
        n_q (int): 分位数。
        min_n (int): 最低銘柄数（未満の月は NaN）。

    Returns:
        pd.DataFrame: 列 ``Q1..Q{n}``、``top_bottom``、``top_ew``（月次の小数リターン）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=1, freq="M")
        >>> s = pd.DataFrame([np.arange(10.0)], index=idx)
        >>> q = quantile_spreads(s, s / 100, n_q=5, min_n=5)
        >>> round(float(q["top_bottom"].iloc[0]), 3)
        0.08
    """
    f = fwd.reindex_like(score)
    valid = score.notna() & f.notna()
    if mask is not None:
        m = mask.reindex_like(score)
        valid &= m.notna() & m.ne(False)
    s = score.where(valid)
    p = pct_rank(s)
    out = {}
    for q in range(1, n_q + 1):
        lo, hi = (q - 1) / n_q, q / n_q
        sel = (p >= lo) & (p < hi) if q < n_q else p >= lo
        out[f"Q{q}"] = f.where(sel).mean(axis=1)
    df = pd.DataFrame(out)
    df["top_bottom"] = df[f"Q{n_q}"] - df["Q1"]
    df["top_ew"] = df[f"Q{n_q}"] - f.where(valid).mean(axis=1)
    return df.where(valid.sum(axis=1) >= min_n, axis=0)


def _group_demean(a: np.ndarray, g: np.ndarray) -> np.ndarray:
    """1 次元の ``g`` のグループ内で ``a``（行 = 銘柄、列 = 変数）を平均 0 にする。"""
    codes, inv = np.unique(g, return_inverse=True)
    sums = np.zeros((len(codes), a.shape[1]))
    np.add.at(sums, inv, a)
    cnt = np.bincount(inv, minlength=len(codes)).astype(float)
    return a - (sums / cnt[:, None])[inv]


def fama_macbeth(
    y: pd.DataFrame,
    regressors: Mapping[str, pd.DataFrame],
    mask: pd.DataFrame | None = None,
    groups: pd.DataFrame | None = None,
    min_n: int = 50,
) -> pd.DataFrame:
    """月ごとの横断面 OLS（Fama–MacBeth の 1 段目）の係数を返す。

    ``groups``（例 GICS セクター）を渡すと、``y`` と説明変数をグループ内で平均 0 にしてから回帰する
    （グループのダミーを入れた回帰と同じ係数。Frisch–Waugh–Lovell）。渡さないときは切片を入れる。
    説明変数は事前に Blom 化・標準化しておく（係数 = 1 標準偏差あたりの翌月リターン）。

    Args:
        y (pd.DataFrame): 月末 × 銘柄の被説明変数（翌月リターンなど）。
        regressors (Mapping[str, pd.DataFrame]): 名前 → 月末 × 銘柄の説明変数。
        mask (pd.DataFrame | None): 対象銘柄（非 NaN = 対象）。
        groups (pd.DataFrame | None): 月末 × 銘柄のグループラベル（数値）。
        min_n (int): 回帰に必要な最低銘柄数。

    Returns:
        pd.DataFrame: 行 = 月末、列 = 説明変数の係数（欠けた月は NaN）。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> idx = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> x = pd.DataFrame(rng.normal(size=(3, 200)), index=idx)
        >>> yy = 0.5 * x + 0.01 * rng.normal(size=(3, 200))
        >>> fama_macbeth(yy, {"x": x}).round(2)["x"].tolist()
        [0.5, 0.5, 0.5]
    """
    names = list(regressors)
    Y = y.to_numpy(float)
    X = np.stack([regressors[n].reindex_like(y).to_numpy(float) for n in names], axis=2)
    M = (
        np.ones_like(Y, dtype=bool)
        if mask is None
        else mask.reindex_like(y).notna().to_numpy()
    )
    G = None if groups is None else groups.reindex_like(y).to_numpy(float)
    out = np.full((len(y), len(names)), np.nan)
    for t in range(len(y)):
        ok = M[t] & np.isfinite(Y[t]) & np.isfinite(X[t]).all(axis=1)
        if G is not None:
            ok &= np.isfinite(G[t])
        if ok.sum() < min_n:
            continue
        xt, yt = X[t][ok], Y[t][ok][:, None]
        if G is not None:
            g = G[t][ok]
            xt, yt = _group_demean(xt, g), _group_demean(yt, g)
            a = xt
        else:
            a = np.column_stack([np.ones(ok.sum()), xt])
        b = np.linalg.lstsq(a, yt[:, 0], rcond=None)[0]
        out[t] = b if G is not None else b[1:]
    return pd.DataFrame(out, index=y.index, columns=names)


def zscore_rows(x: pd.DataFrame) -> pd.DataFrame:
    """各行を平均 0・標準偏差 1 に標準化する。

    Args:
        x (pd.DataFrame): 日付 × 銘柄。

    Returns:
        pd.DataFrame: 標準化した値。

    Examples:
        >>> zscore_rows(pd.DataFrame({"A": [1.0], "B": [3.0]})).round(3).iloc[0].tolist()
        [-0.707, 0.707]
    """
    return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)


# ---------------------------------------------------------------------------
# 日次 → 月次の集計と窓
# ---------------------------------------------------------------------------


def monthly_masked_sum(
    x: pd.DataFrame, mask: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """日次の値を ``mask`` の日だけ暦月で足し、和と日数を返す。

    Args:
        x (pd.DataFrame): 営業日 × 銘柄の値。
        mask (pd.DataFrame): 同じ形の bool（集計に含める日）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 月末 × 銘柄の和（値が無い月は 0）と日数。

    Examples:
        >>> idx = pd.bdate_range("2020-01-30", periods=3)
        >>> x = pd.DataFrame({"A": [1.0, 2.0, 4.0]}, index=idx)
        >>> s, n = monthly_masked_sum(x, x > 1)
        >>> s["A"].tolist(), n["A"].tolist()
        ([2.0, 4.0], [1.0, 1.0])
    """
    m = mask.reindex_like(x).fillna(False).astype(bool) & x.notna()
    s = x.where(m).fillna(0.0).resample("M").sum()
    n = m.astype(float).resample("M").sum()
    return s, n


def window_signal(
    msum: pd.DataFrame,
    mcount: pd.DataFrame,
    mdays: pd.Series,
    skip: int,
    length: int,
    min_frac: float = 0.5,
) -> pd.DataFrame:
    """月次の和を月 :math:`t-skip-length+1..t-skip` で足し、日数が足りない銘柄を欠損にする。

    ``build_daynight.build_signals`` と同じ規則（窓の有効日 ≥ 窓の市場営業日 × ``min_frac``）。

    Args:
        msum (pd.DataFrame): 月末 × 銘柄の月次の和。
        mcount (pd.DataFrame): 同じ形の日数。
        mdays (pd.Series): 月末 → 市場の営業日数。
        skip (int): 飛ばす直近の月数。
        length (int): 窓の月数。
        min_frac (float): 必要な日数の割合。

    Returns:
        pd.DataFrame: 窓の和（条件を満たさない銘柄は NaN）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=3, freq="M")
        >>> s = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=idx)
        >>> n = pd.DataFrame({"A": [20.0, 20.0, 5.0]}, index=idx)
        >>> d = pd.Series(20.0, index=idx)
        >>> window_signal(s, n, d, 0, 2)["A"].tolist()
        [nan, 3.0, 5.0]
    """
    ws = msum.shift(skip).rolling(length, min_periods=length).sum()
    wn = mcount.shift(skip).rolling(length, min_periods=length).sum()
    need = (
        mdays.reindex(msum.index).shift(skip).rolling(length, min_periods=length).sum()
    )
    return ws.where(wn.ge(need * min_frac, axis=0))


def information_discreteness(
    pret: pd.DataFrame, npos: pd.DataFrame, nneg: pd.DataFrame, nobs: pd.DataFrame
) -> pd.DataFrame:
    """情報の離散度 :math:`ID = \\mathrm{sgn}(PRET) (\\%neg - \\%pos)`（Da, Gurun & Warachka 2014）。

    Args:
        pret (pd.DataFrame): 形成期間の累積リターン（符号だけ使う）。
        npos (pd.DataFrame): 形成期間の上昇日数。
        nneg (pd.DataFrame): 形成期間の下落日数。
        nobs (pd.DataFrame): 形成期間の有効日数。

    Returns:
        pd.DataFrame: ID（−1〜1。小さいほど連続的な情報。``pret`` が欠損なら NaN）。

    Examples:
        >>> one = pd.DataFrame({"A": [0.3], "B": [-0.3]})
        >>> information_discreteness(one, one * 0 + 60, one * 0 + 40, one * 0 + 100).iloc[0].tolist()
        [-0.2, 0.2]
    """
    frac = (nneg - npos) / nobs.where(nobs > 0)
    return (np.sign(pret) * frac).where(pret.notna())


def vwap_split(
    unadj_open: pd.DataFrame,
    unadj_close: pd.DataFrame,
    unadj_vwap: pd.DataFrame,
    unadj_high: pd.DataFrame,
    unadj_low: pd.DataFrame,
    valid: pd.DataFrame,
    tol: float = 1e-4,
) -> dict[str, pd.DataFrame]:
    """日中 :math:`\\log(C/O)` を VWAP で前半 :math:`\\log(V/O)` と後半 :math:`\\log(C/V)` に分ける。

    同じ日の比なので非調整価格のままでよい（分割調整は打ち消し合う）。VWAP が無い日、
    VWAP が ``[low, high]`` の外の日、``valid`` でない日は NaN。

    Args:
        unadj_open (pd.DataFrame): 非調整の始値。
        unadj_close (pd.DataFrame): 非調整の終値。
        unadj_vwap (pd.DataFrame): 非調整の日次 VWAP。
        unadj_high (pd.DataFrame): 非調整の高値。
        unadj_low (pd.DataFrame): 非調整の安値。
        valid (pd.DataFrame): ``build_daynight`` の有効日（bool）。
        tol (float): 値域の確認の相対許容幅。

    Returns:
        dict[str, pd.DataFrame]: ``early``（:math:`\\log(V/O)`）、``late``（:math:`\\log(C/V)`）、
        ``ok``（両方ある日、bool）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=1)
        >>> f = lambda v: pd.DataFrame({"A": [v]}, index=idx)
        >>> d = vwap_split(f(100.0), f(110.0), f(104.0), f(111.0), f(99.0), f(True))
        >>> round(float(d["early"].iloc[0, 0] + d["late"].iloc[0, 0]), 6) == round(np.log(1.1), 6)
        True
    """
    o, c, v = unadj_open, unadj_close, unadj_vwap
    inside = (v >= unadj_low * (1 - tol)) & (v <= unadj_high * (1 + tol))
    ok = valid.reindex_like(v).fillna(False).astype(bool) & inside & (o > 0) & (c > 0)
    ok &= v > 0
    early = np.log(v / o).where(ok)
    late = np.log(c / v).where(ok)
    return {"early": early, "late": late, "ok": ok}


# ---------------------------------------------------------------------------
# 執行の時点
# ---------------------------------------------------------------------------


def post_month_sum(
    daily: pd.DataFrame, month_ends: pd.DatetimeIndex, first: int = 1, n_days: int = 1
) -> pd.DataFrame:
    """各月末 :math:`t` の後の営業日 ``first``〜``first + n_days - 1`` の日次値の和（月末 :math:`t` の行）。

    「月末 :math:`t` の後の 1 営業日目」は、日付が :math:`t` の暦月末より後の最初の営業日。
    値が 1 日も無い銘柄は NaN。

    Args:
        daily (pd.DataFrame): 営業日 × 銘柄の日次値（例 ``lon``）。
        month_ends (pd.DatetimeIndex): 月末の日付（暦月末）。
        first (int): 何営業日目から足すか（1 = 翌営業日）。
        n_days (int): 足す日数。

    Returns:
        pd.DataFrame: 月末 × 銘柄の和。

    Examples:
        >>> idx = pd.bdate_range("2020-01-29", periods=5)  # 1/29, 1/30, 1/31, 2/3, 2/4
        >>> x = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
        >>> post_month_sum(x, pd.DatetimeIndex(["2020-01-31"]), 1, 2)["A"].tolist()
        [9.0]
    """
    days = daily.index
    arr = daily.to_numpy(float)
    out = np.full((len(month_ends), daily.shape[1]), np.nan)
    for i, t in enumerate(month_ends):
        pos = days.searchsorted(pd.Timestamp(t), side="right") + first - 1
        blk = arr[pos : pos + n_days]
        if len(blk) == n_days:
            s = np.nansum(blk, axis=0)
            s[np.isnan(blk).all(axis=0)] = np.nan
            out[i] = s
    return pd.DataFrame(out, index=month_ends, columns=daily.columns)


def trade_flows(member: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """月末ごとの保有（bool）から新規買い（入った銘柄）と売却（出た銘柄）を返す。

    Args:
        member (pd.DataFrame): 月末 × 銘柄の保有（True = 保有）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 月末 :math:`t` に買う銘柄と売る銘柄（bool。先頭月は False）。

    Examples:
        >>> m = pd.DataFrame({"A": [True, False], "B": [False, True]})
        >>> b, s = trade_flows(m)
        >>> b.iloc[1].tolist(), s.iloc[1].tolist()
        ([False, True], [True, False])
    """
    cur = member.fillna(False).astype(bool)
    prev = cur.shift(1, fill_value=False).astype(bool)
    buys = cur & ~prev
    sells = prev & ~cur
    buys.iloc[0] = False
    sells.iloc[0] = False
    return buys, sells


# ---------------------------------------------------------------------------
# 多重比較
# ---------------------------------------------------------------------------


def bh_by_family(
    table: pd.DataFrame, p_col: str = "p", family_col: str = "family"
) -> pd.Series:
    """``family_col`` ごとに Benjamini–Hochberg の q 値を付ける。

    Args:
        table (pd.DataFrame): p 値と族の列を持つ表。
        p_col (str): p 値の列名。
        family_col (str): 族の列名。

    Returns:
        pd.Series: ``table`` と同じ index の q 値。

    Examples:
        >>> t = pd.DataFrame({"p": [0.01, 0.04, 0.03], "family": ["a", "a", "b"]})
        >>> bh_by_family(t).round(3).tolist()
        [0.02, 0.04, 0.03]
    """
    from alphaeval.event import bh_adjust

    q = pd.Series(np.nan, index=table.index)
    for _, idx in table.groupby(family_col).groups.items():
        q.loc[idx] = bh_adjust(table.loc[idx, p_col])
    return q


def stack_results(rows: Sequence[dict[str, object]]) -> pd.DataFrame:
    """結果の辞書のリストを表にする（列の順序は最初の行に合わせる）。

    Args:
        rows (Sequence[dict[str, object]]): 1 行 1 辞書。

    Returns:
        pd.DataFrame: 表。

    Examples:
        >>> stack_results([{"a": 1, "b": 2}, {"b": 3, "a": 4}]).columns.tolist()
        ['a', 'b']
    """
    return pd.DataFrame(list(rows))
