"""日中 / 夜間モメンタム（``alpha/daynight``）のファンドでの使い道を評価するための小道具。

``experiments/daynight/02_fund_use.ipynb`` から使う。Barardehi, Bogousslavsky & Muravyev (2026, RFS)
の日中（intraday）シグナルが、既存のモメンタム（``core/mom12_1``・Barra ``MOMENTUM``）と旗艦アルファ
``composite/comp_ew`` に対して上乗せの価値を持つか、税控除後のロングオンリーで残るかを調べる。

ここに置くのは、ノートブック間で共通の横断面の変換（Blom・業種内の中心化・多変量の残差化）、
Newey–West の時系列回帰（スパニング）、Fama–MacBeth、論文の「日中・夜間の再加重」スコア、
スコアの平滑化、``comp_ew`` のスリーブ ``sleeve_b`` のモメンタム部分の差し替え、分位の脚（Q5・Q1 の対 EW）の計算。
評価そのもの（分位・税シミュレーション）は ``alphaeval`` を使う。

日付の規約は ``alphaeval`` と同じ: スコアは月末 ``t``、``compute_alpha_report`` の分位リターン・超過系列は
リターン月（``t+1``）、IC と FM の係数はスコア月（``t``）で日付が付く。IS / OOS の境界をそろえるときは
:func:`by_score_month` でリターン月の系列をスコア月に付け替える。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from daynight_eval_fund import blom, fama_macbeth, reweight_score, swap_component
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.event import newey_west_t, ols_newey_west

#: IS の最終月（スコア月）。2018 年からユニバースが 249 → 622 銘柄に広がった構造変化に合わせる
IS_END = "2017-12-31"
#: OOS の開始月（スコア月）
OOS_START = "2018-01-01"
#: Newey–West のラグ（ハウスルール）
NW_LAGS = 6


def blom(values: pd.DataFrame, universe: pd.DataFrame | None = None) -> pd.DataFrame:
    """各行（月）の横断面で Blom 正規スコアに変換する（同順位は平均順位）。

    :math:`z_i = \\Phi^{-1}((\\mathrm{rank}_i - 3/8)/(n + 1/4))`。``scripts/build_blend.py`` と同じ式。

    Args:
        values (pd.DataFrame): 日付 × 銘柄の値（欠損は NaN のまま）。
        universe (pd.DataFrame | None): 指定時は非構成銘柄（NaN）を落としてから順位を付ける。

    Returns:
        pd.DataFrame: 同じ形の正規スコア。

    Examples:
        >>> df = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
        >>> blom(df).round(3).iloc[0].tolist()
        [-0.869, 0.0, 0.869]
    """
    v = values if universe is None else values.where(universe.notna())
    ranks = v.rank(axis=1, method="average")
    n = v.notna().sum(axis=1)
    u = ranks.sub(3.0 / 8.0).div(n.add(1.0 / 4.0), axis=0)
    return pd.DataFrame(
        norm.ppf(u.to_numpy(dtype=float)), index=v.index, columns=v.columns
    )


def sector_demean(values: pd.DataFrame, sector: pd.DataFrame) -> pd.DataFrame:
    """各月、セクター内の平均を引く（セクター中立化）。

    セクターが欠損の銘柄は NaN になる。

    Args:
        values (pd.DataFrame): 日付 × 銘柄の値（通常は Blom スコア）。
        sector (pd.DataFrame): 日付 × 銘柄のセクターコード（GICS 上 2 桁など）。

    Returns:
        pd.DataFrame: 同じ形の、セクター平均を引いた値。

    Examples:
        >>> v = pd.DataFrame({"a": [1.0], "b": [3.0], "c": [5.0]})
        >>> g = pd.DataFrame({"a": [10], "b": [10], "c": [20]})
        >>> sector_demean(v, g).iloc[0].tolist()
        [-1.0, 1.0, 0.0]
    """
    g = sector.reindex(index=values.index, columns=values.columns)
    x = values.where(g.notna())
    out = np.full(x.shape, np.nan)
    xv, gv = x.to_numpy(dtype=float), g.to_numpy(dtype=float)
    for i in range(x.shape[0]):
        ok = np.isfinite(xv[i]) & np.isfinite(gv[i])
        if not ok.any():
            continue
        codes = gv[i][ok]
        vals = xv[i][ok]
        res = np.empty_like(vals)
        for c in np.unique(codes):
            m = codes == c
            res[m] = vals[m] - vals[m].mean()
        out[i, ok] = res
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def row_rank_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """各月の横断面の Spearman 順位相関（両方ある銘柄のみ）。

    Args:
        a (pd.DataFrame): 日付 × 銘柄。
        b (pd.DataFrame): 日付 × 銘柄（``a`` と同じ形）。

    Returns:
        pd.Series: 日付ごとの順位相関。

    Examples:
        >>> a = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]})
        >>> float(row_rank_corr(a, -a).iloc[0])
        -1.0
    """
    m = a.notna() & b.notna()
    ra, rb = a.where(m).rank(axis=1), b.where(m).rank(axis=1)
    ra, rb = ra.sub(ra.mean(axis=1), axis=0), rb.sub(rb.mean(axis=1), axis=0)
    return (ra * rb).sum(axis=1) / np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))


def residualize(
    score: pd.DataFrame,
    controls: Sequence[pd.DataFrame],
    universe: pd.DataFrame | None = None,
    min_obs: int = 30,
) -> pd.DataFrame:
    """Blom 化したスコアを、Blom 化した制御変数（複数可）に各月 OLS で回帰した残差。

    全変数がそろう銘柄だけを使う（残差 IC の「上乗せ」部分）。

    Args:
        score (pd.DataFrame): 被説明スコア。
        controls (Sequence[pd.DataFrame]): 説明スコア（例 ``[comp_ew]``、``[mom12_1, comp_ew]``）。
        universe (pd.DataFrame | None): 指定時はユニバース内で Blom 化する。
        min_obs (int): 回帰に必要な最小銘柄数（未満の月は NaN）。

    Returns:
        pd.DataFrame: 残差（日付 × 銘柄）。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> x = pd.DataFrame(rng.normal(size=(2, 100)))
        >>> r = residualize(x, [x])
        >>> bool(r.abs().max().max() < 1e-8)
        True
    """
    zs = blom(score, universe)
    zc = [blom(c.reindex_like(score), universe) for c in controls]
    m = zs.notna()
    for z in zc:
        m &= z.notna()
    y = zs.where(m).to_numpy(dtype=float)
    xs = [z.where(m).to_numpy(dtype=float) for z in zc]
    out = np.full(y.shape, np.nan)
    for i in range(y.shape[0]):
        ok = np.isfinite(y[i])
        if ok.sum() < min_obs:
            continue
        x = np.column_stack([np.ones(ok.sum())] + [v[i][ok] for v in xs])
        b = np.linalg.lstsq(x, y[i][ok], rcond=None)[0]
        out[i, ok] = y[i][ok] - x @ b
    return pd.DataFrame(out, index=score.index, columns=score.columns)


def by_score_month(s: pd.Series) -> pd.Series:
    """リターン月で日付が付いた系列を、スコア月（1 か月前の月末）の日付に付け替える。

    Args:
        s (pd.Series): 月末の日付を持つ月次系列（リターン月）。

    Returns:
        pd.Series: 同じ値で、日付を 1 か月前の月末にした系列。

    Examples:
        >>> by_score_month(pd.Series([1.0], index=pd.to_datetime(["2018-01-31"]))).index[0].date()
        datetime.date(2017, 12, 31)
    """
    out = s.copy()
    out.index = pd.DatetimeIndex(out.index) - pd.offsets.MonthEnd(1)
    return out


def split_is_oos(
    s: pd.Series,
    eval_start: str | pd.Timestamp | None = None,
    is_end: str = IS_END,
    oos_start: str = OOS_START,
    lags: int = NW_LAGS,
) -> dict[str, float]:
    """評価期間全体・IS・OOS の平均と Newey–West t 値（スコア月で区切った系列を渡す）。

    Args:
        s (pd.Series): 月次の系列（スコア月の日付）。
        eval_start (str | pd.Timestamp | None): 評価開始（これより前を落とす）。
        is_end (str): IS の最終日。
        oos_start (str): OOS の開始日。
        lags (int): NW のラグ。

    Returns:
        dict[str, float]: ``平均`` / ``t`` / ``IS 平均`` / ``IS t`` / ``OOS 平均`` / ``OOS t``。

    Examples:
        >>> idx = pd.date_range("2016-01-31", periods=48, freq="M")
        >>> r = split_is_oos(pd.Series(np.r_[np.ones(24), -np.ones(24)], index=idx))
        >>> r["IS 平均"], r["OOS 平均"]
        (1.0, -1.0)
    """
    x = pd.Series(s).dropna()
    if eval_start is not None:
        x = x.loc[pd.Timestamp(eval_start) :]
    a, b = x.loc[:is_end], x.loc[oos_start:]
    return {
        "平均": float(x.mean()),
        "t": newey_west_t(x, lags),
        "IS 平均": float(a.mean()),
        "IS t": newey_west_t(a, lags),
        "OOS 平均": float(b.mean()),
        "OOS t": newey_west_t(b, lags),
    }


def two_sided_p(t: float | np.ndarray | pd.Series) -> float | np.ndarray | pd.Series:
    """t 値から正規近似の両側 p 値を返す。

    Args:
        t (float | np.ndarray | pd.Series): t 値。

    Returns:
        float | np.ndarray | pd.Series: 両側 p 値（入力と同じ型）。

    Examples:
        >>> round(float(two_sided_p(1.96)), 3)
        0.05
    """
    if isinstance(t, pd.Series):
        return pd.Series(2 * norm.sf(np.abs(t.to_numpy(dtype=float))), index=t.index)
    return 2 * norm.sf(np.abs(t))


def spanning(
    y: pd.Series,
    x: pd.DataFrame | pd.Series,
    lags: int = NW_LAGS,
    periods_per_year: int = 12,
) -> dict[str, float]:
    """スパニング回帰 :math:`y_t = \\alpha + \\sum_k \\beta_k x_{k,t} + \\varepsilon_t`（NW 標準誤差）。

    ``y`` が ``x`` の線形結合で説明しきれない部分（:math:`\\alpha`）が、``x`` に対する上乗せ。

    Args:
        y (pd.Series): 被説明のロングショート系列（月次、小数）。
        x (pd.DataFrame | pd.Series): 説明系列（列名が係数名になる）。
        lags (int): NW のラグ。
        periods_per_year (int): 年率換算の期間数。

    Returns:
        dict[str, float]: ``alpha (年率)`` / ``alpha t`` / 各説明変数の ``β {名前}`` と ``t {名前}`` / ``R2`` / ``N``。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> xx = pd.Series(rng.normal(size=300), name="m")
        >>> yy = 0.01 + 0.5 * xx + rng.normal(scale=0.1, size=300)
        >>> r = spanning(yy, xx)
        >>> round(r["β m"], 1), round(r["alpha (年率)"], 1)
        (0.5, 0.1)
    """
    xf = x.to_frame() if isinstance(x, pd.Series) else x
    res = ols_newey_west(y, xf, lags)
    df = pd.concat([y.rename("__y"), xf], axis=1).dropna()
    yy = df["__y"].to_numpy(dtype=float)
    xx = np.column_stack([np.ones(len(df)), df.drop(columns="__y").to_numpy(float)])
    e = yy - xx @ res["coef"].to_numpy()
    out = {
        "alpha (年率)": float(res.loc["const", "coef"]) * periods_per_year,
        "alpha t": float(res.loc["const", "t"]),
    }
    for c in xf.columns:
        out[f"β {c}"] = float(res.loc[c, "coef"])
        out[f"t {c}"] = float(res.loc[c, "t"])
    out["R2"] = float(1 - (e**2).sum() / ((yy - yy.mean()) ** 2).sum())
    out["N"] = float(len(df))
    return out


def fama_macbeth(
    y: pd.DataFrame,
    xs: Mapping[str, pd.DataFrame],
    controls: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame,
    sector: pd.DataFrame | None = None,
    eval_start: str | pd.Timestamp | None = None,
    min_obs: int = 50,
) -> pd.DataFrame:
    """月次の横断面回帰（Fama–MacBeth の 1 段目）の係数系列を返す。

    各月、``100 × y ~ 定数 + Blom(xs) + Blom(controls) + セクターダミー`` を OLS で推定する。
    ``xs`` が欠損の銘柄は落とし、``controls`` の欠損は 0（Blom の中央値）で埋める
    （``experiments/shareholdings`` と同じ規約）。係数は「Blom スコア 1 単位あたり翌月何 % か」。

    Args:
        y (pd.DataFrame): 日付 × 銘柄の翌月リターン（小数。行 ``t`` = 月 ``t+1`` のリターン）。
        xs (Mapping[str, pd.DataFrame]): 検証するスコア（必須の説明変数）。
        controls (Mapping[str, pd.DataFrame]): 制御変数。
        universe (pd.DataFrame): ユニバース（非構成銘柄は NaN）。
        sector (pd.DataFrame | None): セクターコード。指定時はセクターダミーを入れる。
        eval_start (str | pd.Timestamp | None): この月より前は推定しない。
        min_obs (int): 回帰に必要な最小銘柄数。

    Returns:
        pd.DataFrame: 日付（スコア月）× 説明変数の係数（%/月）。

    Examples:
        >>> co = fama_macbeth(fwd, {"id_12_2": s}, {"mom12_1": m}, univ, sector)  # doctest: +SKIP
        >>> split_is_oos(co["id_12_2"])  # doctest: +SKIP
    """
    u = universe.notna()
    names = [*xs, *controls]
    zx = [blom(v.reindex_like(universe), universe).to_numpy() for v in xs.values()]
    zc = [
        blom(v.reindex_like(universe), universe).fillna(0.0).to_numpy()
        for v in controls.values()
    ]
    yy = y.reindex(index=universe.index, columns=universe.columns).to_numpy() * 100
    g = None if sector is None else sector.reindex_like(universe).to_numpy(dtype=float)
    uu = u.to_numpy()
    start = None if eval_start is None else pd.Timestamp(eval_start)
    out: dict[pd.Timestamp, np.ndarray] = {}
    for i, d in enumerate(universe.index):
        if start is not None and d < start:
            continue
        m = uu[i] & np.isfinite(yy[i])
        for z in zx:
            m &= np.isfinite(z[i])
        if g is not None:
            m &= np.isfinite(g[i])
        if m.sum() < min_obs:
            continue
        cols = [np.ones(m.sum())] + [z[i][m] for z in zx] + [z[i][m] for z in zc]
        if g is not None:
            gi = g[i][m]
            for v in np.unique(gi)[1:]:
                cols.append((gi == v).astype(float))
        x = np.column_stack(cols)
        b = np.linalg.lstsq(x, yy[i][m], rcond=None)[0]
        out[d] = b[1 : 1 + len(names)]
    return pd.DataFrame(out, index=names).T


def reweight_score(
    intraday: pd.DataFrame,
    overnight: pd.DataFrame,
    w: float,
    how: str = "raw",
    universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """論文の含意する「日中を重く、夜間を軽く」した再加重モメンタム :math:`\\ell^{id} + w\\,\\ell^{on}`。

    ``how="raw"`` は対数リターンの和そのもの（``w = 1`` で 24 時間の ``r`` と厳密に一致、``w = 0`` で日中のみ）。
    ``how="blom"`` は各成分を先に Blom 化してから足す（外れ値に頑健だが ``w = 1`` は ``r`` と一致しない）。
    どちらも最後に Blom 化して返す。

    Args:
        intraday (pd.DataFrame): 形成期間の日中対数リターンの和（例 ``id_12_2``）。
        overnight (pd.DataFrame): 同じ期間の夜間対数リターンの和（例 ``on_12_2``）。
        w (float): 夜間の重み。
        how (str): ``"raw"`` または ``"blom"``。
        universe (pd.DataFrame | None): 指定時はユニバース内で Blom 化する。

    Returns:
        pd.DataFrame: Blom 化した再加重スコア。

    Examples:
        >>> i = pd.DataFrame({"a": [0.3], "b": [0.1], "c": [-0.2]})
        >>> o = pd.DataFrame({"a": [-0.5], "b": [0.0], "c": [0.4]})
        >>> reweight_score(i, o, 0.0).round(3).iloc[0].tolist()
        [0.869, 0.0, -0.869]
        >>> reweight_score(i, o, 1.0).round(3).iloc[0].tolist()   # r = id + on = (-0.2, 0.1, 0.2)
        [-0.869, 0.0, 0.869]
    """
    o = overnight.reindex_like(intraday)
    if how == "raw":
        mixed = intraday + w * o
    elif how == "blom":
        mixed = blom(intraday, universe) + w * blom(o, universe)
    else:
        raise ValueError("how は 'raw' または 'blom' を指定してください")
    return blom(mixed, universe)


def smooth_score(
    score: pd.DataFrame, months: int, universe: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Blom スコアの直近 ``months`` か月の平均を再 Blom 化する（低回転率の実装）。

    各月のスコアをその月のユニバースで Blom 化してから、銘柄ごとに過去 ``months`` か月（当月を含む）の
    単純平均を取る。過去の月に欠損があれば、ある月だけで平均する。結果は当月のユニバースに絞る。

    Args:
        score (pd.DataFrame): 日付 × 銘柄のスコア。
        months (int): 平均する月数（1 なら Blom 化のみ）。
        universe (pd.DataFrame | None): ユニバース。

    Returns:
        pd.DataFrame: 平滑化した Blom スコア。

    Examples:
        >>> s = pd.DataFrame({"a": [1.0, 3.0], "b": [2.0, 2.0], "c": [3.0, 1.0]})
        >>> smooth_score(s, 2).round(3).iloc[1].tolist()   # 2 か月平均で全員同順位
        [0.0, 0.0, 0.0]
    """
    z = blom(score, universe)
    avg = z.rolling(months, min_periods=1).mean()
    if universe is not None:
        avg = avg.where(universe.reindex_like(avg).notna())
    return blom(avg.where(z.notna()), universe)


def swap_component(
    sleeve: pd.DataFrame,
    old: pd.DataFrame,
    new: pd.DataFrame,
    universe: pd.DataFrame,
    sector: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """スリーブの中の ``old`` に相当する成分を ``new`` に差し替えた近似スリーブを作る。

    各月、:math:`z_{sl} = \\beta_t\\, \\tilde z_{old} + e`（:math:`\\tilde z` はセクター内で中心化した Blom スコア）を
    OLS で推定し、:math:`e + \\beta_t\\, \\tilde z_{new}` を再 Blom 化する。``sleeve_b``（モメンタム + CGO）の
    構成式は手元に無いので、``old = mom12_1`` に投影した部分を ``new = id_12_2`` に置き換える近似である。
    ``new`` が欠損の銘柄は ``old`` の成分を残す。

    Args:
        sleeve (pd.DataFrame): 元のスリーブ（日付 × 銘柄）。
        old (pd.DataFrame): 置き換える成分（例 ``core/mom12_1``）。
        new (pd.DataFrame): 新しい成分（例 ``daynight/id_12_2``）。
        universe (pd.DataFrame): ユニバース。
        sector (pd.DataFrame | None): 指定時はセクター内で中心化した成分を使う。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 差し替え後のスリーブ（Blom）と、月次の :math:`\\beta_t`。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> u = pd.DataFrame(1.0, index=range(2), columns=range(200))
        >>> m = pd.DataFrame(rng.normal(size=(2, 200)))
        >>> sl, beta = swap_component(m, m, m, u)   # 同じものに置き換えると元に戻る
        >>> bool((sl - blom(m, u)).abs().max().max() < 1e-8)
        True
    """
    zs = blom(sleeve, universe)
    zo = blom(old.reindex_like(universe), universe)
    zn = blom(new.reindex_like(universe), universe)
    if sector is not None:
        zo, zn = sector_demean(zo, sector), sector_demean(zn, sector)
    zs = zs.reindex_like(universe)
    ys, xo, xn = zs.to_numpy(float), zo.to_numpy(float), zn.to_numpy(float)
    out = np.full(ys.shape, np.nan)
    betas = {}
    for i, d in enumerate(universe.index):
        ok = np.isfinite(ys[i]) & np.isfinite(xo[i])
        if ok.sum() < 30:
            out[i] = ys[i]
            continue
        x = np.column_stack([np.ones(ok.sum()), xo[i][ok]])
        b = np.linalg.lstsq(x, ys[i][ok], rcond=None)[0]
        betas[d] = b[1]
        repl = np.where(np.isfinite(xn[i][ok]), xn[i][ok], xo[i][ok])
        row = ys[i].copy()
        row[ok] = ys[i][ok] - b[1] * xo[i][ok] + b[1] * repl
        out[i] = row
    swapped = pd.DataFrame(out, index=universe.index, columns=universe.columns)
    return blom(swapped, universe), pd.Series(betas, name="beta")


def composite_from_sleeves(
    sleeves: Sequence[pd.DataFrame], universe: pd.DataFrame
) -> pd.DataFrame:
    """スリーブの Blom スコアの平均（ある分だけ）を再 Blom 化した複合スコア（``comp_ew`` の作り方）。

    ``composite/comp_ew`` は ``sleeve_a``・``sleeve_b``・``sleeve_d`` からこの式で機械精度まで再現できる
    （最大差 4e-16）。

    Args:
        sleeves (Sequence[pd.DataFrame]): スリーブ（日付 × 銘柄）。
        universe (pd.DataFrame): ユニバース。

    Returns:
        pd.DataFrame: 複合スコア（Blom）。

    Examples:
        >>> a = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0]})
        >>> u = a * 0 + 1
        >>> composite_from_sleeves([a, a], u).round(3).iloc[0].tolist()
        [-0.869, 0.0, 0.869]
    """
    zs = [blom(s.reindex_like(universe), universe) for s in sleeves]
    num = sum(z.fillna(0.0) for z in zs)
    den = sum(z.notna().astype(float) for z in zs)
    mean = num / den.where(den > 0)
    return blom(mean, universe)


def legs_vs_ew(quantile_returns: pd.DataFrame, top: str, bottom: str) -> pd.DataFrame:
    """分位別リターンから、最上位・最下位の「ユニバース等ウェイト平均」に対する超過を返す。

    ロングオンリーで取れるのは ``top − EW``（Q5 の選択力）だけ。``EW − bottom`` は空売りが要る側。
    EW は分位リターンの単純平均（分位がほぼ同数なのでユニバース等ウェイトの近似）。

    Args:
        quantile_returns (pd.DataFrame): ``Q1..Qn``（と ``spread``）列の月次リターン。
        top (str): 最上位分位のラベル（例 ``"Q5"``）。
        bottom (str): 最下位分位のラベル（例 ``"Q1"``）。

    Returns:
        pd.DataFrame: 列 ``top−EW`` / ``EW−bottom`` / ``EW``（リターン月の日付）。

    Examples:
        >>> q = pd.DataFrame({"Q1": [0.0], "Q2": [0.01], "Q3": [0.02], "spread": [0.02]})
        >>> legs_vs_ew(q, "Q3", "Q1").round(3).iloc[0].tolist()
        [0.01, 0.01, 0.01]
    """
    q = quantile_returns.drop(columns="spread", errors="ignore")
    ew = q.mean(axis=1)
    return pd.DataFrame(
        {"top−EW": q[top] - ew, "EW−bottom": ew - q[bottom], "EW": ew},
        index=q.index,
    )


def ic_decay(
    score: pd.DataFrame,
    fwd: pd.DataFrame,
    universe: pd.DataFrame,
    horizons: Sequence[int],
    eval_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """スコア（月末 ``t``）と ``t+k`` 月の単月リターンの順位 IC の平均と NW t 値。

    Args:
        score (pd.DataFrame): 日付 × 銘柄のスコア。
        fwd (pd.DataFrame): 1 か月先リターン（行 ``t`` = 月 ``t+1`` のリターン）。
        universe (pd.DataFrame): ユニバース（月 ``t`` の構成銘柄で評価）。
        horizons (Sequence[int]): ``k`` のリスト。
        eval_start (str | pd.Timestamp | None): 評価開始（スコア月）。

    Returns:
        pd.DataFrame: 行 = ``k``、列 = ``IC`` / ``t``。

    Examples:
        >>> ic_decay(s, fwd, univ, range(1, 13), "2009-01-31")  # doctest: +SKIP
    """
    from alphaeval.ic import information_coefficient

    rows = {}
    for k in horizons:
        y = fwd.shift(-(k - 1))
        ic = information_coefficient(score, y, universe)
        if eval_start is not None:
            ic = ic.loc[pd.Timestamp(eval_start) :]
        rows[k] = {"IC": float(ic.mean()), "t": newey_west_t(ic, NW_LAGS)}
    return pd.DataFrame(rows).T
