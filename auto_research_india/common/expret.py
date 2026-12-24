"""構造のシグナルを期待リターン（%/年）に換算する（第 5 ラウンド）。

手順は [PLAN_round5.md](../PLAN_round5.md)（結果を見る前に決めた）:

1. 露出: フラグは 0/1、連続値は中央順位パーセンタイル − 0.5 に √12 をかけた値（欠損は 0）
2. 月ごとのクロスセクション OLS（Fama–MacBeth）で、翌月の超過リターンへの係数を推定する
3. その時点までの係数の平均を縮小して、その時点で分かる期待リターンを作る

Examples:
    >>> import numpy as np, pandas as pd
    >>> idx = pd.to_datetime(["2015-01-31"])
    >>> uniform_exposure(pd.DataFrame([[1.0, 2.0, 3.0, np.nan]], index=idx)).round(3).iloc[0].tolist()
    [-1.155, 0.0, 1.155, 0.0]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from auto_research.common import config, data

from . import standalone as sa

#: その月にこれ未満の銘柄にしか立っていないフラグは、その月の説明変数から外す
MIN_FLAG_N: int = 3
#: その時点の係数の推定に要る過去の月数
MIN_PIT_MONTHS: int = 36
#: 被説明変数の丸め（頑健性の版）
WINSOR: tuple[float, float] = (0.01, 0.99)


def uniform_exposure(
    x: pd.DataFrame, valid: pd.DataFrame | None = None
) -> pd.DataFrame:
    """連続値を、各月の中央順位パーセンタイル − 0.5 に √12 をかけた露出（分散 1、欠損は 0）にする。

    Args:
        x (pd.DataFrame): スコア月 × 銘柄の値（向きをそろえたもの）。
        valid (pd.DataFrame | None): 露出を持たせる銘柄（構成銘柄）。None なら ``x`` の全列。
            ``valid`` が False の銘柄は NaN。

    Returns:
        pd.DataFrame: 露出（値のある銘柄は −√3〜√3、値の無い有効な銘柄は 0）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> e = uniform_exposure(pd.DataFrame([[3.0, 1.0, 2.0]], index=idx))
        >>> e.round(3).iloc[0].tolist()
        [1.155, -1.155, 0.0]
    """
    pct = sa._pct(x)
    out = ((pct - 0.5) * np.sqrt(12.0)).fillna(0.0)
    if valid is not None:
        out = out.reindex_like(valid).where(valid)
    return out


def flag_exposure(flag: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """フラグを 0/1 の露出にする（構成外は NaN）。

    Args:
        flag (pd.DataFrame): スコア月 × 銘柄の真偽。
        valid (pd.DataFrame): 構成銘柄。

    Returns:
        pd.DataFrame: フラグ銘柄 = 1.0、ほかの構成銘柄 = 0.0。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> f = pd.DataFrame([[True, False, True]], index=idx)
        >>> v = pd.DataFrame([[True, True, False]], index=idx)
        >>> flag_exposure(f, v).iloc[0].tolist()
        [1.0, 0.0, nan]
    """
    f = flag.reindex_like(valid).fillna(False).astype(bool)
    return f.astype(float).where(valid)


def spec_exposure(spec: sa.Spec) -> pd.DataFrame:
    """Spec から露出を作る（連続値は向きをかけ、フラグは向きをかけない）。

    Args:
        spec (sa.Spec): シグナル。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の露出（構成外は NaN）。

    Examples:
        >>> e = spec_exposure(spec)  # doctest: +SKIP
    """
    mem, _ = sa._base()
    p = sa._signed_panel(spec)
    if spec.kind == "flag":
        return flag_exposure(p, mem)
    return uniform_exposure(p, mem)


def excess_next(winsor: bool = False) -> pd.DataFrame:
    """翌月のリターン − 構成銘柄の等ウェイト平均（小数）。リターン欠損や構成外は NaN。

    Args:
        winsor (bool): 月ごとに :data:`WINSOR` の分位で丸めるか。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> y = excess_next()  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    y = nxt.where(mem)
    if winsor:
        lo = y.quantile(WINSOR[0], axis=1)
        hi = y.quantile(WINSOR[1], axis=1)
        y = y.clip(lower=lo, upper=hi, axis=0)
    return y.sub(y.mean(axis=1), axis=0)


def controls(sleeves: bool) -> dict[str, pd.DataFrame]:
    """統制の露出（規模の z 値と、必要なら sleeve_a・b・d）を返す。セクターは :func:`fm_coefs` が入れる。

    Args:
        sleeves (bool): sleeve_a・b・d を含めるか。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄の露出（構成外は NaN、欠損は 0）。

    Examples:
        >>> c = controls(False)  # doctest: +SKIP
        >>> list(c)  # doctest: +SKIP
        ['_size']
    """
    mem, _ = sa._base()
    cap = data.monthly("cap").reindex_like(mem).where(mem)
    lc = np.log(cap.where(cap > 0))
    z = lc.sub(lc.mean(axis=1), axis=0).div(lc.std(axis=1), axis=0).fillna(0.0)
    out = {"_size": z.where(mem)}
    if sleeves:
        for k, path in sa.REF_AXES.items():
            out[f"_sleeve_{k}"] = uniform_exposure(
                data.alpha(path).reindex_like(mem).where(mem), mem
            )
    return out


def fm_coefs(
    y: pd.DataFrame,
    exposures: dict[str, pd.DataFrame],
    sector: pd.DataFrame | None = None,
    min_flag_n: int = MIN_FLAG_N,
) -> pd.DataFrame:
    """月ごとのクロスセクション OLS の係数（小数 / 月）を返す。

    0/1 の列（フラグ）でその月に 1 の銘柄が ``min_flag_n`` 未満のものは、その月は外して係数を NaN にする。
    切片とセクターのダミー（最初のセクターを基準）は推定するが返さない。

    Args:
        y (pd.DataFrame): スコア月 × 銘柄の被説明変数。
        exposures (dict[str, pd.DataFrame]): 名前 → 露出（同じ形）。NaN の銘柄はその月の回帰から落とす。
        sector (pd.DataFrame | None): セクターのコード（NaN の銘柄は落とす）。None ならダミーを入れない。
        min_flag_n (int): フラグとして残すのに要る銘柄数。

    Returns:
        pd.DataFrame: スコア月 × 露出名の係数。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> idx = pd.date_range("2015-01-31", periods=3, freq="M")
        >>> x = pd.DataFrame(rng.normal(size=(3, 200)), index=idx)
        >>> yy = 0.02 * x + 0.001 * pd.DataFrame(rng.normal(size=(3, 200)), index=idx)
        >>> fm_coefs(yy, {"x": x})["x"].round(3).tolist()
        [0.02, 0.02, 0.02]
    """
    names = list(exposures)
    rows = {}
    for t in y.index:
        yt = y.loc[t]
        cols = {n: exposures[n].loc[t] for n in names if t in exposures[n].index}
        df = pd.DataFrame(cols)
        df["_y"] = yt
        if sector is not None:
            df["_sec"] = sector.loc[t] if t in sector.index else np.nan
        df = df.dropna()
        coef = dict.fromkeys(names, np.nan)
        if len(df) < sa.MIN_VALID:
            rows[t] = coef
            continue
        use = []
        for n in names:
            if n not in df:
                continue
            v = df[n].to_numpy()
            is_flag = np.isin(v, (0.0, 1.0)).all()
            if is_flag and v.sum() < min_flag_n:
                continue
            if np.nanstd(v) == 0:
                continue
            use.append(n)
        parts = [np.ones((len(df), 1)), df[use].to_numpy(dtype=float)]
        if sector is not None:
            dum = pd.get_dummies(df["_sec"], drop_first=True, dtype=float)
            parts.append(dum.to_numpy())
        xm = np.column_stack(parts)
        beta, *_ = np.linalg.lstsq(xm, df["_y"].to_numpy(dtype=float), rcond=None)
        for i, n in enumerate(use):
            coef[n] = float(beta[1 + i])
        rows[t] = coef
    return pd.DataFrame.from_dict(rows, orient="index")[names]


def summarize(coefs: pd.DataFrame, windows: bool = True) -> pd.DataFrame:
    """係数の平均（%/年）と Newey–West t、サブ期間の平均を返す。

    Args:
        coefs (pd.DataFrame): :func:`fm_coefs` の出力（小数 / 月）。
        windows (bool): サブ期間（2009–13・2014–17・2018–21）の平均も付けるか。

    Returns:
        pd.DataFrame: 行 = 露出名、列 = ``coef``（%/年）・``t``・``n_months``・サブ期間の ``coef_YYYY_YY``・``wins``
        （平均と同じ符号のサブ期間の数）。

    Examples:
        >>> idx = pd.date_range("2010-01-31", periods=60, freq="M")
        >>> c = pd.DataFrame({"x": 0.001 + 0.0001 * np.sin(np.arange(60))}, index=idx)
        >>> round(float(summarize(c, windows=False).loc["x", "coef"]), 2)
        1.2
    """
    out = {}
    for n in coefs.columns:
        s = coefs[n].dropna()
        a, t = sa.ols_alpha(s, pd.DataFrame(index=s.index))
        row: dict[str, float] = {"coef": a, "t": t, "n_months": float(len(s))}
        if windows:
            wins = 0
            for lab, (lo, hi) in config.SUB_PERIODS.items():
                w = s.loc[lo:hi]
                m = float(w.mean() * 1200) if len(w) else np.nan
                row[f"coef_{lab}"] = m
                wins += int(np.sign(m) == np.sign(a)) if np.isfinite(m) else 0
            row["wins"] = float(wins)
        out[n] = row
    return pd.DataFrame.from_dict(out, orient="index")


def pit_betas(coefs: pd.DataFrame, min_months: int = MIN_PIT_MONTHS) -> pd.DataFrame:
    """スコア月 t で使う係数（t−1 までの平均を max(0, 1 − 1/t²) で縮小したもの、小数 / 月）を返す。

    スコア月 ``s`` の係数は月 ``s+1`` のリターンで決まり、スコア月 ``t`` の時点（月 ``t`` の末）では
    ``s ≤ t−1`` のものだけが分かっている。

    Args:
        coefs (pd.DataFrame): :func:`fm_coefs` の出力。
        min_months (int): 平均に要る過去の月数（足りなければ NaN）。

    Returns:
        pd.DataFrame: スコア月 × 露出名の縮小した係数。

    Examples:
        >>> idx = pd.date_range("2010-01-31", periods=50, freq="M")
        >>> c = pd.DataFrame({"x": 0.01 + 0.001 * np.sin(np.arange(50))}, index=idx)
        >>> b = pit_betas(c, min_months=36)
        >>> bool(b["x"].iloc[:36].isna().all()), round(float(b["x"].iloc[-1]), 3)
        (True, 0.01)
    """
    out = pd.DataFrame(np.nan, index=coefs.index, columns=coefs.columns)
    for n in coefs.columns:
        s = coefs[n]
        for i, t in enumerate(coefs.index):
            past = s.iloc[:i].dropna()
            if len(past) < min_months:
                continue
            _, tt = sa.ols_alpha(past, pd.DataFrame(index=past.index))
            if not np.isfinite(tt):
                continue
            out.loc[t, n] = float(past.mean()) * max(0.0, 1.0 - 1.0 / tt**2)
    return out


def expected_return(
    betas: pd.DataFrame, exposures: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """期待リターン Σ 係数 × 露出（小数 / 月）を返す。

    係数が NaN の露出は 0 とみなす。どの係数も無い月は NaN。

    Args:
        betas (pd.DataFrame): スコア月 × 露出名の係数。
        exposures (dict[str, pd.DataFrame]): 名前 → 露出。

    Returns:
        pd.DataFrame: スコア月 × 銘柄（構成外は NaN）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> b = pd.DataFrame({"x": [0.01]}, index=idx)
        >>> e = {"x": pd.DataFrame([[1.0, 0.0, np.nan]], index=idx)}
        >>> expected_return(b, e).iloc[0].tolist()
        [0.01, 0.0, nan]
    """
    total = None
    for n, x in exposures.items():
        b = betas[n].reindex(x.index)
        term = x.mul(b.fillna(0.0), axis=0)
        total = term if total is None else total + term
    assert total is not None
    has = betas.reindex(total.index).notna().any(axis=1)
    total.loc[~has] = np.nan
    return total


def dev(panel: pd.DataFrame, start: pd.Timestamp = config.EVAL_START) -> pd.DataFrame:
    """開発期間（``start``〜``DEV_END``）に切る。

    Args:
        panel (pd.DataFrame): スコア月 × 何か。
        start (pd.Timestamp): 始まり。

    Returns:
        pd.DataFrame: 切った表。

    Examples:
        >>> idx = pd.date_range("2008-12-31", periods=3, freq="M")
        >>> len(dev(pd.DataFrame({"x": [1, 2, 3]}, index=idx)))
        2
    """
    return panel.loc[start : config.DEV_END]
