"""決算シーズン（newsy 月）による市場・業種リターンの予測（Guo 2025, RFS）をインドで検証する小道具。

``experiments/newsy/01_newsy_months.ipynb`` から使う。論文は、決算発表が始まる四半期の最初の月（newsy 月）の
市場リターンが、将来の newsy 月のリターンを負に、それ以外の月（non-newsy 月）のリターンを正に予測することを示した。
インドでは四半期決算の開示期限が期末 + 45 日（3 月期は 60 日、SEBI LODR 33 条）なので、発表は四半期の第 1・2 月に
集中する。論文の海外サンプル（Appendix C）と同じく、newsy の「月」を **第 1 + 第 2 月の 2 か月のブロック** として
扱えるよう、newsy の位置（四半期内の何か月目か）を引数で受ける。

用語:

- 四半期内の位置: 1 = 1・4・7・10 月、2 = 2・5・8・11 月、3 = 3・6・9・12 月。
- newsy ブロック: 各四半期で newsy の位置に当たる月をまとめたもの。ブロックのリターンは月次リターンの複利。
  ブロックの日付は、ブロックの最後の月末。
- ``lag j`` のブロック: 月 ``t`` より **厳密に前に終わった** ブロックのうち、``j`` 番目に新しいもの（論文の
  ``mkt_{nm(t,j)}``）。第 1 + 2 月の定義では、``t`` が第 2 月のとき、同じ四半期の第 1 月は未完のブロックなので使わない。

日付の規約は ``alphaeval`` と同じ（月末の ``DatetimeIndex``、行 ``t`` は ``t`` で終わる月のリターン）。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from newsy_eval import is_newsy, lagged_blocks, newsy_regression
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import pandas as pd

from alphaeval.event import ols_newey_west

#: 主の定義（事前に決めた）: 四半期の第 1・2 月が newsy。インドの開示期限と論文の海外サンプルに合わせる
MAIN_POSITIONS: tuple[int, ...] = (1, 2)
#: 比べる定義。第 1 月だけ（米国式）、第 2 月だけ（発表の山）と、ずらした 2 か月ブロック（プラセボ）
DEFINITIONS: dict[str, tuple[int, ...]] = {
    "m12": (1, 2),
    "m1": (1,),
    "m2": (2,),
    "m23": (2, 3),
    "m31": (3, 1),
    "m3": (3,),
}


def quarter_position(dates: pd.DatetimeIndex | Sequence) -> np.ndarray:
    """各日付の四半期内の位置（1〜3）を返す。

    Args:
        dates (pd.DatetimeIndex | Sequence): 日付。

    Returns:
        np.ndarray: 1 = 1・4・7・10 月、2 = 2・5・8・11 月、3 = 3・6・9・12 月。

    Examples:
        >>> quarter_position(pd.to_datetime(["2020-01-31", "2020-05-31", "2020-12-31"])).tolist()
        [1, 2, 3]
    """
    idx = pd.DatetimeIndex(dates)
    return ((idx.month.to_numpy() - 1) % 3) + 1


def is_newsy(
    dates: pd.DatetimeIndex | Sequence, positions: Sequence[int] = MAIN_POSITIONS
) -> pd.Series:
    """各月が newsy か（0/1）を返す。

    Args:
        dates (pd.DatetimeIndex | Sequence): 月末の日付。
        positions (Sequence[int]): newsy とする四半期内の位置。

    Returns:
        pd.Series: 日付を index にした 0/1（float）。

    Examples:
        >>> is_newsy(pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"])).tolist()
        [1.0, 1.0, 0.0]
        >>> is_newsy(pd.to_datetime(["2020-01-31", "2020-02-29"]), (1,)).tolist()
        [1.0, 0.0]
    """
    idx = pd.DatetimeIndex(dates)
    flag = np.isin(quarter_position(idx), list(positions)).astype(float)
    return pd.Series(flag, index=idx, name="newsy")


def _block_key(idx: pd.DatetimeIndex, positions: Sequence[int]) -> pd.Series:
    """newsy の月に、属するブロックの識別子（四半期の通し番号）を付ける。newsy でない月は NaN。

    第 3 月と第 1 月をまとめる定義（``(3, 1)``）では、第 3 月は次の四半期のブロックに入れる。
    """
    pos = quarter_position(idx)
    qid = (idx.year.to_numpy() * 4 + (idx.month.to_numpy() - 1) // 3).astype(float)
    pos_list = list(positions)
    # ブロックが四半期をまたぐ（位置の並びが降順を含む）とき、前半の月は次の四半期に属する
    wraps = any(b < a for a, b in pairwise(pos_list))
    if wraps:
        first = pos_list[0]
        qid = np.where(pos >= first, qid + 1, qid)
    key = np.where(np.isin(pos, pos_list), qid, np.nan)
    return pd.Series(key, index=idx)


def block_returns(
    returns: pd.Series | pd.DataFrame,
    positions: Sequence[int] = MAIN_POSITIONS,
    require_full: bool = True,
) -> pd.Series | pd.DataFrame:
    """newsy ブロックのリターン（月次リターンの複利）を、ブロックの最後の月末の日付で返す。

    Args:
        returns (pd.Series | pd.DataFrame): 月次リターン（小数）。行は月末。
        positions (Sequence[int]): newsy とする四半期内の位置。
        require_full (bool): ``True`` ならブロックの月が 1 つでも欠けたら NaN（標本の端で未完のブロックも NaN）。

    Returns:
        pd.Series | pd.DataFrame: 行 = ブロックの最後の月末。

    Examples:
        >>> r = pd.Series([0.1, 0.1, 0.5, 0.0], index=pd.date_range("2020-01-31", periods=4, freq="M"))
        >>> block_returns(r).round(3).to_dict()  # 4 月だけのブロックは未完なので落とす
        {Timestamp('2020-02-29 00:00:00'): 0.21}
        >>> block_returns(r, (1,)).round(3).tolist()
        [0.1, 0.0]
    """
    frame = returns.to_frame("__s") if isinstance(returns, pd.Series) else returns
    idx = pd.DatetimeIndex(frame.index)
    key = _block_key(idx, positions)
    m = key.notna().to_numpy()
    sub = frame.loc[m]
    k = key[m]
    grow = np.log1p(sub).groupby(k.to_numpy()).sum(min_count=1)
    count = sub.notna().groupby(k.to_numpy()).sum()
    ends = pd.Series(sub.index, index=k.to_numpy()).groupby(level=0).max()
    n_months = pd.Series(1, index=k.to_numpy()).groupby(level=0).sum()
    out = np.expm1(grow)
    need = len(positions)
    # 標本の端で月がそろわないブロックは落とす（ラグの数え方を狂わせないため）
    complete = n_months.ge(need).to_numpy()
    out, count, ends = out.loc[complete], count.loc[complete], ends.loc[complete]
    if require_full:
        out = out.where(count.ge(need))
    out.index = pd.DatetimeIndex(ends.reindex(out.index).to_numpy())
    out = out.sort_index()
    if isinstance(returns, pd.Series):
        return out["__s"].rename(returns.name)
    return out


def lagged_blocks(
    returns: pd.Series | pd.DataFrame,
    positions: Sequence[int] = MAIN_POSITIONS,
    n_lags: int = 4,
    index: pd.DatetimeIndex | None = None,
) -> dict[int, pd.Series | pd.DataFrame]:
    """各月 ``t`` について、``t`` より厳密に前に終わった ``j`` 番目に新しい newsy ブロックのリターン。

    Args:
        returns (pd.Series | pd.DataFrame): 月次リターン。
        positions (Sequence[int]): newsy とする四半期内の位置。
        n_lags (int): ラグの数。
        index (pd.DatetimeIndex | None): 結果の行（既定は ``returns`` の行）。

    Returns:
        dict[int, pd.Series | pd.DataFrame]: ``j`` → 行 ``t`` に ``mkt_{nm(t,j)}`` を置いたもの。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=9, freq="M")
        >>> r = pd.Series(np.arange(1, 10) / 100, index=idx)
        >>> lag = lagged_blocks(r, (1,), n_lags=2)
        >>> round(lag[1].loc["2020-05-31"], 4), round(lag[2].loc["2020-05-31"], 4)  # 4 月, 1 月
        (0.04, 0.01)
        >>> bool(np.isnan(lagged_blocks(r, (1, 2), 1)[1].loc["2020-02-29"]))  # 1〜2 月のブロックは未完
        True
    """
    blocks = block_returns(returns, positions)
    out_idx = pd.DatetimeIndex(returns.index if index is None else index)
    ends = pd.DatetimeIndex(blocks.index)
    # 行 t で使える最新ブロックの番号（ends < t を満たす最後の位置）
    k = np.searchsorted(ends.to_numpy(), out_idx.to_numpy(), side="left") - 1
    res = {}
    for j in range(1, n_lags + 1):
        pos = k - (j - 1)
        ok = pos >= 0
        vals = blocks.to_numpy()[np.clip(pos, 0, None)]
        if vals.ndim == 1:
            vals = np.where(ok, vals, np.nan)
            res[j] = pd.Series(vals, index=out_idx, name=f"lag{j}")
        else:
            vals = np.where(ok[:, None], vals, np.nan)
            res[j] = pd.DataFrame(vals, index=out_idx, columns=blocks.columns)
    return res


def newsy_signal(
    returns: pd.Series | pd.DataFrame,
    positions: Sequence[int] = MAIN_POSITIONS,
    n_lags: int = 4,
    index: pd.DatetimeIndex | None = None,
) -> pd.Series | pd.DataFrame:
    """論文の旗艦シグナル :math:`\\sum_{j=1}^{4} mkt_{nm(t,j)}`（過去 ``n_lags`` 個の newsy ブロックの和）。

    Args:
        returns (pd.Series | pd.DataFrame): 月次リターン。
        positions (Sequence[int]): newsy とする四半期内の位置。
        n_lags (int): 足すブロック数。
        index (pd.DatetimeIndex | None): 結果の行。

    Returns:
        pd.Series | pd.DataFrame: 行 ``t`` に、``t`` の予測に使える和（どれか 1 つでも欠ければ NaN）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=9, freq="M")
        >>> r = pd.Series(np.arange(1, 10) / 100, index=idx)
        >>> round(newsy_signal(r, (1,), 2).loc["2020-08-31"], 2)  # 7 月 + 4 月
        0.11
    """
    lags = lagged_blocks(returns, positions, n_lags, index)
    total = lags[1].copy()
    for j in range(2, n_lags + 1):
        total = total + lags[j]
    return total


def newsy_regression(
    y: pd.Series,
    x: pd.Series | pd.DataFrame,
    flag: pd.Series,
    nw_lags: int = 6,
) -> pd.DataFrame:
    """論文の Table 2 / 3 の列 (1)〜(4) を 1 つの表にする。

    (1) 全月 ``y = a + b x``、(2) newsy 月だけ、(3) non-newsy 月だけ、
    (4) 交差項 ``y = a + b x + c x·I + d I`` の ``c``（= (2) − (3) の係数の差）と ``d``。
    t 値は White（論文）と Newey–West（ハウスルールの 6 ラグ）。

    Args:
        y (pd.Series): 被説明変数（月次リターン）。
        x (pd.Series | pd.DataFrame): 説明変数（シグナル、またはラグ別の列）。
        flag (pd.Series): ``y`` の月が newsy なら 1。
        nw_lags (int): Newey–West のラグ数。

    Returns:
        pd.DataFrame: 行 = (説明変数, 統計量)、列 = ``all`` / ``nm`` / ``non_nm`` / ``diff``。
            統計量は ``coef`` / ``t_white`` / ``t_nw``、最後に ``n`` と ``r2``。

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> idx = pd.date_range("2000-01-31", periods=600, freq="M")
        >>> f = is_newsy(idx, (1,))
        >>> xx = pd.Series(rng.normal(size=600), index=idx)
        >>> yy = pd.Series(np.where(f == 1, -0.5, 0.5) * xx + rng.normal(scale=0.1, size=600), index=idx)
        >>> round(newsy_regression(yy, xx.rename("s"), f).loc[("s", "coef"), "diff"], 1)
        -1.0
    """
    xf = x.to_frame() if isinstance(x, pd.Series) else x.copy()
    xf.columns = [str(c) for c in xf.columns]
    df = pd.concat([y.rename("__y"), xf, flag.rename("__f")], axis=1).dropna()
    yv, xv, fv = df["__y"], df[xf.columns], df["__f"]
    cols = {}

    def fit(
        yy: pd.Series, xx: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, float]:
        w = ols_newey_west(yy, xx, lags=0)
        nw = ols_newey_west(yy, xx, lags=nw_lags)
        b = w["coef"].to_numpy()
        xm = np.column_stack([np.ones(len(xx)), xx.to_numpy(float)])
        resid = yy.to_numpy(float) - xm @ b
        r2 = 1 - (resid**2).sum() / ((yy - yy.mean()) ** 2).sum()
        return w, nw, float(r2)

    for name, mask in [
        ("all", np.ones(len(df), bool)),
        ("nm", fv.to_numpy() == 1),
        ("non_nm", fv.to_numpy() == 0),
    ]:
        w, nw, r2 = fit(yv[mask], xv[mask])
        col = {}
        for c in ["const", *xf.columns]:
            col[(c, "coef")] = w.loc[c, "coef"]
            col[(c, "t_white")] = w.loc[c, "t"]
            col[(c, "t_nw")] = nw.loc[c, "t"]
        col[("n", "")] = int(mask.sum())
        col[("r2", "")] = r2
        cols[name] = col
    inter = xv.mul(fv, axis=0).add_suffix("×I")
    xx = pd.concat([xv, inter, fv.rename("I")], axis=1)
    w, nw, r2 = fit(yv, xx)
    col = {}
    for c in xf.columns:
        col[(c, "coef")] = w.loc[f"{c}×I", "coef"]
        col[(c, "t_white")] = w.loc[f"{c}×I", "t"]
        col[(c, "t_nw")] = nw.loc[f"{c}×I", "t"]
    col[("const", "coef")] = w.loc["I", "coef"]
    col[("const", "t_white")] = w.loc["I", "t"]
    col[("const", "t_nw")] = nw.loc["I", "t"]
    col[("n", "")] = len(df)
    col[("r2", "")] = r2
    cols["diff"] = col
    out = pd.DataFrame(cols)
    out.index = pd.MultiIndex.from_tuples(out.index)
    return out


def wls_cluster(
    y: np.ndarray, x: np.ndarray, w: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """重み付き最小二乗と、グループ（月）でクラスタした標準誤差。

    Args:
        y (np.ndarray): 被説明変数（長さ n）。
        x (np.ndarray): 説明変数（n × k、定数項を含める）。
        w (np.ndarray): 重み（長さ n、非負）。
        groups (np.ndarray): クラスタの識別子（長さ n）。

    Returns:
        tuple[np.ndarray, np.ndarray]: 係数と標準誤差（小標本補正 G/(G−1)·(n−1)/(n−k) 付き）。

    Examples:
        >>> rng = np.random.default_rng(1)
        >>> xx = np.column_stack([np.ones(4000), rng.normal(size=4000)])
        >>> yy = xx @ np.array([0.0, 2.0]) + rng.normal(size=4000)
        >>> b, se = wls_cluster(yy, xx, np.ones(4000), np.repeat(np.arange(400), 10))
        >>> round(float(b[1]), 1)
        2.0
    """
    sw = np.sqrt(w)
    xw, yw = x * sw[:, None], y * sw
    xtx_inv = np.linalg.pinv(xw.T @ xw)
    b = xtx_inv @ xw.T @ yw
    u = yw - xw @ b
    score = xw * u[:, None]
    g = pd.DataFrame(score).groupby(groups).sum().to_numpy()
    n, k = x.shape
    n_g = g.shape[0]
    adj = (n_g / max(n_g - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = adj * xtx_inv @ (g.T @ g) @ xtx_inv
    return b, np.sqrt(np.clip(np.diag(cov), 0, None))


def panel_newsy_regression(
    y: pd.DataFrame,
    x: pd.DataFrame,
    flag: pd.Series,
    weight: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """業種 × 月のパネルで論文の Table 9 の列 (1)〜(4) を計算する（重みは前月末の業種時価の比、月でクラスタ）。

    Args:
        y (pd.DataFrame): 月 × 業種の被説明変数（市場を引いた業種リターン）。
        x (pd.DataFrame): 月 × 業種のシグナル（過去 4 ブロックの業種超過リターンの和）。
        flag (pd.Series): 月 → newsy なら 1。
        weight (pd.DataFrame | None): 月 × 業種の重み（各月の和 1 に正規化する）。``None`` なら等ウェイト。

    Returns:
        pd.DataFrame: 行 = ``coef`` / ``t`` / ``n``、列 = ``all`` / ``nm`` / ``non_nm`` / ``diff``（交差項）。

    Examples:
        >>> rng = np.random.default_rng(2)
        >>> idx = pd.date_range("2000-01-31", periods=240, freq="M")
        >>> f = is_newsy(idx, (1,))
        >>> xx = pd.DataFrame(rng.normal(size=(240, 20)), index=idx)
        >>> yy = xx.mul(np.where(f == 1, -0.3, 0.3), axis=0) + rng.normal(scale=0.5, size=(240, 20))
        >>> round(panel_newsy_regression(yy, xx, f).loc["coef", "diff"], 1)
        -0.6
    """
    st = pd.concat(
        {
            "y": y.stack(dropna=False),
            "x": x.reindex_like(y).stack(dropna=False),
        },
        axis=1,
    )
    if weight is None:
        st["w"] = 1.0
    else:
        st["w"] = weight.reindex_like(y).stack(dropna=False)
    st = st.dropna()
    st = st[st["w"] > 0]
    dates = st.index.get_level_values(0)
    st["w"] = st["w"] / st.groupby(dates)["w"].transform("sum")
    st["f"] = flag.reindex(dates).to_numpy()
    st = st.dropna()
    dates = st.index.get_level_values(0)
    out = {}
    for name, mask in [
        ("all", np.ones(len(st), bool)),
        ("nm", st["f"].to_numpy() == 1),
        ("non_nm", st["f"].to_numpy() == 0),
    ]:
        s = st[mask]
        xm = np.column_stack([np.ones(len(s)), s["x"].to_numpy()])
        b, se = wls_cluster(
            s["y"].to_numpy(), xm, s["w"].to_numpy(), dates[mask].to_numpy()
        )
        out[name] = {"coef": b[1], "t": b[1] / se[1], "n": int(mask.sum())}
    xv, fv = st["x"].to_numpy(), st["f"].to_numpy()
    xm = np.column_stack([np.ones(len(st)), xv, xv * fv, fv])
    b, se = wls_cluster(st["y"].to_numpy(), xm, st["w"].to_numpy(), dates.to_numpy())
    out["diff"] = {"coef": b[2], "t": b[2] / se[2], "n": len(st)}
    return pd.DataFrame(out)


def oos_r2(
    y: pd.Series,
    signal: pd.Series,
    flag: pd.Series,
    min_train: int = 60,
    method: str = "separate",
) -> tuple[float, pd.DataFrame]:
    """拡大窓の係数による out-of-sample R²（論文の Table 4、Goyal–Welch の定義）。

    - ``separate``（論文の方法 1）: newsy / non-newsy の月ごとに ``y = a + b s`` を拡大窓で推定する。
    - ``pooled``（方法 2 に近い）: シグナルを拡大窓の平均で中心化し、予測月が newsy なら符号を反転して、
      全月をまとめて ``y = a + b s'`` を推定する。

    ベンチマークは ``y`` の拡大窓の平均。``t`` の予測には ``t − 1`` までの観測だけを使う。

    Args:
        y (pd.Series): 月次リターン。
        signal (pd.Series): 行 ``t`` に ``t`` の予測に使えるシグナル（:func:`newsy_signal`）。
        flag (pd.Series): ``t`` が newsy なら 1。
        min_train (int): 推定に必要な最小の観測数（月数）。
        method (str): ``separate`` または ``pooled``。

    Returns:
        tuple[float, pd.DataFrame]: R² と、月ごとの ``y`` / ``forecast`` / ``bench``。

    Examples:
        >>> rng = np.random.default_rng(3)
        >>> idx = pd.date_range("1990-01-31", periods=400, freq="M")
        >>> f = is_newsy(idx, (1,))
        >>> s = pd.Series(rng.normal(size=400), index=idx)
        >>> yy = pd.Series(np.where(f == 1, -0.5, 0.5) * s + rng.normal(size=400), index=idx)
        >>> oos_r2(yy, s, f)[0] > 0.05
        True
    """
    df = pd.concat([y.rename("y"), signal.rename("s"), flag.rename("f")], axis=1)
    df = df.dropna()
    rows = []
    for i in range(len(df)):
        if i < min_train:
            continue
        tr, te = df.iloc[:i], df.iloc[i]
        bench = tr["y"].mean()
        if method == "separate":
            sub = tr[tr["f"] == te["f"]]
            if len(sub) < 10:
                continue
            b = np.polyfit(sub["s"], sub["y"], 1)
            fc = b[0] * te["s"] + b[1]
        elif method == "pooled":
            mu = tr["s"].mean()
            sign_tr = np.where(tr["f"] == 1, -1.0, 1.0)
            xs = (tr["s"] - mu) * sign_tr
            b = np.polyfit(xs, tr["y"], 1)
            sign_te = -1.0 if te["f"] == 1 else 1.0
            fc = b[0] * (te["s"] - mu) * sign_te + b[1]
        else:
            raise ValueError("method は separate / pooled")
        rows.append({"date": df.index[i], "y": te["y"], "forecast": fc, "bench": bench})
    res = pd.DataFrame(rows).set_index("date")
    r2 = (
        1
        - ((res["y"] - res["forecast"]) ** 2).sum()
        / ((res["y"] - res["bench"]) ** 2).sum()
    )
    return float(r2), res


def industry_returns(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    labels: pd.DataFrame,
    min_stocks: int = 5,
) -> dict[str, pd.DataFrame]:
    """前月末の時価ウェイトで業種リターンと市場リターン、業種の超過リターンを作る。

    月 ``t`` の業種リターンは、``t − 1`` 月末の構成銘柄・業種ラベル・ウェイトで ``t`` 月の銘柄リターンを加重したもの。
    前月末の銘柄数が ``min_stocks`` 未満の業種・月は NaN にする（時価の比も NaN）。市場は全構成銘柄の時価加重。

    Args:
        weights (pd.DataFrame): 月 × 銘柄のユニバースのウェイト（時価の比。非構成銘柄は NaN）。
        returns (pd.DataFrame): 月 × 銘柄の月次リターン。
        labels (pd.DataFrame): 月 × 銘柄の業種ラベル。
        min_stocks (int): 業種・月に必要な最小の銘柄数。

    Returns:
        dict[str, pd.DataFrame]: ``ret``（業種リターン）、``exret``（市場を引いた超過）、``share``（前月末の時価の比）、
        ``n``（前月末の銘柄数）、``mkt``（市場リターン、1 列）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=2, freq="M")
        >>> w = pd.DataFrame([[0.5, 0.25, 0.25]] * 2, index=idx, columns=list("abc"))
        >>> r = pd.DataFrame([[0.0, 0.0, 0.0], [0.1, 0.2, 0.0]], index=idx, columns=list("abc"))
        >>> lab = pd.DataFrame([[1, 2, 2]] * 2, index=idx, columns=list("abc"), dtype=float)
        >>> out = industry_returns(w, r, lab, min_stocks=1)
        >>> out["ret"].iloc[1].round(3).tolist(), round(float(out["mkt"].iloc[1, 0]), 3)
        ([0.1, 0.1], 0.1)
    """
    w_prev = weights.shift(1)
    lab_prev = labels.reindex_like(weights).shift(1).where(w_prev.notna())
    r = returns.reindex_like(weights)
    ok = w_prev.notna() & lab_prev.notna() & r.notna()
    wv = w_prev.where(ok)
    rv = r.where(ok)
    ws = wv.stack()
    rs = rv.stack()
    ls = lab_prev.where(ok).stack()
    df = pd.DataFrame({"w": ws, "r": rs, "lab": ls}).dropna()
    df["wr"] = df["w"] * df["r"]
    dates = df.index.get_level_values(0)
    g = df.groupby([dates, df["lab"]])
    num = g["wr"].sum().unstack()
    den = g["w"].sum().unstack()
    cnt = g["w"].size().unstack()
    ret = (num / den).where(cnt >= min_stocks)
    mkt_num = df.groupby(dates)["wr"].sum()
    mkt_den = df.groupby(dates)["w"].sum()
    mkt = (mkt_num / mkt_den).rename("mkt")
    share = den.div(mkt_den, axis=0).where(cnt >= min_stocks)
    full = pd.DatetimeIndex(weights.index)
    ret, share, cnt = (z.reindex(full) for z in (ret, share, cnt))
    mkt = mkt.reindex(full)
    return {
        "ret": ret,
        "exret": ret.sub(mkt, axis=0),
        "share": share,
        "n": cnt,
        "mkt": mkt.to_frame(),
    }


def to_stocks(industry_values: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """月 × 業種の値を、各月の業種ラベルで月 × 銘柄に配る。

    Args:
        industry_values (pd.DataFrame): 月 × 業種の値。
        labels (pd.DataFrame): 月 × 銘柄の業種ラベル（同じ月の値を配る）。

    Returns:
        pd.DataFrame: 月 × 銘柄（ラベルが無い・業種の値が無い銘柄は NaN）。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=1, freq="M")
        >>> v = pd.DataFrame({1.0: [0.5], 2.0: [-0.5]}, index=idx)
        >>> lab = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [np.nan]}, index=idx)
        >>> to_stocks(v, lab).iloc[0].tolist()
        [0.5, -0.5, nan]
    """
    lab = labels.reindex(industry_values.index)
    st = lab.stack()
    vals = industry_values.stack()
    key = pd.MultiIndex.from_arrays([st.index.get_level_values(0), st.to_numpy()])
    mapped = pd.Series(vals.reindex(key).to_numpy(), index=st.index)
    return mapped.unstack().reindex(index=lab.index, columns=lab.columns)


def score_month_signal(
    returns: pd.Series | pd.DataFrame,
    positions: Sequence[int] = MAIN_POSITIONS,
    n_lags: int = 4,
    flip: bool = True,
) -> pd.Series | pd.DataFrame:
    """月末 ``t`` に作れる、``t + 1`` 月を予測するシグナル（スコア月の日付で返す）。

    :func:`newsy_signal` の行 ``t + 1``（``t`` 月末までに終わったブロックだけを使う）を行 ``t`` に置き、
    ``flip`` なら ``t + 1`` が newsy の月に符号を反転する（論文の Appendix A.3 / A.4 の売買シグナル）。

    Args:
        returns (pd.Series | pd.DataFrame): 月次リターン（業種の超過リターンなど）。
        positions (Sequence[int]): newsy とする四半期内の位置。
        n_lags (int): 足すブロック数。
        flip (bool): 予測月が newsy なら符号を反転するか。

    Returns:
        pd.Series | pd.DataFrame: 行 = スコア月 ``t``。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=9, freq="M")
        >>> r = pd.Series(np.arange(1, 10) / 100, index=idx)
        >>> s = score_month_signal(r, (1,), 1)
        >>> round(s.loc["2020-06-30"], 4), round(s.loc["2020-07-31"], 4)  # 7 月は −(4 月)、8 月は +(7 月)
        (-0.04, 0.07)
    """
    idx = pd.DatetimeIndex(returns.index)
    nxt = idx + pd.offsets.MonthEnd(1)
    sig = newsy_signal(returns, positions, n_lags, index=nxt)
    if flip:
        sign = np.where(is_newsy(nxt, positions).to_numpy() == 1, -1.0, 1.0)
        sig = sig.mul(sign, axis=0) if isinstance(sig, pd.DataFrame) else sig * sign
    sig.index = idx
    return sig


def position_sum(
    returns: pd.Series | pd.DataFrame,
    positions: Sequence[int],
    window: int = 12,
) -> pd.Series | pd.DataFrame:
    """過去 ``window`` か月（``t`` を含む）のうち、四半期内の位置が ``positions`` の月だけのリターンの和。

    月末 ``t`` に作れて、そのまま ``t + 1`` 月の予測に使える（スコア月の日付）。``positions=(1,)`` なら
    直近の 1・4・7・10 月の 4 か月分の和で、四半期に 1 回（1・4・7・10 月末）だけ値が変わる。

    Args:
        returns (pd.Series | pd.DataFrame): 月次リターン（業種の超過リターンなど）。
        positions (Sequence[int]): 足す月の四半期内の位置。
        window (int): 遡る月数（窓の中の月がどれか 1 つでも欠ければ NaN）。

    Returns:
        pd.Series | pd.DataFrame: 同じ形の和。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=14, freq="M")
        >>> r = pd.Series(1.0, index=idx)
        >>> position_sum(r, (1,)).dropna().tolist()  # 12 か月の窓に 1・4・7・10 月が 4 つ
        [4.0, 4.0, 4.0]
    """
    flag = pd.Series(
        np.isin(quarter_position(returns.index), list(positions)).astype(float),
        index=returns.index,
    )
    masked = (
        returns.mul(flag, axis=0)
        if isinstance(returns, pd.DataFrame)
        else returns * flag
    )
    return masked.rolling(window, min_periods=window).sum()


def split_month_returns(
    daily: pd.DataFrame, k: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """日次リターンから、各月の最初の ``k`` 営業日・残り・月全体の複利リターンを作る（月末の日付）。

    営業日は ``daily`` の行（全銘柄共通の暦）。銘柄の欠損日はリターン 0 として複利するが、
    区間の全日が欠損なら NaN にする。

    Args:
        daily (pd.DataFrame): 日付 × 銘柄の日次リターン（小数）。
        k (int): 月初から数える営業日の数。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (最初の ``k`` 営業日, 残り, 月全体)。
            残りは ``(1 + 月全体) / (1 + 最初) − 1``。

    Examples:
        >>> d = pd.DataFrame({"a": [0.1, 0.1, 0.0, 0.1]}, index=pd.to_datetime(
        ...     ["2020-01-01", "2020-01-02", "2020-01-03", "2020-02-03"]))
        >>> ps, rest, tot = split_month_returns(d, 1)
        >>> round(ps.iloc[0, 0], 3), round(rest.iloc[0, 0], 3), round(tot.iloc[0, 0], 3)
        (0.1, 0.1, 0.21)
    """
    month = daily.index.to_period("M")
    day_no = (
        pd.Series(np.arange(len(daily)), index=daily.index).groupby(month).cumcount()
    )
    lg = np.log1p(daily)
    first_mask = (day_no < k).to_numpy()

    def comp(frame: pd.DataFrame) -> pd.DataFrame:
        per = frame.index.to_period("M")
        out = np.expm1(frame.groupby(per).sum(min_count=1))
        out.index = out.index.to_timestamp(how="end").normalize()
        return out

    ps = comp(lg.loc[first_mask])
    tot = comp(lg)
    ps = ps.reindex(tot.index)
    rest = (1 + tot) / (1 + ps) - 1
    return ps, rest, tot


#: 主の暦月（2026-12 に決定）。1・4・7・10 月から、年次決算の 4 月を除いたもの
MAIN_MONTHS: frozenset[int] = frozenset({1, 7, 10})


def month_sum(
    returns: pd.Series | pd.DataFrame,
    months: Sequence[int] | frozenset[int] = MAIN_MONTHS,
    window: int = 12,
) -> pd.Series | pd.DataFrame:
    """過去 ``window`` か月（``t`` を含む）のうち、暦月が ``months`` の月だけのリターンの和。

    選んだ月のリターンが 1 つでも欠ければ NaN。選ばない月の欠損は無視する（業種・ノードの値が途中で欠ける場合に備える）。
    :func:`position_sum` の暦月版で、月末 ``t`` に作れて ``t + 1`` 月の予測に使える。

    Args:
        returns (pd.Series | pd.DataFrame): 月次リターン。
        months (Sequence[int] | frozenset[int]): 足す暦月。
        window (int): 遡る月数。

    Returns:
        pd.Series | pd.DataFrame: 同じ形の和。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=13, freq="M")
        >>> r = pd.Series(1.0, index=idx)
        >>> r.loc["2020-03-31"] = np.nan  # 選ばない月の欠損は無視
        >>> month_sum(r).dropna().tolist()
        [3.0, 3.0]
        >>> r.loc["2020-07-31"] = np.nan  # 選んだ月の欠損は NaN
        >>> month_sum(r).dropna().tolist()
        []
    """
    sel = np.isin(pd.DatetimeIndex(returns.index).month, list(months))
    z = returns.copy()
    z.loc[~sel] = 0.0
    return z.rolling(window, min_periods=window).sum()
