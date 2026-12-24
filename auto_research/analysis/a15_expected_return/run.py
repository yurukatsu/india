"""a15: これまでに効いたものを、期待リターン（年率 %）として数字にする（開発期間だけ）。

測り方と仕分けの基準は ``README.md`` §1 に、結果を見る前に書いた。

- :func:`candidates`: 測る候補（スコアは標準化、印は 0 / 1）。
- :func:`slopes`: リターンの月 τ と先の月数 k ごとの、横断面の回帰の傾き。
- :func:`summarize`: k の範囲で平均してから、期間で平均した傾き（年率 %）と Newey–West t。
- :func:`calibrate`: 過去の傾きだけで大きさを決めた期待リターンが、実現と合うか。

実行: ``uv run python -m auto_research.analysis.a15_expected_return.run``（1 分ほど）
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.event import newey_west_t
from auto_research.analysis.a01_signal_scan.scan import full_returns
from auto_research.common import angles, config, data
from auto_research.common.features import price_features, size_bucket
from auto_research.common.portfolio import cs_pct
from auto_research.common.round5 import forbid_training
from auto_research.common.round8 import resid_vol
from auto_research.common.round10 import coffee_inputs, coffee_share, psu_flag

OUT = Path(__file__).resolve().parent / "output"
#: 見る先の月数の範囲（列名 → 月数）
WINDOWS: dict[str, tuple[int, ...]] = {
    "m1": (1,),
    "m1_3": (1, 2, 3),
    "m1_12": tuple(range(1, 13)),
    "m7_12": tuple(range(7, 13)),
}
#: 最初のリターン月（最初のスコア月 2009-01 の翌月）
FIRST_RETURN = pd.Timestamp("2009-02-28")
#: 過去の傾きを数え始めるリターンの月（学習スコアの始まり 2008-01 の翌月）
FIRST_KNOWN = pd.Timestamp("2008-02-29")
#: 期待リターンの大きさを過去だけで決めて確かめ始めるスコア月
CALIB_START = pd.Timestamp("2012-01-31")
#: 1 行に要る最小の銘柄数
MIN_N = 20


# --------------------------------------------------------------------------------------
# 候補
# --------------------------------------------------------------------------------------


def zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """月ごとのユニバース内の順位を、正規分位点に直して標準化する。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄の値。

    Returns:
        pd.DataFrame: 同じ形の標準化した値（月ごとに平均 0、標準偏差 1）。

    Examples:
        >>> z = zscore(panel)  # doctest: +SKIP
        >>> z.std(axis=1).round(6).eq(1).all()  # doctest: +SKIP
        True
    """
    # cs_pct は (順位 − 0.5) / n なので、両端とも 0 と 1 にならない
    pct = cs_pct(panel)
    z = pd.DataFrame(norm.ppf(pct), index=pct.index, columns=pct.columns)
    return z.sub(z.mean(axis=1), axis=0).div(z.std(axis=1), axis=0)


def model_scores() -> dict[str, pd.DataFrame]:
    """t014 の合成・リッジ・LightGBM の学習スコア（キャッシュから。学習はしない）。

    Returns:
        dict[str, pd.DataFrame]: ``t014``・``ridge``・``lgbm`` → 月末 × 銘柄。

    Examples:
        >>> sorted(model_scores())  # doctest: +SKIP
        ['lgbm', 'ridge', 't014']
    """
    from auto_research.t014_linear_tree_blend.run import scores

    s = scores()
    return {"t014": s["main"], "ridge": s["ridge"], "lgbm": s["lgbm"]}


def candidates() -> dict[str, tuple[str, pd.DataFrame]]:
    """測る候補を、向きをそろえて返す（スコアは高いほど良い、印は 1 が該当）。

    Returns:
        dict[str, tuple[str, pd.DataFrame]]: 名前 → (``"score"`` か ``"flag"``、標準化した値か 0 / 1)。

    Examples:
        >>> [k for k, (kind, _) in candidates().items() if kind == "flag"]  # doctest: +SKIP
        ['psu', 'lc12', 'uc12']
    """
    px = price_features()
    q, g = coffee_inputs()
    share, n_obs = coffee_share(q, g)
    seas = angles.seasonality()
    raw = {
        **model_scores(),
        "coffee": share.where(n_obs >= 2),
        "revision": data.alpha("revision/revision_ntm"),
        "cgo60": data.alpha("cgo/cgo_60m"),
        "lowvol": -px["vol_12m"],
        "seas_same": seas["seas_same"],
        "im_1m": angles.industry_momentum()["im_1m"],
        "size_nonmember": angles.inclusion()["incl_nonmember"],
        "tone": data.alpha("transcripts/v2"),
    }
    out = {k: ("score", zscore(v)) for k, v in raw.items()}
    mem = data.members()
    out["psu"] = ("flag", data.mask_universe(psu_flag().astype(float)))
    for name, col in (("lc12", "lc_12m"), ("uc12", "uc_12m")):
        v = data.mask_universe(px[col])
        out[name] = ("flag", (v > 0).astype(float).where(v.notna() & mem))
    return out


# --------------------------------------------------------------------------------------
# 横断面の回帰
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _returns() -> pd.DataFrame:
    """先のリターン（ユニバースから外れた後は日次の価格リターンで補う）。200% を超える値は 200% に切る。"""
    return full_returns().clip(-0.95, 2.0)


def _aligned(panel: pd.DataFrame, like: pd.DataFrame) -> np.ndarray:
    """``like`` と同じ行・列にそろえた配列。"""
    return panel.reindex(index=like.index, columns=like.columns).to_numpy(dtype=float)


def ols(y: np.ndarray, xs: Sequence[np.ndarray], min_n: int = MIN_N) -> np.ndarray:
    """定数項付きの最小二乗の傾きを返す。

    Args:
        y (np.ndarray): 目的変数（銘柄数）。
        xs (Sequence[np.ndarray]): 説明変数（それぞれ銘柄数）。
        min_n (int): 要る最小の銘柄数。

    Returns:
        np.ndarray: 傾き（説明変数の数）。値がどれも同じ説明変数（その月に該当の無い印など）は除いて回帰し、
        その傾きだけ NaN にする。銘柄が足りない、または残りが一次従属ならすべて NaN。

    Examples:
        >>> x = np.arange(30.0)
        >>> ols(2 * x + 1, [x]).round(6).tolist()
        [2.0]
        >>> ols(2 * x + 1, [x, np.zeros(30)]).round(6).tolist()
        [2.0, nan]
    """
    ok = np.isfinite(y)
    for x in xs:
        ok &= np.isfinite(x)
    n = int(ok.sum())
    out = np.full(len(xs), np.nan)
    if n < min_n:
        return out
    X = np.column_stack([x[ok] for x in xs])
    X = X - X.mean(axis=0)
    use = X.std(axis=0) > 1e-12
    if not use.any():
        return out
    X = X[:, use]
    yy = y[ok] - y[ok].mean()
    G = X.T @ X
    if np.linalg.cond(G) > 1e10:
        return out
    out[use] = np.linalg.solve(G, X.T @ yy)
    return out


def slopes(
    xs: Sequence[pd.DataFrame],
    mask: pd.DataFrame | None = None,
    ks: Sequence[int] = WINDOWS["m1_12"],
    ret: pd.DataFrame | None = None,
    first: pd.Timestamp = FIRST_RETURN,
) -> list[pd.DataFrame]:
    """リターンの月 τ のリターンを、k か月前の説明変数に回帰した傾きを返す。

    Args:
        xs (Sequence[pd.DataFrame]): 説明変数（月末 × 銘柄）。一緒に回帰する。
        mask (pd.DataFrame | None): 使う銘柄（k か月前の時点で判定）。``None`` なら全部。
        ks (Sequence[int]): 先の月数。
        ret (pd.DataFrame | None): 月次リターン。``None`` なら :func:`_returns`。
        first (pd.Timestamp): 最初のリターンの月。

    Returns:
        list[pd.DataFrame]: 説明変数ごとの、リターンの月 × k の傾き（月率、小数）。

    Examples:
        >>> b = slopes([z])[0]  # doctest: +SKIP
        >>> b.shape  # doctest: +SKIP
        (156, 12)
    """
    r = _returns() if ret is None else ret
    R = r.to_numpy(dtype=float)
    X = [_aligned(x, r) for x in xs]
    M = None
    if mask is not None:
        M = _aligned(mask.astype(float), r) > 0.5
    rows = [i for i, t in enumerate(r.index) if t >= first]
    out = np.full((len(xs), len(rows), len(ks)), np.nan)
    for a, i in enumerate(rows):
        for b, k in enumerate(ks):
            s = i - k
            if s < 0:
                continue
            y = R[i] if M is None else np.where(M[s], R[i], np.nan)
            out[:, a, b] = ols(y, [x[s] for x in X])
    idx = r.index[rows]
    return [pd.DataFrame(o, index=idx, columns=list(ks)) for o in out]


def window(b: pd.DataFrame, ks: Sequence[int]) -> pd.Series:
    """傾きを k の範囲で平均し、年率 % にする。

    Args:
        b (pd.DataFrame): :func:`slopes` の 1 つ。
        ks (Sequence[int]): 平均する先の月数。

    Returns:
        pd.Series: リターンの月 → 傾き（年率 %）。

    Examples:
        >>> b = pd.DataFrame({1: [0.01], 2: [0.03]}, index=pd.to_datetime(["2010-01-31"]))
        >>> round(window(b, (1, 2)).iloc[0], 6)
        24.0
    """
    return b[list(ks)].mean(axis=1) * 1200.0


def sub_means(s: pd.Series) -> list[float]:
    """3 つのサブ期間（スコア月で区切る）の平均。

    Args:
        s (pd.Series): リターンの月 → 値。

    Returns:
        list[float]: サブ期間ごとの平均（観測が 12 か月未満なら NaN）。

    Examples:
        >>> sub_means(window(b, (1,)))  # doctest: +SKIP
    """
    at_score = s.copy()
    at_score.index = s.index - pd.offsets.MonthEnd(1)
    out = []
    for lo, hi in config.SUB_PERIODS.values():
        x = at_score.loc[lo:hi].dropna()
        out.append(float(x.mean()) if len(x) >= 12 else float("nan"))
    return out


def summarize(b: pd.DataFrame, names: Sequence[str] = tuple(WINDOWS)) -> dict:
    """傾きを :data:`WINDOWS` ごとにまとめる。

    Args:
        b (pd.DataFrame): :func:`slopes` の 1 つ。
        names (Sequence[str]): 使う範囲。

    Returns:
        dict: ``{範囲}`` と ``{範囲}_t``。

    Examples:
        >>> summarize(b)["m1_12"]  # doctest: +SKIP
        4.2
    """
    out: dict[str, float] = {}
    for w in names:
        s = window(b, WINDOWS[w]).dropna()
        out[w] = float(s.mean()) if len(s) else float("nan")
        out[f"{w}_t"] = float(newey_west_t(s, lags=config.NW_LAGS))
    return out


# --------------------------------------------------------------------------------------
# 候補ごとの表
# --------------------------------------------------------------------------------------


def judge(kind: str, ctrl: dict, subs: list[float], zone: float) -> str:
    """README §1.3 の基準で仕分ける。

    Args:
        kind (str): ``"score"`` か ``"flag"``（印は負が正しい向き）。
        ctrl (dict): t014 を除いた傾きの :func:`summarize`。
        subs (list[float]): 決め手にした範囲の、サブ期間ごとの傾き。
        zone (float): 決め手にした範囲の、保有域の傾き。

    Returns:
        str: ``足せる``・``弱い``・``足さない``。

    Examples:
        >>> judge("score", {"m1_3_t": 2.5, "m1_12_t": 1.0}, [1.0, 2.0, -1.0], 0.5)
        '足せる'
        >>> judge("flag", {"m1_3_t": 0.5, "m1_12_t": -1.2}, [-1.0, 2.0, -1.0], -0.5)
        '弱い'
    """
    sign = -1.0 if kind == "flag" else 1.0
    t = max(sign * ctrl["m1_3_t"], sign * ctrl["m1_12_t"])
    if not np.isfinite(t) or t < 1:
        return "足さない"
    known = [x for x in subs if np.isfinite(x)]
    wins = sum(sign * x > 0 for x in known)
    ok_sub = wins >= min(2, len(known))
    return "足せる" if t >= 2 and ok_sub and sign * zone > 0 else "弱い"


def candidate_table(cand: dict[str, tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """候補ごとに、単独・t014 を除いた後・保有域の傾きを並べる。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): :func:`candidates` の結果。

    Returns:
        pd.DataFrame: 行 = 候補。``uni_*`` は単独、``ctl_*`` は t014 と一緒、``zone_*`` は t014 の上位 30%
        だけで t014 と一緒の傾き（年率 %）。

    Examples:
        >>> candidate_table(candidates()).loc["t014", "uni_m1_12"]  # doctest: +SKIP
    """
    base = cand["t014"][1]
    zone_mask = cs_pct(model_scores()["t014"]) >= 0.7
    months = data.score_months(config.EVAL_START)
    n_mem = data.members().loc[months].sum(axis=1)
    rows = {}
    for name, (kind, x) in cand.items():
        x_dev = x.reindex(months)
        row: dict[str, object] = {
            "kind": kind,
            "coverage": float((x_dev.notna().sum(axis=1) / n_mem).mean()),
            "n_flag": float((x_dev == 1).sum(axis=1).mean())
            if kind == "flag"
            else np.nan,
            "corr_t014": float(x_dev.corrwith(base.reindex(months), axis=1).mean()),
            "auto12": float(x_dev.corrwith(x.shift(12).reindex(months), axis=1).mean()),
        }
        uni = slopes([x])[0]
        row.update({f"uni_{k}": v for k, v in summarize(uni).items()})
        if name in ("t014", "ridge", "lgbm"):
            subs = sub_means(window(uni, WINDOWS["m1_12"]))
            row.update(dict(zip(("sub1", "sub2", "sub3"), subs, strict=True)))
            rows[name] = row
            continue
        ctl = slopes([x, base])[0]
        zone = slopes([x, base], mask=zone_mask)[0]
        cs, zs = summarize(ctl), summarize(zone)
        row.update({f"ctl_{k}": v for k, v in cs.items()})
        row.update({f"zone_{k}": v for k, v in zs.items()})
        sign = -1.0 if kind == "flag" else 1.0
        key = "m1_3" if sign * cs["m1_3_t"] >= sign * cs["m1_12_t"] else "m1_12"
        subs = sub_means(window(ctl, WINDOWS[key]))
        row.update(dict(zip(("sub1", "sub2", "sub3"), subs, strict=True)))
        row["key"] = key
        row["verdict"] = judge(kind, cs, subs, zs[key])
        rows[name] = row
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# t014 を期待リターンに直す形
# --------------------------------------------------------------------------------------


def decile_table(score: pd.DataFrame) -> pd.DataFrame:
    """t014 の十分位ごとの、ユニバース等ウェイトに対する超過（年率 %）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        pd.DataFrame: 行 = 十分位（1 が下位）。``z`` は平均の標準化スコア、``m1``・``m1_12`` は超過、``_t`` は t 値。

    Examples:
        >>> decile_table(score).loc[10, "m1_12"]  # doctest: +SKIP
    """
    r = _returns()
    z = _aligned(zscore(score), r)
    p = _aligned(cs_pct(score), r)
    R = r.to_numpy(dtype=float)
    rows = [i for i, t in enumerate(r.index) if t >= FIRST_RETURN]
    ex = np.full((10, len(rows), 12), np.nan)
    zz = np.full((10, len(rows)), np.nan)
    for a, i in enumerate(rows):
        for k in range(1, 13):
            s = i - k
            ok = np.isfinite(p[s]) & np.isfinite(R[i])
            if ok.sum() < 100:
                continue
            d = np.clip(np.ceil(p[s] * 10 - 1e-9), 1, 10)
            mean = R[i][ok].mean()
            for q in range(1, 11):
                hit = ok & (d == q)
                ex[q - 1, a, k - 1] = R[i][hit].mean() - mean
                if k == 1:
                    zz[q - 1, a] = z[s][hit].mean()
    idx = r.index[rows]
    out = {}
    for q in range(1, 11):
        b = pd.DataFrame(ex[q - 1], index=idx, columns=range(1, 13))
        out[q] = {
            "z": float(np.nanmean(zz[q - 1])),
            **summarize(b, ("m1", "m1_12")),
        }
    return pd.DataFrame(out).T


def form_table(score: pd.DataFrame) -> pd.DataFrame:
    """t014 の傾きが、規模・固有ボラティリティ・リスクモデルの因子でどう変わるか。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        pd.DataFrame: 行 = 切り口、列 = :func:`summarize` とサブ期間。

    Examples:
        >>> form_table(score).loc["小型", "m1_12"]  # doctest: +SKIP
    """
    z = zscore(score)
    size = data.mask_universe(size_bucket())
    om = data.mask_universe(resid_vol())
    v = om.div(om.median(axis=1), axis=0) - 1.0
    v = v.fillna(0.0).where(data.members())
    small = (size == 3).astype(float).where(size.notna())
    srtn = data.returns("srtn")
    rows: dict[str, pd.DataFrame] = {
        "全体": slopes([z])[0],
        "大型・中型": slopes([z], mask=size <= 2)[0],
        "小型": slopes([z], mask=size == 3)[0],
    }
    inter = slopes([z, z * small, small])
    rows["小型 − 大型・中型（傾きの差）"] = inter[1]
    vol = slopes([z, z * v, v])
    rows["ボラとの積を入れた z"] = vol[0]
    rows["z × (ω / 中央値 − 1)"] = vol[1]
    both = slopes([z, z * v, v, z * small, small])
    rows["規模との積も入れた z × (ω / 中央値 − 1)"] = both[1]
    rows["ボラとの積も入れた 小型 − 大型・中型"] = both[3]
    rows["固有リターン（GEMLT）"] = slopes([z], ret=srtn)[0]
    out = {}
    for name, b in rows.items():
        subs = sub_means(window(b, WINDOWS["m1_12"]))
        out[name] = {
            **summarize(b),
            **dict(zip(("sub1", "sub2", "sub3"), subs, strict=True)),
        }
    return pd.DataFrame(out).T


def model_pair() -> pd.DataFrame:
    """リッジと LightGBM を一緒に回帰した傾き（どちらが情報を足しているか）。

    Returns:
        pd.DataFrame: 行 = ``ridge``・``lgbm``。

    Examples:
        >>> model_pair().loc["ridge", "m1_12_t"]  # doctest: +SKIP
    """
    s = model_scores()
    b = slopes([zscore(s["ridge"]), zscore(s["lgbm"])])
    return pd.DataFrame({k: summarize(x) for k, x in zip(("ridge", "lgbm"), b)}).T


# --------------------------------------------------------------------------------------
# 過去だけで大きさを決めた期待リターン
# --------------------------------------------------------------------------------------


def _expanding(series: pd.Series) -> pd.Series:
    """判断月 t までに分かっている傾き（リターンの月 ≤ t）の平均。索引は判断月。"""
    return series.expanding(min_periods=24).mean()


def forecasts(
    score: pd.DataFrame, ks: Sequence[int]
) -> dict[str, tuple[pd.DataFrame, str]]:
    """過去の傾きだけで大きさを決めた期待リターン（年率、小数）を、作り方ごとに返す。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        ks (Sequence[int]): 大きさを決めるのに使う先の月数。

    Returns:
        dict[str, tuple[pd.DataFrame, str]]: 作り方 → (月末 × 銘柄の期待リターン、式)。

    Examples:
        >>> sorted(forecasts(score, (1,)))  # doctest: +SKIP
    """
    z = zscore(score)
    size = data.mask_universe(size_bucket())
    om = data.mask_universe(resid_vol())
    med = om.median(axis=1)
    om_s = om.apply(lambda c: c.fillna(med)).mul(0.5).add(0.5 * med, axis=0)
    om_s = om_s.where(data.members())

    def known(b: pd.DataFrame) -> pd.Series:
        return _expanding(b[list(ks)].mean(axis=1) * 12.0)

    # 学習スコアの始まり（2008-01）の翌月からの傾きを使う
    b_all = known(slopes([z], ks=ks, first=FIRST_KNOWN)[0])
    b_vol = known(slopes([om_s * z], ks=ks, first=FIRST_KNOWN)[0])
    b_big = known(slopes([z], mask=size <= 2, ks=ks, first=FIRST_KNOWN)[0])
    b_small = known(slopes([z], mask=size == 3, ks=ks, first=FIRST_KNOWN)[0])
    split = z.mul(b_big, axis=0).where(size <= 2, z.mul(b_small, axis=0))
    return {
        "一律 b × z": (z.mul(b_all, axis=0), "b × z"),
        "ボラ比例 c × ω × z": ((om_s * z).mul(b_vol, axis=0), "c × ω × z"),
        "規模別 b(規模) × z": (split.where(size.notna()), "b(規模) × z"),
    }


def calibrate(
    mu: pd.DataFrame,
    ks: Sequence[int],
    start: pd.Timestamp | None = None,
    min_n: int = 100,
) -> dict[str, float]:
    """期待リターンと実現リターンが合うかを測る（``start`` から。既定は :data:`CALIB_START`）。

    月ごとの平均を引いた実現リターン（年率）を、期待リターンにまとめて回帰する。t はリターンの月でまとめた
    （クラスター）標準誤差による。

    Args:
        mu (pd.DataFrame): スコア月 × 銘柄の期待リターン（年率、小数）。
        ks (Sequence[int]): 確かめる先の月数。
        start (pd.Timestamp | None): 最初のスコア月。``None`` なら :data:`CALIB_START`。
        min_n (int): 1 か月に要る銘柄数（足りない月は数えない）。

    Returns:
        dict[str, float]: ``slope``（1 なら大きさが合っている）、``slope_t0``（0 との差の t）、``slope_t1``
        （1 との差の t）、``ic``（順位相関の平均）、``top_pred`` / ``top_real``（期待リターンの上位 10% の、
        予測と実現の超過、年率 %）、``ls_sharpe``（期待リターンに比例したロング・ショートの Sharpe。参考）。

    Examples:
        >>> calibrate(mu, (1,))["slope"]  # doctest: +SKIP
    """
    r = _returns()
    R = r.to_numpy(dtype=float) * 12.0
    U = _aligned(mu, r)
    first = r.index.get_indexer([start or CALIB_START])[0]
    num: dict[int, float] = {}
    den: dict[int, float] = {}
    ic, pred, real, ls = [], [], [], {}
    for i in range(first + 1, len(r.index)):
        for k in ks:
            s = i - k
            if s < first:
                continue
            ok = np.isfinite(U[s]) & np.isfinite(R[i])
            if ok.sum() < min_n:
                continue
            u = U[s][ok] - U[s][ok].mean()
            y = R[i][ok] - R[i][ok].mean()
            num[i] = num.get(i, 0.0) + float(u @ y)
            den[i] = den.get(i, 0.0) + float(u @ u)
            ls.setdefault(i, []).append(float(u @ y) / np.abs(u).sum())
            ic.append(float(pd.Series(u).rank().corr(pd.Series(y).rank())))
            top = u >= np.quantile(u, 0.9)
            pred.append(float(u[top].mean()))
            real.append(float(y[top].mean()))
    n, d = np.array(list(num.values())), np.array(list(den.values()))
    lam = n.sum() / d.sum()
    e = n - lam * d
    se = float(np.sqrt((e**2).sum()) / d.sum())
    x = np.array([np.mean(v) for v in ls.values()])
    return {
        "slope": float(lam),
        "slope_t0": float(lam / se),
        "slope_t1": float((lam - 1.0) / se),
        "ic": float(np.mean(ic)),
        "top_pred": 100.0 * float(np.mean(pred)),
        "top_real": 100.0 * float(np.mean(real)),
        "ls_sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(12.0)),
    }


def portfolio_check(score: pd.DataFrame) -> dict[str, float]:
    """保存済みの t014 のポートフォリオの z と、傾きから見込まれる超過・実際の超過を比べる。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        dict[str, float]: ``z_port``・``z_bm``（ウェイトで平均した z）、``pred``（傾き × z）、``real``
        （税・コスト前、ユニバース等ウェイトに対する超過、年率 %）。

    Examples:
        >>> portfolio_check(score)["real"]  # doctest: +SKIP
    """
    hits = sorted(config.AR_DIR.glob("t014_*/output/weights.pkl"))
    w = pd.read_pickle(hits[0]).loc[config.EVAL_START :]
    z = zscore(score).reindex(index=w.index)
    r = _returns()
    nxt = r.reindex(w.index + pd.offsets.MonthEnd(1))
    nxt.index = w.index
    mem = data.members().reindex(w.index)
    ew = nxt.reindex(columns=mem.columns).where(mem).mean(axis=1)
    port = (w * nxt.reindex(columns=w.columns).fillna(0.0)).sum(axis=1)
    bm = data.benchmark().reindex(w.index)
    b1 = window(slopes([z.reindex(r.index)], ks=(1,))[0], (1,)).mean()
    zp = (w * z.reindex(columns=w.columns)).sum(axis=1).mean()
    zb = (bm * z.reindex(columns=bm.columns)).sum(axis=1).mean()
    return {
        "z_port": float(zp),
        "z_bm": float(zb),
        "slope_m1": float(b1),
        "pred": float(b1 * zp),
        "real": float((port - ew).mean() * 1200.0),
        "ew_minus_bm": float(
            (ew - (bm * nxt.reindex(columns=bm.columns).fillna(0.0)).sum(axis=1)).mean()
            * 1200.0
        ),
    }


def main() -> None:
    """測って ``output/`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    OUT.mkdir(parents=True, exist_ok=True)
    cand = candidates()
    tab = candidate_table(cand)
    tab.to_csv(OUT / "candidates.csv", float_format="%.4f")
    print(
        tab.drop(columns=[c for c in tab.columns if "m7" in c or "m1_t" in c])
        .round(2)
        .to_string()
    )
    score = model_scores()["t014"]
    for name, t in (
        ("deciles", decile_table(score)),
        ("form", form_table(score)),
        ("model_pair", model_pair()),
    ):
        t.to_csv(OUT / f"{name}.csv", float_format="%.4f")
        print(f"\n== {name}\n{t.round(2).to_string()}")
    decay = {
        name: {k: float(v) for k, v in (slopes([x])[0].mean() * 1200.0).items()}
        for name, (_, x) in cand.items()
    }
    dec = pd.DataFrame(decay).T
    dec.to_csv(OUT / "decay.csv", float_format="%.4f")
    print(f"\n== decay（k か月先の 1 か月の傾き、年率 %）\n{dec.round(1).to_string()}")
    cal = {}
    for label, ks in (("1 か月先", (1,)), ("1〜12 か月先", WINDOWS["m1_12"])):
        for form, (mu, _) in forecasts(score, ks).items():
            cal[f"{label}: {form}"] = calibrate(mu, ks)
    ct = pd.DataFrame(cal).T
    ct.to_csv(OUT / "calibration.csv", float_format="%.4f")
    print(f"\n== calibration\n{ct.round(3).to_string()}")
    pc = pd.Series(portfolio_check(score))
    pc.to_csv(OUT / "portfolio_check.csv", float_format="%.4f")
    print(f"\n== portfolio check\n{pc.round(2).to_string()}")


if __name__ == "__main__":
    main()
