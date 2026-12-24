"""第 11 ラウンドの部品: a15 の期待リターンを、税とインパクト入りの最適化に入れる（t063〜t066、a16）。

仕様は ``README.md`` §18.2（走らせる前に書いた）。

- :func:`er_coefs`: 判断月までに分かっている傾きだけで決めた、期待リターンの係数（規模別の t014 と国有企業）。
- :func:`expected_return`: 係数から、銘柄ごとの期待リターン（年率）を作る。
- :func:`er_build`: 期待リターン − 税 − コスト − インパクトを最大にするウェイトを毎月解く。リスクは、比べる相手と同じ
  推定 TE までの制約か、λ の罰則で抑える。
- :func:`te_path`: ウェイトの推定 TE（:func:`er_build` のリスクモデルと同じ計算）。
- :func:`paired_slot` / :func:`decide_e`: 運用額ごとの今の推奨に代わるかの判定（族 (e)）。

Examples:
    >>> from auto_research.common.round11 import ErSpec
    >>> ErSpec().psu_floor
    0.5
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.event import newey_west_t

from . import config, data
from .evaluate import (
    Evaluation,
    drifted_weights,
    evaluate_many,
    finish_trial,
    impact_series,
    liquidity,
)
from .features import price_features, size_bucket
from .portfolio import BuildState, cs_pct, run_builder
from .round5 import PANEL, Builder, forbid_training, load_scores, write_decision
from .round8 import OPT_CAP, _risk, alpha_from_pct, resid_vol
from .round10 import (
    InfeasibleError,
    _shrunk_omega,
    build_many,
    calibrated_ic,
    check_saved,
    coffee_build,
    coffee_inputs,
    impact_build,
    impact_coef,
    psu_flag,
    realized_slopes,
    solve_impact,
)
from .taxbuild import combine_sleeves, first_lot_cost, sleeve_build, tax_build

#: 傾き（1 標準偏差あたりの期待リターン、年率）の事前値。t057 の事前の IC 0.08 × 固有ボラの目安 30%
PRIOR_SLOPE: float = 0.08 * 0.30
#: 傾きの範囲（t057 の IC の範囲 0.02〜0.30 × 30%）
SLOPE_RANGE: tuple[float, float] = (0.02 * 0.30, 0.30 * 0.30)
#: 傾きを測る先の月数（a15 と同じ 1〜12 か月先）
HORIZON_MONTHS: tuple[int, ...] = tuple(range(1, 13))
#: 傾きを数え始めるリターンの月（学習スコアの始まり 2008-01 の翌月）
FIRST_KNOWN = pd.Timestamp("2008-02-29")
#: 判定で除く、評価の最初の 2 か月の次の月
AFTER_START = pd.Timestamp("2009-03-01")


@dataclass(frozen=True)
class ErSpec:
    """:func:`er_build` の設定。

    Attributes:
        aum (float | None): 解くときの運用額（USD）。``None`` ならインパクトの項を入れない。
        lam (float | None): 能動分散の重み。``None`` なら λ を使わず、推定 TE ≤ ``te_mult`` × 相手の TE の制約にする。
        te_mult (float): TE の上限の倍率。
        form (str): 期待リターンの作り方。``"er"``（a15 の式）か ``"ic"``（t057 の IC × ω × z）。
        by_size (bool): t014 の傾きを規模別（大型・中型と小型）に分けるか。
        psu (bool): 国有企業の項を期待リターンに入れるか。
        psu_floor (float | None): 国有企業の合計ウェイトの下限（BM の中の合計に対する割合）。``None`` なら下限なし。
        prior_months (float): 事前値の重み（月数）。
        weighted (bool): リターンのばらつきが大きい月の傾きを軽く数えるか。
        horizon (float): 期待リターンを何年分、1 回きりの税・コストと比べるか。
        ban_lc (bool): 過去 12 か月に値幅制限の下限に張り付いた小型を買わないか。
        aum_scaled (bool): 運用額を、ユニバースの売買代金の中央値に比例させるか（2021 年の平均で ``aum``）。
        cap (float): 1 銘柄の上限。
        tiny (float): これ未満のウェイトを 0 にする。
    """

    aum: float | None = 250e6
    lam: float | None = None
    te_mult: float = 1.0
    form: str = "er"
    by_size: bool = True
    psu: bool = True
    psu_floor: float | None = 0.5
    prior_months: float = 120.0
    weighted: bool = True
    horizon: float = 1.0
    ban_lc: bool = False
    aum_scaled: bool = False
    cap: float = OPT_CAP
    tiny: float = 1e-4


# --------------------------------------------------------------------------------------
# 期待リターン
# --------------------------------------------------------------------------------------


def z_panel(score: pd.DataFrame) -> pd.DataFrame:
    """スコアを、月ごとのユニバース内の順位の正規分位点に直して標準化する（t057 の ``z`` と同じ）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        pd.DataFrame: 月末 × 銘柄の z（月ごとに平均 0、標準偏差 1）。

    Examples:
        >>> z_panel(score).std(axis=1).round(6).eq(1).all()  # doctest: +SKIP
        True
    """
    pct = cs_pct(score)
    z = pd.DataFrame(
        norm.ppf(pct.clip(0.005, 0.995)), index=pct.index, columns=pct.columns
    )
    return z.sub(z.mean(axis=1), axis=0).div(z.std(axis=1), axis=0)


def er_slopes(
    score: pd.DataFrame, by_size: bool = True, psu: bool = True
) -> pd.DataFrame:
    """リターンの月ごとの、期待リターンの傾き（年率、小数）を測る。

    月 τ のリターンを、k = 1〜12 か月前の値に横断面で回帰し、k で平均して 12 倍する（a15 と同じ測り方）。
    一緒に入れるのは、規模別の z（か z）・小型の切片・国有企業の印。小型の切片は期待リターンには使わない。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        by_size (bool): z の傾きを規模別に分けるか。
        psu (bool): 国有企業の印を入れるか。

    Returns:
        pd.DataFrame: リターンの月 × ``big``・``small``（分けないときは同じ値）・``psu``（入れないときは列なし）。

    Examples:
        >>> er_slopes(score).loc["2009":"2021"].mean() * 100  # doctest: +SKIP
    """
    from auto_research.analysis.a15_expected_return.run import slopes

    z = z_panel(score)
    mem = data.members()
    small = (data.mask_universe(size_bucket()) == 3).astype(float).where(mem)
    small = small.reindex(index=z.index, columns=z.columns)
    xs: dict[str, pd.DataFrame] = {}
    if by_size:
        xs["big"] = z * (1.0 - small)
        xs["small"] = z * small
    else:
        xs["all"] = z
    xs["_small_level"] = small
    if psu:
        flag = psu_flag().astype(float).reindex(index=z.index, columns=z.columns)
        xs["psu"] = flag.fillna(0.0)
    bs = slopes(list(xs.values()), ks=HORIZON_MONTHS, first=FIRST_KNOWN)
    out = pd.DataFrame(
        {k: b.mean(axis=1) * 12.0 for k, b in zip(xs, bs, strict=True)}
    ).drop(columns="_small_level")
    if not by_size:
        out = out.rename(columns={"all": "big"}).assign(small=lambda d: d["big"])
    return out


@lru_cache(maxsize=1)
def return_dispersion() -> pd.Series:
    """リターンの月ごとの、ユニバースの銘柄（前月末の構成）のリターンの横断面の標準偏差を返す。

    Returns:
        pd.Series: リターンの月 → 標準偏差（月率、小数）。

    Examples:
        >>> return_dispersion().loc["2015"].mean()  # doctest: +SKIP
        0.106
    """
    from auto_research.analysis.a15_expected_return.run import _returns

    r = _returns()
    mem = data.members().shift(1).reindex(index=r.index, columns=r.columns)
    return r.where(mem.fillna(False).astype(bool)).std(axis=1).dropna()


def shrink_known(
    slopes: pd.Series,
    months: pd.DatetimeIndex,
    prior: float,
    prior_months: float,
    dispersion: pd.Series | None = None,
) -> pd.Series:
    """判断月までに分かっている傾きの平均に、事前値を ``prior_months`` か月分混ぜる。

    判断月 t に使えるのは、リターンの月 ≤ t の傾きだけ（t の月末にはその月のリターンが分かっている）。
    ``dispersion`` を渡すと、リターンのばらつきが大きい月ほど傾きのぶれも大きいので、重みを
    ``(t までのばらつきの中央値 / その月のばらつき)²`` にする（ふつうの月で 1）。

    Args:
        slopes (pd.Series): リターンの月 → 傾き（欠損は数えない）。
        months (pd.DatetimeIndex): 判断月。
        prior (float): 事前値。
        prior_months (float): 事前値の重み（月数）。
        dispersion (pd.Series | None): リターンの月 → 横断面のばらつき。``None`` なら、どの月も同じ重み。

    Returns:
        pd.Series: 判断月 → 係数。

    Examples:
        >>> idx = pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31"])
        >>> s = pd.Series([0.2, 0.2, 9.9], index=idx)
        >>> shrink_known(s, idx[:2], 0.08, 1.0).round(3).tolist()
        [0.14, 0.16]
    """
    out = {}
    for t in months:
        known = slopes[slopes.index <= t].dropna()
        w = pd.Series(1.0, index=known.index)
        if dispersion is not None and len(known):
            med = float(dispersion[dispersion.index <= t].median())
            w = (med / dispersion.reindex(known.index)) ** 2
        out[t] = (prior_months * prior + float((w * known).sum())) / (
            prior_months + float(w.sum())
        )
    return pd.Series(out, dtype=float)


def er_coefs(
    score: pd.DataFrame,
    by_size: bool = True,
    psu: bool = True,
    prior_months: float = 120.0,
    weighted: bool = True,
) -> pd.DataFrame:
    """判断月ごとの、期待リターンの係数（年率、小数）を返す。

    t014 の傾きは事前値 :data:`PRIOR_SLOPE` を混ぜて :data:`SLOPE_RANGE` に収める。国有企業は事前値 0 を混ぜ、
    0 以下にする（高く見積もる向きには使わない）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        by_size (bool): 規模別に分けるか。
        psu (bool): 国有企業の項を入れるか。
        prior_months (float): 事前値の重み（月数）。
        weighted (bool): リターンのばらつきが大きい月の傾きを軽く数えるか（:func:`shrink_known`）。

    Returns:
        pd.DataFrame: 判断月 × ``big``・``small``・``psu``（入れないときは 0）。

    Examples:
        >>> er_coefs(score).loc["2021-12-31"] * 100  # doctest: +SKIP
    """
    s = er_slopes(score, by_size, psu)
    months = data.score_months()
    disp = return_dispersion() if weighted else None
    out = pd.DataFrame(index=months)
    for c in ("big", "small"):
        raw = shrink_known(s[c], months, PRIOR_SLOPE, prior_months, disp)
        out[c] = raw.clip(*SLOPE_RANGE)
    out["psu"] = 0.0
    if psu:
        raw = shrink_known(s["psu"], months, 0.0, prior_months, disp)
        out["psu"] = raw.clip(upper=0.0)
    return out


def expected_return(
    z: pd.Series, small: pd.Series, psu: pd.Series, coef: pd.Series
) -> pd.Series:
    """1 か月分の期待リターン（年率、小数）を作る。

    Args:
        z (pd.Series): 銘柄 → 標準化したスコア（欠損は 0 とみなす）。
        small (pd.Series): 銘柄 → 小型か。
        psu (pd.Series): 銘柄 → 国有企業か。
        coef (pd.Series): :func:`er_coefs` の 1 行。

    Returns:
        pd.Series: 銘柄 → 期待リターン。

    Examples:
        >>> i = ["a", "b"]
        >>> expected_return(
        ...     pd.Series([1.0, 1.0], i), pd.Series([True, False], i), pd.Series([False, True], i),
        ...     pd.Series({"big": 0.03, "small": 0.06, "psu": -0.09}),
        ... ).round(3).tolist()
        [0.06, -0.06]
    """
    s = small.reindex(z.index).fillna(False).astype(bool)
    p = psu.reindex(z.index).fillna(False).astype(float)
    b = pd.Series(np.where(s, coef["small"], coef["big"]), index=z.index)
    return b * z.fillna(0.0) + float(coef["psu"]) * p


# --------------------------------------------------------------------------------------
# 推定 TE と運用額の道筋
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _bench_all() -> pd.DataFrame:
    """月末にそろえた BM（MSCI India）のウェイト。"""
    bm = data.benchmark().copy()
    bm.index = data.to_month_end(bm.index)
    return bm


def te_path(weights: pd.DataFrame) -> pd.Series:
    """ウェイトの推定 TE（年率、小数）を月ごとに返す（GEMLT と、中央値に半分縮めた固有ボラ）。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト。

    Returns:
        pd.Series: スコア月 → 推定 TE。

    Examples:
        >>> te_path(w).mean()  # doctest: +SKIP
        0.08
    """
    omega_all = resid_vol()
    bm = _bench_all()
    mem = data.members()
    out = {}
    for t in weights.index:
        expo, fcov = _risk(int(t.strftime("%Y%m")))
        w = weights.loc[t]
        w = w[w > 0]
        b = bm.loc[t]
        b = b[b > 0]
        b = b / float(b.sum())
        names = w.index.union(b.index)
        # 固有ボラを縮める先の中央値は、最適化と同じくユニバース全体で取る
        pool = mem.columns[mem.loc[t].to_numpy()].intersection(expo.index).union(names)
        om = _shrunk_omega(
            omega_all.loc[t].reindex(pool)
            if t in omega_all.index
            else pd.Series(np.nan, index=pool)
        ).reindex(names)
        act = w.reindex(names).fillna(0.0) - b.reindex(names).fillna(0.0)
        fv = expo.reindex(names).fillna(0.0).T.to_numpy() @ act.to_numpy()
        var = float(fv @ fcov.to_numpy() @ fv + ((om * act) ** 2).sum())
        out[t] = float(np.sqrt(max(var, 0.0)))
    return pd.Series(out, dtype=float)


@lru_cache(maxsize=1)
def median_adv_usd() -> pd.Series:
    """ユニバースの銘柄の売買代金（ADV、USD）の、月ごとの中央値を返す。

    Returns:
        pd.Series: 月末 → 中央値（USD）。

    Examples:
        >>> median_adv_usd().loc["2021"].mean() > 0  # doctest: +SKIP
        True
    """
    adv = liquidity()["adv"]
    usd = adv.div(data.fx().reindex(adv.index, method="ffill"), axis=0)
    mem = data.members().reindex(index=usd.index, columns=usd.columns)
    return usd.where(mem.fillna(False).astype(bool)).median(axis=1)


def scaled_aum(aum: float) -> pd.Series:
    """売買代金に比例する運用額（2021 年の平均で ``aum``）を返す。

    Args:
        aum (float): 2021 年の運用額（USD）。

    Returns:
        pd.Series: スコア月 → 運用額（USD）。

    Examples:
        >>> scaled_aum(250e6).loc["2009-01-31"] < 250e6  # doctest: +SKIP
        True
    """
    med = median_adv_usd()
    out = aum * med / float(med.loc["2021"].mean())
    return out.reindex(data.score_months())


def impact_path(weights: pd.DataFrame, aum: float | pd.Series) -> pd.Series:
    """運用額（一定か、月ごと）でのインパクト（純資産比）を返す。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト。
        aum (float | pd.Series): 運用額（USD）。

    Returns:
        pd.Series: スコア月 → インパクト。

    Examples:
        >>> impact_path(w, 25e6).mean() * 1200  # doctest: +SKIP
    """
    pre = drifted_weights(weights, data.returns("rtn"))
    if not isinstance(aum, pd.Series):
        return impact_series(weights, pre, aum_usd=float(aum))["impact"]
    # インパクトは運用額の平方根に比例するが、率に上限があるので、月ごとに計算する
    a = aum.reindex(weights.index)
    return pd.Series(
        {
            t: float(
                impact_series(weights.loc[[t]], pre.loc[[t]], float(a.loc[t]))[
                    "impact"
                ].iloc[0]
            )
            for t in weights.index
        }
    )


# --------------------------------------------------------------------------------------
# 組み立て
# --------------------------------------------------------------------------------------


def _solve_with_te(te_max: float | None, **kwargs: object) -> tuple[pd.Series, float]:
    """:func:`round10.solve_impact` を解く。TE の上限で解が無ければ、上限を 5% ずつ緩める。

    緩めるのは、条件を満たす解が無いとき（:class:`round10.InfeasibleError`）だけ。数値の失敗はそのまま投げる
    （緩めて隠すと、TE をそろえた比べ方でなくなるため）。

    Args:
        te_max (float | None): 推定 TE の上限。
        **kwargs (object): :func:`round10.solve_impact` のほかの引数。

    Returns:
        tuple[pd.Series, float]: (ウェイト、使った TE の上限（``None`` なら NaN）)。

    Raises:
        InfeasibleError: 10 回緩めても解が無いとき。
        RuntimeError: 数値の問題で解けないとき。

    Examples:
        >>> w, te = _solve_with_te(0.06, alpha=a, omega=om, expo=X, fcov=F, bench=b, pre=p, tax=tx,
        ...                        kappa=k, lam=0.0, cap=0.03)  # doctest: +SKIP
    """
    if te_max is None:
        return solve_impact(**kwargs), float("nan")  # type: ignore[arg-type]
    te = te_max
    for _ in range(10):
        try:
            return solve_impact(te_max=te, **kwargs), te  # type: ignore[arg-type]
        except InfeasibleError:
            te *= 1.05
    raise InfeasibleError(f"TE の上限を {te:.3f} まで緩めても解が無い")


def er_build(
    score: pd.DataFrame,
    spec: ErSpec | None = None,
    te_ref: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """期待リターン − 税 − コスト − インパクトを最大にするウェイトを毎月解いて組む（t063〜t066）。

    銘柄の集合・リスク・税の見積り・1 銘柄の上限は t057（:func:`round10.impact_build`）と同じ。``ErSpec(form="ic",
    lam=4.0, psu_floor=None)`` は t057 と一致する。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        spec (ErSpec | None): 設定（``None`` なら既定）。
        te_ref (pd.Series | None): スコア月 → 比べる相手の推定 TE（:func:`te_path`）。``spec.lam`` が ``None`` の
            ときは必須。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコア月 × 銘柄のウェイトと、月ごとの記録（``n``、``n_new``、
        ``ex_ante_te``、``te_max``、``te_relaxed``（TE の上限を緩めたら 1）、``psu_w``・``psu_bm``、``big_w``、
        ``b_big``・``b_small``・``c_psu`` か ``ic``、``traded``）。

    Raises:
        ValueError: ``spec.lam`` も ``te_ref`` も無いとき。

    Examples:
        >>> w, log = er_build(score, ErSpec(), te_path(w_t062))  # doctest: +SKIP
    """
    spec = spec or ErSpec()
    if spec.lam is None and te_ref is None:
        raise ValueError("λ を使わないときは te_ref が要る")
    months = data.score_months()
    pct_all = cs_pct(score)
    z_all = z_panel(score)
    omega_all = resid_vol()
    bm = _bench_all()
    small_all = data.mask_universe(size_bucket()) == 3
    psu_all = psu_flag()
    lc_all = (price_features()["lc_12m"] > 0) if spec.ban_lc else None
    if spec.form == "ic":
        ics = calibrated_ic(realized_slopes(score), months)
        coefs = None
    else:
        ics = None
        coefs = er_coefs(
            score, spec.by_size, spec.psu, spec.prior_months, spec.weighted
        )
    aum = None
    if spec.aum is not None:
        aum = (
            scaled_aum(spec.aum)
            if spec.aum_scaled
            else pd.Series(spec.aum, index=months)
        )
    rows: dict[pd.Timestamp, dict[str, float]] = {}

    def flags(panel: pd.DataFrame, t: pd.Timestamp, names: pd.Index) -> pd.Series:
        return panel.loc[t].reindex(names).fillna(False).astype(bool)

    def decide_month(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        pct = pct[pct.index.isin(s.members)]
        held = s.pre[s.pre.index.isin(s.members)]
        expo, fcov = _risk(int(s.t.strftime("%Y%m")))
        names = pct.index.intersection(expo.index).union(held.index)
        om = _shrunk_omega(
            omega_all.loc[s.t].reindex(names)
            if s.t in omega_all.index
            else pd.Series(np.nan, index=names)
        )
        small, psu = flags(small_all, s.t, names), flags(psu_all, s.t, names)
        if coefs is None:
            ic = float(ics.loc[s.t])
            alpha = alpha_from_pct(pct, om.reindex(pct.index), ic)
            alpha = alpha.reindex(names).fillna(0.0)
            coef_log = {"ic": ic}
        else:
            coef = coefs.loc[s.t]
            alpha = expected_return(z_all.loc[s.t].reindex(names), small, psu, coef)
            coef_log = {
                "b_big": float(coef["big"]),
                "b_small": float(coef["small"]),
                "c_psu": float(coef["psu"]),
            }
        bench = bm.loc[s.t].reindex(names).fillna(0.0)
        bench = bench / float(bench.sum()) if bench.sum() > 0 else bench
        tax = (
            first_lot_cost(s.book, s.t, held.index)
            if len(held)
            else pd.Series(dtype=float)
        )
        floor = None
        if spec.psu_floor is not None and psu.any():
            floor = (names[psu.to_numpy()], spec.psu_floor * float(bench[psu].sum()))
        no_buy = None
        if lc_all is not None:
            hit = (flags(lc_all, s.t, names) & small).to_numpy()
            no_buy = names[hit]
        te_max = None
        if spec.lam is None:
            te_max = spec.te_mult * float(te_ref.loc[s.t])  # type: ignore[union-attr]
        w, te_used = _solve_with_te(
            te_max,
            alpha=alpha * spec.horizon,
            omega=om,
            expo=expo,
            fcov=fcov,
            bench=bench,
            pre=held,
            tax=tax,
            kappa=None if aum is None else impact_coef(s.t, names, float(aum.loc[s.t])),
            lam=(spec.lam or 0.0) * spec.horizon,
            cap=spec.cap,
            floor=floor,
            no_buy=no_buy,
        )
        kept = w[w >= spec.tiny]
        if len(kept) >= config.MIN_HOLDINGS:
            w = kept / float(kept.sum())
        w = w[w > 0]
        act = w.reindex(names).fillna(0.0) - bench
        fv = expo.reindex(names).fillna(0.0).T.to_numpy() @ act.to_numpy()
        te2 = float(fv @ fcov.to_numpy() @ fv + ((om * act) ** 2).sum())
        ww = w.reindex(names).fillna(0.0)
        rows[s.t] = {
            "n": float(len(w)),
            "n_new": float(len(w.index.difference(held.index))),
            "ex_ante_te": float(np.sqrt(max(te2, 0.0))),
            "te_max": te_used,
            "te_relaxed": float(te_max is not None and te_used > te_max),
            "psu_w": float(ww[psu].sum()),
            "psu_bm": float(bench[psu].sum()),
            "big_w": float(ww[~small].sum()),
            **coef_log,
            "traded": float((ww - held.reindex(names).fillna(0.0)).abs().sum() / 2.0),
        }
        return w

    weights = run_builder(decide_month, cap=spec.cap + 1e-9)
    return weights, pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# 族 (e): 運用額ごとの今の推奨に代わるか
# --------------------------------------------------------------------------------------


def net_series(
    ev: Evaluation,
    weights: pd.DataFrame,
    aum: float | pd.Series | None,
    y: float = 1.0,
) -> pd.Series:
    """税後超過（切り捨てた台帳）から、運用額 ``aum`` のインパクトを引いた月次の系列を返す。

    Args:
        ev (Evaluation): 評価。
        weights (pd.DataFrame): 評価したウェイト。
        aum (float | pd.Series | None): 運用額（USD）。``None`` なら引かない。
        y (float): インパクトの係数の倍率。

    Returns:
        pd.Series: スコア月 → 控除後の超過（月次、小数）。

    Examples:
        >>> net_series(ev, w, 25e6).mean() * 1200  # doctest: +SKIP
    """
    x = ev.monthly["at_excess_rs"]
    if aum is None:
        return x
    return x - y * impact_path(weights, aum).reindex(x.index)


def diff_stats(d: pd.Series) -> dict[str, float]:
    """差の月次の系列を、開発期間で要約する。

    Args:
        d (pd.Series): スコア月 → 差（月次、小数）。

    Returns:
        dict[str, float]: ``diff``（%/年）、``diff_t``（Newey–West）、``wins``（3 期間のうち正の数）、
        ``sub1``〜``sub3``、``from_2009_03`` とその ``_t``、``drop_best3``（差の大きい 3 か月を除く）。

    Examples:
        >>> i = pd.date_range("2009-01-31", "2021-12-31", freq=pd.offsets.MonthEnd())
        >>> x = diff_stats(pd.Series(0.001 + 0.0001 * np.sin(np.arange(len(i))), index=i))
        >>> round(x["diff"], 1), x["wins"]
        (1.2, 3.0)
    """
    x = d.loc[config.EVAL_START : config.DEV_END].dropna()
    late = x.loc[AFTER_START:]
    subs = [float(x.loc[a:b].mean() * 1200) for a, b in config.SUB_PERIODS.values()]
    rest = x.drop(x.sort_values(ascending=False).index[:3])
    return {
        "diff": float(x.mean() * 1200),
        "diff_t": float(newey_west_t(x, config.NW_LAGS)),
        "wins": float(sum(v > 0 for v in subs)),
        **{f"sub{i + 1}": v for i, v in enumerate(subs)},
        "from_2009_03": float(late.mean() * 1200),
        "from_2009_03_t": float(newey_west_t(late, config.NW_LAGS)),
        "drop_best3": float(rest.mean() * 1200),
    }


def paired_slot(
    new: Evaluation,
    base: Evaluation,
    w_new: pd.DataFrame,
    w_base: pd.DataFrame,
    aum: float | pd.Series | None,
) -> dict[str, float]:
    """運用額 ``aum`` での、同じ月どうしの控除後の差をまとめる。

    Args:
        new (Evaluation): 候補。
        base (Evaluation): 今の推奨。
        w_new (pd.DataFrame): 候補のウェイト。
        w_base (pd.DataFrame): 今の推奨のウェイト。
        aum (float | pd.Series | None): 比べる運用額（USD。一定か月ごと）。``None`` ならインパクトを引かない。

    Returns:
        dict[str, float]: ``net``・``net_base``（控除後の水準、%/年）、:func:`diff_stats` の各値、``diff_liq``
        （期末に全部売った税も引いた差）、``diff_cost``（インパクトの係数を半分にした差。``aum`` が無いときは
        5,000 万ドルのインパクトを引いた差）、``diff_gross``（インパクトを引く前の差）、``impact``・``impact_base``、
        ``te``・``te_base``、``turnover``・``turnover_base``、``tax``・``tax_base``。

    Examples:
        >>> paired_slot(ev_new, ev_base, w_new, w_base, 250e6)["diff"]  # doctest: +SKIP
    """
    win = slice(config.EVAL_START, config.DEV_END)
    ref_aum = 50e6 if aum is None else aum
    x, xb = new.monthly["at_excess_rs"], base.monthly["at_excess_rs"]
    i_new = impact_path(w_new, ref_aum).reindex(x.index)
    i_base = impact_path(w_base, ref_aum).reindex(xb.index)
    if aum is None:
        a, b = x, xb
        c = (x - i_new) - (xb - i_base)
    else:
        a, b = x - i_new, xb - i_base
        c = (x - 0.5 * i_new) - (xb - 0.5 * i_base)
    nm, bm = new.metrics, base.metrics
    gross = nm["dev_at_excess_rs"] - bm["dev_at_excess_rs"]
    liq = nm["dev_at_excess_rs_liq"] - bm["dev_at_excess_rs_liq"]
    net, net_b = (float(x.loc[win].mean() * 1200) for x in (a, b))
    return {
        "net": net,
        "net_base": net_b,
        **diff_stats(a - b),
        "diff_liq": net - net_b - gross + liq,
        "diff_cost": float(c.loc[win].mean() * 1200),
        "diff_gross": gross,
        "impact": nm["dev_at_excess_rs"] - net,
        "impact_base": bm["dev_at_excess_rs"] - net_b,
        "te": nm["dev_te"],
        "te_base": bm["dev_te"],
        "turnover": nm["dev_turnover"],
        "turnover_base": bm["dev_turnover"],
        "tax": nm["dev_tax_drag_rs"],
        "tax_base": bm["dev_tax_drag_rs"],
    }


def decide_e(
    main: dict[str, float],
    panel: pd.DataFrame,
    neighbors: pd.DataFrame,
    scaled: float | None,
    min_wins: int = 7,
) -> dict[str, object]:
    """族 (e) の採用の条件（README §18.3）を判定する。

    Args:
        main (dict[str, float]): 本命の :func:`paired_slot`。
        panel (pd.DataFrame): ほかの 9 スコアの :func:`paired_slot`（列に ``diff``）。
        neighbors (pd.DataFrame): 近い設定の :func:`paired_slot`（列に ``diff``）。
        scaled (float | None): 運用額を売買代金に比例させたときの差。``None`` なら当てはまらない。
        min_wins (int): ``panel`` で差が正であるべき数。

    Returns:
        dict[str, object]: 条件ごとの値と合否、``adopted``。

    Examples:
        >>> m = {"net": 3.0, "net_base": 2.0, "diff": 1.0, "diff_t": 2.0, "wins": 3, "diff_liq": 0.5,
        ...      "diff_cost": 0.2, "from_2009_03": 0.8, "from_2009_03_t": 1.2}
        >>> ok = pd.DataFrame({"diff": [0.5] * 9})
        >>> decide_e(m, ok, ok, 0.1)["adopted"], decide_e(m, ok, -ok, 0.1)["adopted"]
        (True, False)
    """
    p_wins, p_mean = int((panel["diff"] > 0).sum()), float(panel["diff"].mean())
    n_wins = int((neighbors["diff"] > 0).sum())
    conds = {
        "e1_diff": bool(main["diff"] > 0 and main["diff_t"] >= 1 and main["wins"] >= 2),
        "e2_panel": bool(p_wins >= min_wins and p_mean > 0),
        "e3_liq": bool(main["diff_liq"] >= 0),
        "e4_cost": bool(main["diff_cost"] >= 0),
        "e5_neighbors": bool(n_wins == len(neighbors)),
        "e6_scaled_aum": True if scaled is None else bool(scaled >= 0),
        "e7_after_2009_02": bool(
            main["from_2009_03"] > 0 and main["from_2009_03_t"] >= 1
        ),
    }
    ok = all(conds.values())
    return {
        "net": float(main["net"]),
        "net_base": float(main["net_base"]),
        "diff": float(main["diff"]),
        "diff_t": float(main["diff_t"]),
        "wins": float(main["wins"]),
        "panel_wins": p_wins,
        "panel_mean": p_mean,
        "diff_liq": float(main["diff_liq"]),
        "diff_cost": float(main["diff_cost"]),
        "neighbor_wins": n_wins,
        "neighbor_n": len(neighbors),
        "neighbor_min": float(neighbors["diff"].min()),
        "diff_scaled_aum": float("nan") if scaled is None else float(scaled),
        "from_2009_03": float(main["from_2009_03"]),
        "from_2009_03_t": float(main["from_2009_03_t"]),
        **conds,
        "adopted": ok,
    }


# --------------------------------------------------------------------------------------
# 実行の手順（t063〜t066 で共通）
# --------------------------------------------------------------------------------------

#: 近い設定（族 (e) の条件 5）。t066 は TE の 2 つを λ に替える
NEIGHBORS: dict[str, dict[str, object]] = {
    "nb_no_psu": {"psu": False, "psu_floor": None},
    "nb_floor25": {"psu_floor": 0.25},
    "nb_floor75": {"psu_floor": 0.75},
    "nb_one_slope": {"by_size": False},
    "nb_prior36": {"prior_months": 36.0},
    "nb_prior240": {"prior_months": 240.0},
    "nb_unweighted": {"weighted": False},
    "nb_te085": {"te_mult": 0.85},
    "nb_te115": {"te_mult": 1.15},
}
#: 診断（判定に使わない）
DIAGS: dict[str, dict[str, object]] = {
    "diag_old_alpha": {"form": "ic", "psu_floor": None},
    "diag_no_floor": {"psu_floor": None},
    "diag_horizon2": {"horizon": 2.0},
    "diag_ban_lc": {"ban_lc": True},
}


def base_weights(
    base: str, scores: dict[str, pd.DataFrame], n_jobs: int = 4
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """比べる相手（今の推奨）を、10 スコアで組み直す。t014 のスコアの版は保存済みと一致するかを確かめる。

    Args:
        base (str): ``"t014"``・``"t032"``・``"t062"``。
        scores (dict[str, pd.DataFrame]): :func:`round5.load_scores` の結果。
        n_jobs (int): プロセス数。

    Returns:
        tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]: (スコア → 相手のウェイト、部品のウェイト。
        部品は t062 のときだけで、キーは ``"{スコア}|S"``・``"{スコア}|O"``・``"C"``)。

    Raises:
        KeyError: 知らない相手のとき。

    Examples:
        >>> base_weights("t032", load_scores())[0]["t014"].shape  # doctest: +SKIP
    """
    keys = ("t014", *PANEL)
    if base == "t014":
        built = build_many({k: (tax_build, scores[k]) for k in keys}, n_jobs)
        out, parts = {k: w for k, (w, _) in built.items()}, {}
    elif base == "t032":
        fn = partial(sleeve_build, n_sleeves=3)
        built = build_many({k: (fn, scores[k]) for k in keys}, n_jobs)
        out, parts = {k: w for k, (w, _) in built.items()}, {}
    elif base == "t062":
        coffee_inputs()
        tasks: dict[str, tuple[Builder, pd.DataFrame]] = {
            "C": ((lambda _: coffee_build()), scores["t014"])
        }
        for k in keys:
            tasks[f"{k}|S"] = (partial(sleeve_build, n_sleeves=3), scores[k])
            tasks[f"{k}|O"] = (impact_build, scores[k])
        parts = {k: w for k, (w, _) in build_many(tasks, n_jobs).items()}
        out = {
            k: combine_sleeves([parts[f"{k}|S"], parts[f"{k}|O"], parts["C"]])
            for k in keys
        }
    else:
        raise KeyError(base)
    check_saved(base, out["t014"])
    return out, parts


def run_slot(
    trial: str,
    name: str,
    parent: str,
    summary: str,
    out: Path,
    base: str,
    aum: float | None,
    as_sleeve: bool = False,
    n_jobs: int = 4,
) -> dict[str, object]:
    """期待リターンの最適化を 10 スコアで組み、今の推奨 ``base`` と比べ、族 (e) で判定して記録する。

    Args:
        trial (str): トライ ID。
        name (str): フォルダ名の後半。
        parent (str): 親のトライ ID（results.csv の差の列に使う）。
        summary (str): results.csv の要約。
        out (Path): 出力先。
        base (str): 比べる相手のトライ ID。
        aum (float | None): 解くときと比べるときの運用額（USD）。
        as_sleeve (bool): True なら、t062 の最適化の袖を差し替えた 3 つの袖を候補にする（t066。λ = 4 で解く）。
        n_jobs (int): プロセス数。

    Returns:
        dict[str, object]: 判定の結果（:func:`decide_e`）。

    Examples:
        >>> run_slot("t064", "x", "t063", "...", Path("out"), "t032", 25e6)  # doctest: +SKIP
    """
    out.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    bases, parts = base_weights(base, scores, n_jobs)
    print(f"built base {base}", flush=True)
    main = ErSpec(aum=aum, lam=4.0 if as_sleeve else None)
    near = dict(NEIGHBORS)
    if as_sleeve:
        near = {k: v for k, v in near.items() if not k.startswith("nb_te")}
        near |= {"nb_lam2": {"lam": 2.0}, "nb_lam8": {"lam": 8.0}}
    specs = {k: replace(main, **v) for k, v in {**near, **DIAGS}.items()}  # type: ignore[arg-type]
    if aum is not None:
        specs["scaled"] = replace(main, aum_scaled=True)

    def task(spec: ErSpec, k: str) -> tuple[Builder, pd.DataFrame]:
        if spec.lam is not None:
            return (lambda s: er_build(s, spec)), scores[k]
        return (lambda s: er_build(s, spec, te_path(bases[k]))), scores[k]

    tasks = {f"{k}|main": task(main, k) for k in ("t014", *PANEL)}
    tasks |= {f"t014|{v}": task(sp, "t014") for v, sp in specs.items()}
    built = build_many(tasks, n_jobs)
    print(f"built {len(built)} candidates", flush=True)
    raw = {key: w for key, (w, _) in built.items()}
    logs = {key: lg for key, (_, lg) in built.items()}
    news = raw
    if as_sleeve:
        news = {
            key: combine_sleeves([parts[f"{key.split('|')[0]}|S"], w, parts["C"]])
            for key, w in raw.items()
        }
        news["t014|diag_sleeve_alone"] = raw["t014|main"]
    ws = {**{f"{k}|base": w for k, w in bases.items()}, **news}
    evals = evaluate_many(ws, n_jobs=n_jobs)

    def pair(key: str, a: float | pd.Series | None) -> dict[str, float]:
        k = key.split("|")[0]
        return paired_slot(evals[key], evals[f"{k}|base"], ws[key], ws[f"{k}|base"], a)

    me = pair("t014|main", aum)
    panel = pd.DataFrame({k: pair(f"{k}|main", aum) for k in PANEL}).T.astype(float)
    names = [*near, *DIAGS, *(["diag_sleeve_alone"] if as_sleeve else [])]
    var = pd.DataFrame(
        {"main": me, **{v: pair(f"t014|{v}", aum) for v in names}}
    ).T.astype(float)
    scaled = None
    if aum is not None:
        sc = pair("t014|scaled", scaled_aum(aum))
        var = pd.concat([var, pd.DataFrame({"scaled": sc}).T.astype(float)])
        scaled = sc["diff"]
    verdict = decide_e(me, panel, var.loc[list(near)], scaled)
    panel_all = pd.concat([pd.DataFrame({"t014": me}).T.astype(float), panel])
    panel_all["te_relaxed"] = [
        logs[f"{k}|main"]["te_relaxed"].sum() for k in panel_all.index
    ]
    panel_all.to_csv(out / "panel.csv", float_format="%.4f")
    var["te_relaxed"] = [
        logs[f"t014|{v if v != 'diag_sleeve_alone' else 'main'}"]["te_relaxed"].sum()
        for v in var.index
    ]
    for c in ("dev_at_excess_rs", "dev_pretax_excess", "dev_n_hold"):
        var[c] = [evals[f"t014|{v}"].metrics[c] for v in var.index]
    var.to_csv(out / f"variants_vs_{base}.csv", float_format="%.4f")
    logs["t014|main"].to_csv(out / "build_log_main.csv", float_format="%.6g")
    write_decision(verdict, out / "decision.txt")
    show = [
        "net", "net_base", "diff", "diff_t", "wins", "from_2009_03", "from_2009_03_t",
        "diff_liq", "diff_cost", "diff_gross", "impact", "te", "turnover", "tax",
    ]  # fmt: skip
    print(var[show].round(2).to_string(), flush=True)
    print(panel[show].round(2).to_string(), flush=True)
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        trial,
        name,
        parent,
        summary,
        ws["t014|main"],
        out,
        variants={v: evals[f"t014|{v}"] for v in var.index if v != "main"},
        score=scores["t014"],
    )
    return verdict


__all__ = [
    "DIAGS",
    "HORIZON_MONTHS",
    "NEIGHBORS",
    "PANEL",
    "PRIOR_SLOPE",
    "SLOPE_RANGE",
    "ErSpec",
    "base_weights",
    "decide_e",
    "diff_stats",
    "er_build",
    "er_coefs",
    "er_slopes",
    "expected_return",
    "impact_path",
    "median_adv_usd",
    "net_series",
    "paired_slot",
    "return_dispersion",
    "run_slot",
    "scaled_aum",
    "shrink_known",
    "te_path",
    "z_panel",
]
