"""第 10 ラウンドの部品: 部品の統合、インパクトを入れた最適化、サイズの局面、コーヒーカン、族 (d) の判定。

仕様は ``README.md`` §15.2（走らせる前に書いた）。多数のモデルの学習は :mod:`auto_research.common.ensemble`。

- :func:`psu_swap`: 国有企業（PSU）の新規の買いを同業の民間企業に置き換える規則（t055・t056）。
- :func:`impact_build`: t043 の最適化に、評価と同じ形のインパクトと、実測に合わせた期待超過を入れる（t057）。
- :func:`size_headwind` / :func:`regime_build`: 小型株の局面で、新規に買う先を変える（t058）。
- :func:`coffee_share` / :func:`coffee_build`: 高い ROCE と売上成長が続く銘柄を長く持つ（t059）。
- :func:`run_child`: 親の組み方と比べる族 (a′) の手順。:func:`decide_d`: 2.5 億ドルの組み方としての判定（族 (d)）。

Examples:
    >>> from auto_research.common.round10 import ImpactSpec
    >>> ImpactSpec().lam
    4.0
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, data
from .evaluate import (
    Evaluation,
    compare_monthly,
    evaluate_many,
    finish_trial,
    liquidity,
)
from .portfolio import BuildState, band_rebalance, cs_pct, fallback_weights, run_builder
from .round5 import (
    PANEL,
    Builder,
    decide,
    load_scores,
    variant_table,
    write_decision,
)
from .round8 import (
    BUY_COST,
    OPT_CAP,
    SELL_COST,
    _risk,
    alpha_from_pct,
    resid_vol,
)
from .taxbuild import SwapRule, first_lot_cost, fund

#: 族 (d) で、t032 に代わるかを見る運用額（USD）
CAPACITY_AUM: float = 250e6


# --------------------------------------------------------------------------------------
# 部品の統合（t055・t056）
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def psu_flag() -> pd.DataFrame:
    """国有企業（政府の戦略保有が 50% 以上）の印を返す（1 か月ラグ済みの保有者構成から）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の真偽（保有者構成の無い銘柄・ユニバース外は False）。

    Examples:
        >>> psu_flag().loc["2015-06-30"].sum()  # doctest: +SKIP
        23
    """
    govt = data.mask_universe(data.alpha("shareholdings/govt_pct"))
    ok = data.mask_universe(data.alpha("shareholdings/ff_pct")).notna()
    return ((govt >= 50) & ok).astype(bool)


def psu_swap(min_pct: float = 0.5, replace: bool = True) -> SwapRule:
    """国有企業の置き換えの規則を作る（業種は GICS の 6 桁）。

    Args:
        min_pct (float): 代わりの銘柄に求めるパーセンタイルの下限。
        replace (bool): False なら置き換えずに買わないだけ。

    Returns:
        SwapRule: :func:`auto_research.common.taxbuild.tax_build` の ``swap`` に渡す規則。

    Examples:
        >>> psu_swap().min_pct  # doctest: +SKIP
        0.5
    """
    from .signals import gics

    return SwapRule(
        flag=psu_flag(), group=gics() // 100, min_pct=min_pct, replace=replace
    )


# --------------------------------------------------------------------------------------
# インパクトを入れた最適化（t057）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ImpactSpec:
    """:func:`impact_build` の設定。

    Attributes:
        lam (float): 能動分散の重み（年率、小数² に掛ける）。
        ic (float | None): Grinold の式の IC（年率）。``None`` なら実現した傾きから月ごとに決める
            （:func:`calibrated_ic`）。
        aum (float | None): インパクトを計算する運用額（USD）。``None`` ならインパクトの項を入れない。
        cap (float): 1 銘柄の上限。
        tiny (float): これ未満のウェイトを 0 にする。
    """

    lam: float = 4.0
    ic: float | None = None
    aum: float | None = CAPACITY_AUM
    cap: float = OPT_CAP
    tiny: float = 1e-4


#: Clarabel の設定。先頭（既定）が数値の失敗で止まったときだけ、次を順に試す。t057 の 2,352 回のうち既定で
#: 止まったのは 2 回で、どちらも下の 2 つの設定で同じ最適解になった（目的関数は 1e-8、ウェイトは 1e-7 まで一致）
SOLVER_TRIES: tuple[dict[str, object], ...] = (
    {},
    {"equilibrate_enable": False},
    {"max_step_fraction": 0.9},
)


class InfeasibleError(RuntimeError):
    """最適化の条件を満たす解が無い（数値の失敗とは区別する）。

    Examples:
        >>> issubclass(InfeasibleError, RuntimeError)
        True
    """


def _shrunk_omega(omega: pd.Series) -> pd.Series:
    """固有ボラティリティを、断面の中央値に半分縮める（欠損は中央値。t043 と同じ）。"""
    med = float(omega.median()) if omega.notna().any() else 0.3
    return 0.5 * omega.fillna(med) + 0.5 * med


def realized_slopes(score: pd.DataFrame) -> pd.Series:
    """形成月ごとに、翌月リターンを ``ω × z / 12`` に回帰した断面の傾き（年率の IC に当たる）を返す。

    期待超過の式 ``α = IC × ω × z``（年率）が正しければ、傾きの期待値は IC になる。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        pd.Series: 形成月 s → 傾き（月 s+1 のリターンを使うので、分かるのは s+1 の月末）。

    Examples:
        >>> realized_slopes(score).mean()  # doctest: +SKIP
        0.15
    """
    pct_all = cs_pct(score)
    omega_all = resid_vol()
    rtn = data.returns("rtn")
    out = {}
    for s in data.score_months():
        nxt = s + pd.offsets.MonthEnd(1)
        if s not in pct_all.index or nxt not in rtn.index or s not in omega_all.index:
            continue
        pct = pct_all.loc[s].dropna()
        om = _shrunk_omega(omega_all.loc[s].reindex(pct.index))
        x = alpha_from_pct(pct, om, 1.0) / 12.0
        r = rtn.loc[nxt].reindex(pct.index)
        ok = x.notna() & r.notna()
        if int(ok.sum()) < 30:
            continue
        xd = x[ok] - x[ok].mean()
        rd = r[ok] - r[ok].mean()
        out[s] = float((xd * rd).sum() / (xd**2).sum())
    return pd.Series(out, dtype=float)


def calibrated_ic(
    slopes: pd.Series,
    months: pd.DatetimeIndex,
    prior: float = 0.08,
    prior_months: float = 36.0,
    lo: float = 0.02,
    hi: float = 0.30,
) -> pd.Series:
    """判断月までに分かっている傾きの平均に、事前値を ``prior_months`` か月分混ぜた IC を返す。

    判断月 t に使えるのは、形成月 s ≤ t − 1 か月の傾き（月 s+1 ≤ t のリターン）だけ。

    Args:
        slopes (pd.Series): :func:`realized_slopes` の結果。
        months (pd.DatetimeIndex): 判断月。
        prior (float): 事前の IC（t043 の値）。
        prior_months (float): 事前値の重み（月数）。
        lo (float): 下限。
        hi (float): 上限。

    Returns:
        pd.Series: 判断月 → IC。

    Examples:
        >>> idx = pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31"])
        >>> calibrated_ic(pd.Series([0.2, 0.2, 9.9], index=idx), idx, prior_months=1).round(3).tolist()
        [0.08, 0.14, 0.16]
    """
    out = {}
    for t in months:
        known = slopes[slopes.index < t]
        n = len(known)
        ic = (prior_months * prior + float(known.sum())) / (prior_months + n)
        out[t] = float(np.clip(ic, lo, hi))
    return pd.Series(out, dtype=float)


def impact_coef(t: pd.Timestamp, names: pd.Index, aum: float) -> pd.Series:
    """平方根則のインパクトの係数 ``Y σ √(AUM / ADV)`` を返す（コスト = 係数 × 売買ウェイト^1.5）。

    :func:`auto_research.common.evaluate.impact_series` と同じ ADV（60 日の中央値、USD）と日次ボラを使う。
    ADV の無い銘柄は、0.1% の売買で上限（10%）のインパクトになる係数にする。

    Args:
        t (pd.Timestamp): 判断月（月末）。
        names (pd.Index): 銘柄。
        aum (float): 運用額（USD）。

    Returns:
        pd.Series: 銘柄 → 係数。

    Examples:
        >>> impact_coef(pd.Timestamp("2015-06-30"), pd.Index(["x"]), 250e6)  # doctest: +SKIP
    """
    liq = liquidity()
    adv = liq["adv"].loc[t].reindex(names)
    sig = liq["sigma"].loc[t].reindex(names)
    sig = sig.fillna(sig.median())
    usd = adv / float(data.fx().loc[:t].iloc[-1])
    with np.errstate(all="ignore"):
        k = config.IMPACT_Y * sig * np.sqrt(aum / usd.where(usd > 0))
    worst = config.IMPACT_CAP / np.sqrt(0.001)
    return k.fillna(worst).clip(upper=worst * 10)


def solve_impact(
    alpha: pd.Series,
    omega: pd.Series,
    expo: pd.DataFrame,
    fcov: pd.DataFrame,
    bench: pd.Series,
    pre: pd.Series,
    tax: pd.Series,
    kappa: pd.Series | None,
    lam: float,
    cap: float,
    *,
    te_max: float | None = None,
    floor: tuple[pd.Index, float] | None = None,
    no_buy: pd.Index | None = None,
) -> pd.Series:
    """1 か月分の最適化を、インパクト（売買^1.5）を入れて解く。

    ``max α'w − λ × 能動分散 − 0.15% × 買い − Σ (0.25% + 税) × 売り − Σ κ (買い^1.5 + 売り^1.5)``、
    ``w = pre + 買い − 売り``、``w ≥ 0``、``Σw = 1``、``w ≤ cap``。数値の安定のため、ウェイトは % の単位で解く。

    損のロットの税（負）は −0.4%（売買の往復のコスト）を下限にする。下限が無いと、同じ銘柄を同じ月に売って
    買い直すだけで、最適化の中では税の得が出てしまう（実際の売買は差し引き 0 なので、得は生まれない）。

    Args:
        alpha (pd.Series): 銘柄 → 期待超過（年率）。この銘柄の集合で解く。
        omega (pd.Series): 銘柄 → 固有ボラティリティ（年率）。
        expo (pd.DataFrame): 銘柄 × 因子のエクスポージャー（無い銘柄は 0）。
        fcov (pd.DataFrame): 因子共分散（小数² 年率）。
        bench (pd.Series): 銘柄 → BM ウェイト（集合の中で合計 1）。
        pre (pd.Series): 銘柄 → ドリフト後の保有ウェイト（集合の外の保有は売る前提で、ここには入れない）。
        tax (pd.Series): 銘柄 → 1 単位売ったときの税（保有額比、損なら負）。
        kappa (pd.Series | None): 銘柄 → インパクトの係数（:func:`impact_coef`）。``None`` なら入れない。
        lam (float): 能動分散の重み。
        cap (float): 1 銘柄の上限。
        te_max (float | None): 推定 TE の上限（年率、小数）。指定すると λ の項の代わりに制約にする（t063〜）。
        floor (tuple[pd.Index, float] | None): (銘柄の集まり, ウェイトの合計の下限)。
        no_buy (pd.Index | None): 買い増しも新規の買いもしない銘柄。

    Returns:
        pd.Series: 銘柄 → ウェイト（合計 1）。

    Raises:
        InfeasibleError: 条件を満たす解が無いとき（TE の上限が厳しすぎるなど）。
        RuntimeError: 解はあるはずなのに、数値の問題で解けないとき。

    Examples:
        >>> w = solve_impact(a, om, X, F, b, p, tx, k, 4.0, 0.03)  # doctest: +SKIP
    """
    import cvxpy as cp

    names = alpha.index
    n = len(names)
    X = expo.reindex(names).fillna(0.0).to_numpy()
    F = fcov.to_numpy()
    evals, evecs = np.linalg.eigh((F + F.T) / 2.0)
    B = X @ (evecs * np.sqrt(np.clip(evals, 0.0, None)))
    d = omega.reindex(names).to_numpy()
    b = bench.reindex(names).fillna(0.0).to_numpy() * 100.0
    p = pre.reindex(names).fillna(0.0).to_numpy() * 100.0
    held = np.flatnonzero(p > 0)
    # 買えない銘柄は、買いの変数を最初から作らない（= 0 と縛ると、下のべき錐の端に張り付いて内点法が止まる）
    can = np.arange(n) if no_buy is None else np.flatnonzero(~names.isin(no_buy))
    buy_can = cp.Variable(len(can), nonneg=True)
    if len(can) == n:
        buy = buy_can
    else:
        put = np.zeros((n, len(can)))
        put[can, np.arange(len(can))] = 1.0
        buy = put @ buy_can
    if len(held):
        sell = cp.Variable(len(held), nonneg=True)
        pick = np.zeros((n, len(held)))
        pick[held, np.arange(len(held))] = 1.0
        w = p + buy - pick @ sell
    else:
        sell = None
        w = p + buy
    act = w - b
    cons = [w >= 0, cp.sum(w) == 100.0, w <= cap * 100.0]
    if te_max is None:
        risk = (cp.sum_squares(B.T @ act) + cp.sum_squares(cp.multiply(d, act))) / 100.0
        obj = alpha.to_numpy() @ w - lam * risk - BUY_COST * cp.sum(buy)
    else:
        obj = alpha.to_numpy() @ w - BUY_COST * cp.sum(buy)
        dev = cp.hstack([B.T @ act, cp.multiply(d, act)])
        cons.append(cp.norm(dev, 2) <= te_max * 100.0)
    if floor is not None:
        cons.append(cp.sum(w[names.get_indexer(floor[0])]) >= floor[1] * 100.0)
    if sell is not None:
        tx = tax.reindex(names).fillna(0.0).to_numpy()[held]
        tx = np.maximum(tx, -(BUY_COST + SELL_COST))
        obj = obj - (SELL_COST + tx) @ sell
        cons.append(sell <= p[held])
    if kappa is not None:
        k = kappa.reindex(names).to_numpy() * 0.1
        tb = cp.Variable(len(can))
        cons.append(cp.PowCone3D(tb, np.ones(len(can)), buy_can, 2.0 / 3.0))
        obj = obj - k[can] @ tb
        if sell is not None:
            ts = cp.Variable(len(held))
            cons.append(cp.PowCone3D(ts, np.ones(len(held)), sell, 2.0 / 3.0))
            obj = obj - k[held] @ ts
    prob = cp.Problem(cp.Maximize(obj), cons)
    seen: list[str] = []
    for k_try, opts in enumerate(SOLVER_TRIES):
        try:
            prob.solve(solver=cp.CLARABEL, warm_start=k_try == 0, **opts)
        except cp.error.SolverError:
            seen.append("solver_error")
            continue
        if prob.status in ("optimal", "optimal_inaccurate"):
            break
        seen.append(str(prob.status))
    else:
        if any(x.startswith("infeasible") for x in seen):
            raise InfeasibleError(f"条件を満たす解が無い（{seen}）")
        raise RuntimeError(f"最適化が、どの設定でも解けない（{seen}）")
    out = np.clip(np.asarray(w.value), 0.0, None)
    return pd.Series(out / out.sum(), index=names)


def impact_build(
    score: pd.DataFrame, spec: ImpactSpec | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """毎月 :func:`solve_impact` を解いて組む（t057）。

    銘柄の集合・リスク・固有ボラの縮め方・税の見積りは t043（:func:`round8.optimize_build`）と同じ。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        spec (ImpactSpec | None): 設定（``None`` なら :class:`ImpactSpec` の既定）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコア月 × 銘柄のウェイトと、月ごとの記録（``n``、``n_new``、
        ``ex_ante_te``、``ic``、``traded``）。

    Examples:
        >>> w, log = impact_build(score)  # doctest: +SKIP
    """
    spec = spec or ImpactSpec()
    pct_all = cs_pct(score)
    omega_all = resid_vol()
    bm = data.benchmark()
    bm.index = data.to_month_end(bm.index)
    months = data.score_months()
    ics = (
        calibrated_ic(realized_slopes(score), months)
        if spec.ic is None
        else pd.Series(spec.ic, index=months)
    )
    rows: dict[pd.Timestamp, dict[str, float]] = {}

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
        ic = float(ics.loc[s.t])
        alpha = alpha_from_pct(pct, om.reindex(pct.index), ic).reindex(names)
        alpha = alpha.fillna(0.0)
        bench = bm.loc[s.t].reindex(names).fillna(0.0)
        bench = bench / float(bench.sum()) if bench.sum() > 0 else bench
        tax = (
            first_lot_cost(s.book, s.t, held.index)
            if len(held)
            else pd.Series(dtype=float)
        )
        kappa = None if spec.aum is None else impact_coef(s.t, names, spec.aum)
        w = solve_impact(
            alpha, om, expo, fcov, bench, held, tax, kappa, spec.lam, spec.cap
        )
        kept = w[w >= spec.tiny]
        if len(kept) >= config.MIN_HOLDINGS:
            w = kept / float(kept.sum())
        w = w[w > 0]
        Xn = expo.reindex(names).fillna(0.0)
        act = w.reindex(names).fillna(0.0) - bench
        fv = Xn.T.to_numpy() @ act.to_numpy()
        te2 = float(fv @ fcov.to_numpy() @ fv + ((om * act) ** 2).sum())
        rows[s.t] = {
            "n": float(len(w)),
            "n_new": float(len(w.index.difference(held.index))),
            "ex_ante_te": float(np.sqrt(max(te2, 0.0))),
            "ic": ic,
            "traded": float(
                (w.reindex(names).fillna(0.0) - held.reindex(names).fillna(0.0))
                .abs()
                .sum()
                / 2.0
            ),
        }
        return w

    weights = run_builder(decide_month, cap=spec.cap + 1e-9)
    return weights, pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# サイズの局面（t058）
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def size_headwind(window: int = 12, min_obs: int = 6) -> pd.Series:
    """小型株に逆風の月（小型 − 大型・中型の直近 ``window`` か月の累積リターンが負）を返す。

    月 k のリターンは、前月末の構成とサイズ区分で分けた等ウェイトの平均の対数の差。小型が 20 銘柄未満の
    月（2006 年以前）は使わない。

    Args:
        window (int): 累積する月数。
        min_obs (int): 必要な観測数。足りない月は逆風としない。

    Returns:
        pd.Series: スコア月 → 真偽。

    Examples:
        >>> size_headwind().loc["2019-06-30"]  # doctest: +SKIP
        True
    """
    mem = data.members()
    size = data.monthly("size").reindex(index=mem.index, columns=mem.columns)
    small = (mem & (size == 3)).shift(1).fillna(False).astype(bool)
    large = (mem & (size <= 2)).shift(1).fillna(False).astype(bool)
    r = data.returns("rtn")
    r = r.reindex(index=mem.index, columns=mem.columns)
    diff = np.log1p(r.where(small).mean(axis=1)) - np.log1p(r.where(large).mean(axis=1))
    diff = diff.where(small.sum(axis=1) >= 20)
    cum = diff.rolling(window, min_periods=min_obs).sum()
    return (cum < 0).reindex(data.score_months()).fillna(False).astype(bool)


def regime_build(
    score: pd.DataFrame,
    headwind: pd.Series,
    enter: float = 0.9,
    exit: float = 0.7,
    enter_big: float = 0.8,
    min_n: int = config.MIN_HOLDINGS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逆風の月は、新規の買いを大型・中型の中での上位だけにして組む（t058）。

    逆風でない月と、逆風でない月に買った銘柄の売りは t014 の組み方と同じ。``headwind`` がすべて False なら
    t014 の組み方と一致する。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        headwind (pd.Series): スコア月 → 逆風か。
        enter (float): 通常の組入の基準（ユニバース全体のパーセンタイル）。
        exit (float): 売りの基準。
        enter_big (float): 逆風の月の組入の基準（大型・中型の中でのパーセンタイル）。
        min_n (int): 最小銘柄数。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ウェイトと、月ごとの記録（``headwind``、``n_new``、``n_big_slot``、
        ``small_w``）。

    Examples:
        >>> w, log = regime_build(score, size_headwind())  # doctest: +SKIP
    """
    pct_all = cs_pct(score)
    size = data.monthly("size")
    big_all = size.reindex(index=pct_all.index, columns=pct_all.columns) <= 2
    big_pct = pct_all.where(big_all).rank(axis=1, method="average")
    big_pct = big_pct.sub(0.5).div(big_pct.notna().sum(axis=1), axis=0)
    slots: set[str] = set()
    rows: dict[pd.Timestamp, dict[str, float]] = {}

    def decide_month(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        if len(pct) < min_n:
            return fallback_weights(s, min_n)
        head = bool(headwind.get(s.t, False))
        bp = big_pct.loc[s.t].reindex(pct.index)
        held = s.pre.index
        slots.intersection_update(held)
        in_slot = pct.index.isin(list(slots))
        hold_pct = pct.where(~in_slot, np.fmax(pct, bp))
        keep = pct[(hold_pct >= exit) & pct.index.isin(held)].index
        if head:
            new = pct[(bp >= enter_big) & ~pct.index.isin(held)].index
        else:
            new = pct[(pct >= enter) & ~pct.index.isin(held)].index
        chosen = keep.union(new)
        if len(chosen) < min_n:
            order = (bp + 1.0).fillna(pct) if head else pct
            rest = order.drop(chosen).sort_values(ascending=False)
            fill = rest.index[: min_n - len(chosen)]
            chosen = chosen.union(fill)
        entered = chosen.difference(held)
        if head:
            slots.update(bp.reindex(entered).dropna().index)
        tgt = pd.Series(1.0 / len(chosen), index=chosen)
        w = tgt if s.pre.empty else band_rebalance(tgt, s.pre, np.inf)
        rows[s.t] = {
            "headwind": float(head),
            "n_new": float(len(entered)),
            "n_big_slot": float(len(slots)),
            "small_w": float(w[bp.reindex(w.index).isna()].sum()),
        }
        return w

    weights = run_builder(decide_month)
    return weights, pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# コーヒーカン（t059）
# --------------------------------------------------------------------------------------

#: 判定に使うラグ（月）
COFFEE_LAGS: tuple[int, ...] = (0, 12, 24, 36, 48)


@lru_cache(maxsize=1)
def coffee_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """収益性（ROIC、金融は ROE）と売上成長（%）のパネルを返す。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (収益性（小数）、売上成長（%）)。スコア月 × 銘柄。

    Examples:
        >>> q, g = coffee_inputs()  # doctest: +SKIP
    """
    from .signals import gics

    mem = data.members()
    roic = data.mask_universe(data.core("roic_act"))
    roe = data.mask_universe(data.core("roe_act"))
    fin = (gics() // 1_000_000).reindex(index=mem.index, columns=mem.columns) == 40
    return roic.where(~fin, roe), data.mask_universe(data.core("sales_grw"))


def coffee_share(
    quality: pd.DataFrame,
    growth: pd.DataFrame | None,
    q_min: float = 0.15,
    g_min: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """直近 5 回の年次の判定の、合格の割合と、データのある回数を返す。

    Args:
        quality (pd.DataFrame): 月末 × 銘柄の収益性（小数）。
        growth (pd.DataFrame | None): 月末 × 銘柄の売上成長（%）。``None`` なら条件に入れない。
        q_min (float): 収益性の下限。
        g_min (float): 売上成長の下限（%）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (合格の割合（データが無ければ NaN）、データのある回数)。

    Examples:
        >>> idx = pd.date_range("2010-01-31", periods=13, freq=pd.offsets.MonthEnd())
        >>> q = pd.DataFrame({"a": [0.2] * 13, "b": [0.2] * 12 + [0.1]}, index=idx)
        >>> share, n = coffee_share(q, None)
        >>> share.iloc[-1].tolist(), n.iloc[-1].tolist()
        ([1.0, 0.5], [2.0, 2.0])
    """
    ok = quality.notna()
    hit = quality >= q_min
    if growth is not None:
        ok &= growth.notna()
        hit &= growth >= g_min
    passed = hit.astype(float).where(ok)
    stack = [passed.shift(k) for k in COFFEE_LAGS]
    n = sum(x.notna().astype(float) for x in stack)
    tot = sum(x.fillna(0.0) for x in stack)
    return tot / n.where(n > 0), n


def coffee_build(
    q_min: float = 0.15,
    g_min: float = 10.0,
    use_growth: bool = True,
    never_sell: bool = False,
    skip_expensive: float | None = None,
    min_n: int = config.MIN_HOLDINGS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """高い収益性と売上成長が続く銘柄を買い、合格の割合が半分を割るまで持つ（t059）。

    新規は等ウェイト、継続保有はドリフト。新規の資金が足りない月は、t031 と同じく、継続保有を先頭ロットの税の
    小さい順に切り詰めて作る（:func:`taxbuild.fund`）。

    Args:
        q_min (float): 収益性（ROIC、金融は ROE）の下限。
        g_min (float): 売上成長の下限（%）。
        use_growth (bool): 売上成長の条件を使うか。
        never_sell (bool): True なら、ユニバースから外れるまで売らない（診断）。
        skip_expensive (float | None): 益回り（``ep_act``）のパーセンタイルがこの値未満の銘柄を新規に買わない
            （診断。0.3 なら割高な 30%）。
        min_n (int): 最小銘柄数。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ウェイトと、月ごとの記録（``n_enter``、``n_pass``、``n_fill``）。

    Examples:
        >>> w, log = coffee_build()  # doctest: +SKIP
    """
    q, g = coffee_inputs()
    share, n_obs = coffee_share(q, g if use_growth else None, q_min, g_min)
    rank = cs_pct(q)
    if use_growth:
        rank = (rank + cs_pct(g)) / 2.0
    cheap = cs_pct(data.core("ep_act")) if skip_expensive is not None else None
    rows: dict[pd.Timestamp, dict[str, float]] = {}

    def decide_month(s: BuildState) -> pd.Series:
        sh = share.loc[s.t].reindex(s.members)
        no = n_obs.loc[s.t].reindex(s.members).fillna(0.0)
        need = 2.0 if s.t < pd.Timestamp("2010-01-01") else 3.0
        full = pd.Index(sh.index[(sh >= 1.0) & (no >= need)])
        held = s.pre.index.intersection(s.members)
        if never_sell:
            keep = held
        else:
            keep = held[(sh.reindex(held).fillna(1.0) >= 0.5).to_numpy()]
        new = full.difference(s.pre.index)
        if cheap is not None:
            ep = cheap.loc[s.t].reindex(new).fillna(0.0)
            new = new[(ep >= float(skip_expensive)).to_numpy()]
        chosen = keep.union(new)
        n_fill = 0
        if len(chosen) < min_n:
            order = pd.DataFrame({"s": sh, "r": rank.loc[s.t].reindex(s.members)})
            order = order.drop(chosen).dropna().sort_values(["s", "r"], ascending=False)
            fill = order.index[: min_n - len(chosen)]
            n_fill = len(fill)
            chosen = chosen.union(fill)
        if len(chosen) < min_n:
            return fallback_weights(s, min_n)
        rows[s.t] = {
            "n_enter": float(len(new)),
            "n_pass": float(len(full)),
            "n_fill": float(n_fill),
        }
        tgt = pd.Series(1.0 / len(chosen), index=chosen)
        if s.pre.empty:
            return tgt
        cont = tgt.index.intersection(s.pre.index)
        w, _ = fund(tgt, s.pre, first_lot_cost(s.book, s.t, cont))
        return band_rebalance(tgt, s.pre, np.inf) if w is None else w

    weights = run_builder(decide_month)
    return weights, pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# 族 (a′): 親の組み方と比べる
# --------------------------------------------------------------------------------------


def check_saved(trial: str, weights: pd.DataFrame, tol: float = 1e-9) -> float:
    """組み直したウェイトが、保存済みのトライのウェイトと一致するかを確かめる。

    Args:
        trial (str): トライ ID（例 ``"t032"``）。
        weights (pd.DataFrame): 組み直したウェイト。
        tol (float): 許す差。

    Returns:
        float: 差の絶対値の最大。

    Raises:
        AssertionError: 差が ``tol`` を超えるとき。

    Examples:
        >>> check_saved("t032", sleeve_build(score, 3)[0])  # doctest: +SKIP
        0.0
    """
    path = min(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl"))
    saved = pd.read_pickle(path)
    cols = saved.columns.union(weights.columns)
    a = saved.reindex(columns=cols).fillna(0.0)
    b = weights.reindex(index=saved.index, columns=cols).fillna(0.0)
    gap = float((a - b).abs().to_numpy().max())
    assert gap <= tol, f"{trial} の組み直しが保存済みと一致しない（差 {gap}）"
    return gap


_TASKS: dict[str, tuple[Builder, pd.DataFrame]] = {}


def _one_blas_thread() -> None:
    """子プロセスの行列計算（BLAS）を 1 スレッドにする（並列どうしで CPU を取り合わないように）。"""
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _build_task(key: str) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """:func:`build_many` の 1 単位（fork した子が、親の :data:`_TASKS` を使う）。"""
    fn, score = _TASKS[key]
    w, log = fn(score)
    return key, w, log


def build_many(
    tasks: dict[str, tuple[Builder, pd.DataFrame]], n_jobs: int = 6
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """複数の組み立てを、プロセスに分けて同時に走らせる（結果は 1 つずつ走らせたときと同じ）。

    Args:
        tasks (dict[str, tuple[Builder, pd.DataFrame]]): 名前 → (組み方, スコア)。
        n_jobs (int): プロセス数（1 なら逐次）。

    Returns:
        dict[str, tuple[pd.DataFrame, pd.DataFrame]]: 名前 → (ウェイト, 記録)。

    Examples:
        >>> build_many({"a": (tax_build, score)})["a"][0].shape  # doctest: +SKIP
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # 親で読み込んでから fork する（子は lru_cache を引き継ぐ）
    data.members(), data.benchmark(), data.returns("rtn"), liquidity(), data.fx()
    data.monthly("cap"), data.monthly("size"), resid_vol()
    _TASKS.clear()
    _TASKS.update(tasks)
    if n_jobs <= 1 or len(tasks) <= 1:
        res = [_build_task(k) for k in tasks]
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(
            min(n_jobs, len(tasks)), mp_context=ctx, initializer=_one_blas_thread
        ) as ex:
            res = list(ex.map(_build_task, tasks))
    _TASKS.clear()
    return {k: (w, log) for k, w, log in res}


def run_panel_fast(
    builders: dict[str, Builder],
    scores: dict[str, pd.DataFrame],
    base_builder: Builder,
    n_jobs: int = 6,
) -> tuple[dict[str, Evaluation], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """:func:`round5.run_panel` と同じ結果を、組み立てを並列にして返す（9 スコアには ``"main"`` を当てる）。

    Args:
        builders (dict[str, Builder]): 名前 → 組み方。``"main"`` が本命、ほかは t014 にだけ当てる。
        scores (dict[str, pd.DataFrame]): :func:`round5.load_scores` の結果。
        base_builder (Builder): 比べる相手の組み方。
        n_jobs (int): プロセス数。

    Returns:
        tuple: (評価、ウェイト、記録)。キーは :func:`round5.run_panel` と同じ。

    Examples:
        >>> evals, ws, logs = run_panel_fast({"main": b}, load_scores(), tax_build)  # doctest: +SKIP
    """
    tasks: dict[str, tuple[Builder, pd.DataFrame]] = {
        "t014_base": (base_builder, scores["t014"])
    }
    for name, fn in builders.items():
        tasks[f"t014_{name}"] = (fn, scores["t014"])
    for k in PANEL:
        tasks[f"{k}_base"] = (base_builder, scores[k])
        tasks[f"{k}_main"] = (builders["main"], scores[k])
    built = build_many(tasks, n_jobs)
    ws = {k: w for k, (w, _) in built.items()}
    logs = {k: log for k, (_, log) in built.items() if not k.endswith("_base")}
    return evaluate_many(ws, n_jobs=n_jobs), ws, logs


def run_child(
    trial: str,
    name: str,
    parent: str,
    summary: str,
    builders: dict[str, Builder],
    base_builder: Builder,
    out: Path,
) -> tuple[dict[str, object], dict[str, Evaluation], dict[str, pd.DataFrame]]:
    """族 (a′) のトライを走らせる: 10 スコアで親の組み方と比べ、判定し、t014 × 本命を記録する。

    Args:
        trial (str): トライ ID。
        name (str): フォルダ名の後半。
        parent (str): 親のトライ ID（t014 のスコアで組み直した親が、保存済みと一致するかを確かめる）。
        summary (str): results.csv の要約。
        builders (dict[str, Builder]): 名前 → 組み方。``"main"`` が本命。
        base_builder (Builder): 親の組み方。
        out (Path): 出力先。

    Returns:
        tuple: (判定の結果、評価、組み立ての記録)。

    Examples:
        >>> run_child("t055", "x", "t031", "...", {"main": b}, base, Path("out"))  # doctest: +SKIP
    """
    out.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    evals, ws, logs = run_panel_fast(builders, scores, base_builder)
    check_saved(parent, ws["t014_base"])
    table, verdict = decide(evals, ws, "main")
    table.to_csv(out / "panel.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)
    vt = variant_table(evals, ws, list(builders))
    vt.rename(index={"t014_base": f"{parent}_base"}).to_csv(
        out / f"variants_vs_{parent}.csv", float_format="%.4f"
    )
    print(vt.round(3).T.to_string(), flush=True)
    write_decision(verdict, out / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        trial,
        name,
        parent,
        summary,
        ws["t014_main"],
        out,
        variants={k: evals[f"t014_{k}"] for k in builders if k != "main"},
        score=scores["t014"],
    )
    return verdict, evals, logs


# --------------------------------------------------------------------------------------
# 族 (d): 2.5 億ドルの組み方として t032 に代わるか
# --------------------------------------------------------------------------------------


def net_monthly(ev: Evaluation, y: float = 1.0) -> pd.DataFrame:
    """税後超過（切り捨てた台帳）から 2.5 億ドルのインパクトを引いた月次の系列（``at_excess_net``）を返す。

    Args:
        ev (Evaluation): 評価。
        y (float): インパクトの係数の倍率（0.5 なら半分）。

    Returns:
        pd.DataFrame: ``at_excess_net`` の 1 列。

    Examples:
        >>> net_monthly(ev)["at_excess_net"].mean() * 1200  # doctest: +SKIP
    """
    m = ev.monthly
    return pd.DataFrame({"at_excess_net": m["at_excess_rs"] - y * m["impact"]})


def paired_net(new: Evaluation, base: Evaluation) -> dict[str, float]:
    """インパクトを引いた後の、同じ月どうしの差をまとめる。

    Args:
        new (Evaluation): 候補。
        base (Evaluation): 相手（t032 の組み方）。

    Returns:
        dict[str, float]: ``net``・``net_base``（2.5 億ドルのインパクト控除後、%/年）、``diff``・``diff_t``・``wins``、
        ``diff_half``（係数を半分にした差）、``diff_liq``（期末に全部売った税も引いた差）、``diff_gross``
        （インパクトを引く前の差）、``impact``・``impact_base``。

    Examples:
        >>> paired_net(ev_new, ev_base)["diff"]  # doctest: +SKIP
    """
    d = compare_monthly(net_monthly(new), net_monthly(base), "at_excess_net")
    half = compare_monthly(
        net_monthly(new, 0.5), net_monthly(base, 0.5), "at_excess_net"
    )
    nm, bm = new.metrics, base.metrics
    net = nm["dev_at_excess_rs"] - nm["dev_impact"]
    net_b = bm["dev_at_excess_rs"] - bm["dev_impact"]
    return {
        "net": net,
        "net_base": net_b,
        "diff": d["dev_diff_parent_net"],
        "diff_t": d["dev_diff_parent_net_t"],
        "wins": d["dev_sub_wins_net"],
        "diff_half": half["dev_diff_parent_net"],
        "diff_liq": (nm["dev_at_excess_rs_liq"] - nm["dev_impact"])
        - (bm["dev_at_excess_rs_liq"] - bm["dev_impact"]),
        "diff_gross": nm["dev_at_excess_rs"] - bm["dev_at_excess_rs"],
        "impact": nm["dev_impact"],
        "impact_base": bm["dev_impact"],
        "turnover": nm["dev_turnover"],
        "te": nm["dev_te"],
    }


def decide_d(
    main: dict[str, float],
    robust: pd.DataFrame,
    min_wins: int | None = None,
) -> dict[str, object]:
    """族 (d) の採用の条件を判定する。

    Args:
        main (dict[str, float]): 本命の :func:`paired_net`。
        robust (pd.DataFrame): 頑健さの確認（行 = ほかのスコアか近い閾値の版、列に ``diff``）。
        min_wins (int | None): ``robust`` で差が正であるべき数。``None`` なら全部。

    Returns:
        dict[str, object]: 条件ごとの値と合否、``adopted``。

    Examples:
        >>> m = {"diff": 1.0, "diff_t": 2.0, "wins": 3, "diff_liq": 0.5, "diff_half": 0.2, "net": 3, "net_base": 2}
        >>> decide_d(m, pd.DataFrame({"diff": [0.5, 0.4]}))["adopted"]
        True
    """
    need = len(robust) if min_wins is None else min_wins
    r_wins = int((robust["diff"] > 0).sum())
    r_mean = float(robust["diff"].mean())
    d1 = bool(main["diff"] > 0 and main["diff_t"] >= 1 and main["wins"] >= 2)
    d2 = bool(r_wins >= need and r_mean > 0)
    d3 = bool(main["diff_liq"] >= 0)
    d4 = bool(main["diff_half"] >= 0)
    ok = d1 and d2 and d3 and d4
    return {
        "net250": float(main["net"]),
        "net250_t032": float(main["net_base"]),
        "d1_vs_t032": d1,
        "diff": float(main["diff"]),
        "diff_t": float(main["diff_t"]),
        "wins": float(main["wins"]),
        "d2_robust": d2,
        "robust_wins": r_wins,
        "robust_n": len(robust),
        "robust_mean": r_mean,
        "d3_liq": d3,
        "diff_liq": float(main["diff_liq"]),
        "d4_half_impact": d4,
        "diff_half": float(main["diff_half"]),
        "adopted_as": "capacity" if ok else "none",
        "adopted": ok,
    }


def panel_net(
    evals: dict[str, Evaluation], name: str = "main"
) -> tuple[dict[str, float], pd.DataFrame]:
    """t014 と 9 スコアの :func:`paired_net` を、本命と頑健さの表に分けて返す。

    Args:
        evals (dict[str, Evaluation]): :func:`round5.run_panel` の評価（相手は t032 の組み方）。
        name (str): 本命の組み方の名前。

    Returns:
        tuple[dict[str, float], pd.DataFrame]: (t014 の差、9 スコアの差の表)。

    Examples:
        >>> main, robust = panel_net(evals)  # doctest: +SKIP
    """
    main = paired_net(evals[f"t014_{name}"], evals["t014_base"])
    rows = {k: paired_net(evals[f"{k}_{name}"], evals[f"{k}_base"]) for k in PANEL}
    return main, pd.DataFrame(rows).T.astype(float)


__all__ = [
    "CAPACITY_AUM",
    "ImpactSpec",
    "InfeasibleError",
    "build_many",
    "calibrated_ic",
    "check_saved",
    "coffee_build",
    "coffee_inputs",
    "coffee_share",
    "decide_d",
    "impact_build",
    "impact_coef",
    "net_monthly",
    "paired_net",
    "panel_net",
    "psu_flag",
    "psu_swap",
    "realized_slopes",
    "regime_build",
    "run_child",
    "run_panel_fast",
    "size_headwind",
    "solve_impact",
]
