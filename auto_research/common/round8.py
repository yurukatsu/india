"""第 8 ラウンドの部品: 最適化で組む、ボラティリティで大きさを決める、学び方を変える、新規上場の拒否。

仕様は ``README.md`` §13.2（走らせる前に書いた）。

- :func:`listing_age`: 日次の終値が初めて付いた日からの月数（t047）。
- :func:`total_vol` / :func:`resid_vol`: 月次のトータル・固有リターンの直近の標準偏差（t044、t043）。
- :func:`inverse_vol_sizer`: :func:`taxbuild.tax_build` の ``sizer`` に渡す、新規の大きさの決め方（t044）。
- :func:`optimize_build`: GEMLT と税・コストを入れた平均分散の最適化で組む（t043）。
- :func:`walkforward_custom`: 学習の重み（t045）・単調性の制約（t046）を入れた walk-forward。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config, data, ml
from .portfolio import BuildState, cs_pct, run_builder
from .taxbuild import first_lot_cost

#: 新規上場の拒否で、スコアのパーセンタイルを抑える上限（t040 と同じ）。
VETO_CAP = 0.85
#: 最適化の 1 銘柄の上限（保有 34 銘柄以上を保証する）。
OPT_CAP = 0.03
#: 最適化の結果で 0 にする小さいウェイト。
OPT_TINY = 0.001
#: 買い・売りのコスト（評価と同じ）。
BUY_COST = 0.0015
SELL_COST = 0.0025


# --------------------------------------------------------------------------------------
# 銘柄の属性
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def listing_age() -> pd.DataFrame:
    """スコア月ごとの、上場（日次の終値が初めて付いた日）からの月数。

    データの始まり（2003 年 1〜3 月）に既に終値がある銘柄は、上場の時期が分からないので 999 か月とする。
    終値がまだ無い銘柄は NaN。

    Returns:
        pd.DataFrame: 月末 × 銘柄の月数。

    Examples:
        >>> age = listing_age()  # doctest: +SKIP
        >>> (age.loc["2015-06-30"] < 24).sum()  # doctest: +SKIP
        12
    """
    close = data.daily("close")
    first = close.apply(lambda s: s.first_valid_index())
    old = first <= close.index.min() + pd.Timedelta(days=95)
    months = data.score_months()
    out = {}
    for b, d in first.items():
        if pd.isna(d):
            continue
        if old[b]:
            out[b] = pd.Series(999.0, index=months)
            continue
        age = (months.year - d.year) * 12 + (months.month - d.month)
        out[b] = pd.Series(np.where(age >= 0, age, np.nan), index=months, dtype=float)
    return pd.DataFrame(out)


def _rolling_std(kind: str, window: int, min_obs: int) -> pd.DataFrame:
    """月次リターン ``kind`` の、スコア月 t までの直近 ``window`` か月の標準偏差（年率）。

    Args:
        kind (str): ``"rtn"``（トータル）か ``"srtn"``（GEMLT 固有）。
        window (int): 月数。
        min_obs (int): 必要な観測数。

    Returns:
        pd.DataFrame: 月末 × 銘柄（年率、小数）。
    """
    r = data.returns(kind)
    r.index = data.to_month_end(r.index)
    return r.rolling(window, min_periods=min_obs).std() * np.sqrt(12.0)


@lru_cache(maxsize=4)
def total_vol(window: int = 36, min_obs: int = 12) -> pd.DataFrame:
    """月次トータルリターンの直近 ``window`` か月の標準偏差（年率）。

    Args:
        window (int): 月数。
        min_obs (int): 必要な観測数。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> total_vol().loc["2015-06-30"].median()  # doctest: +SKIP
        0.38
    """
    return _rolling_std("rtn", window, min_obs)


@lru_cache(maxsize=4)
def resid_vol(window: int = 36, min_obs: int = 12) -> pd.DataFrame:
    """GEMLT 固有リターンの直近 ``window`` か月の標準偏差（年率）。

    Args:
        window (int): 月数。
        min_obs (int): 必要な観測数。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> resid_vol().loc["2015-06-30"].median()  # doctest: +SKIP
        0.30
    """
    return _rolling_std("srtn", window, min_obs)


def inverse_vol_sizer(
    power: float = 1.0,
) -> Callable[[pd.Index, pd.Timestamp], pd.Series]:
    """新規組入の目標ウェイトを ``σ^(−power)`` に比例させる関数を返す（t044）。

    Args:
        power (float): ボラティリティの指数（1 なら 1/σ、2 なら 1/σ²、0.5 なら 1/√σ）。

    Returns:
        Callable[[pd.Index, pd.Timestamp], pd.Series]: (選んだ銘柄, 判断月) → 目標ウェイト（合計 1）。
        σ の無い銘柄はその月の選んだ銘柄の中央値で埋める。

    Examples:
        >>> sizer = inverse_vol_sizer(1.0)
        >>> w = sizer(pd.Index(["a", "b"]), pd.Timestamp("2015-06-30"))  # doctest: +SKIP
    """

    def sizer(chosen: pd.Index, t: pd.Timestamp) -> pd.Series:
        vol = total_vol()
        s = (
            vol.loc[t].reindex(chosen)
            if t in vol.index
            else pd.Series(np.nan, index=chosen)
        )
        med = float(s.median()) if s.notna().any() else 1.0
        s = s.fillna(med).clip(lower=0.05)
        raw = s ** (-power)
        return raw / float(raw.sum())

    return sizer


def listing_veto(score: pd.DataFrame, months: int) -> pd.DataFrame:
    """上場から ``months`` か月未満の銘柄のパーセンタイルを :data:`VETO_CAP` に抑える（t047）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        months (int): 新規上場とみなす月数。

    Returns:
        pd.DataFrame: 月末 × 銘柄のパーセンタイル（ユニバース内）。年齢の分からない銘柄は抑えない。

    Examples:
        >>> s = listing_veto(score, 24)  # doctest: +SKIP
    """
    pct = cs_pct(score)
    age = listing_age().reindex(index=pct.index, columns=pct.columns)
    young = age < months
    return pct.where(~young, np.minimum(pct, VETO_CAP))


# --------------------------------------------------------------------------------------
# 最適化で組む（t043）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OptSpec:
    """最適化の設定。

    Attributes:
        lam (float): 能動分散の重み（年率、小数² に掛ける）。
        ic (float): Grinold の式の IC（年率）。
        tax (bool): 売りに税の項を入れるか。
        cap (float): 1 銘柄の上限。
        te_max (float | None): 事前の TE の上限（年率、小数）。指定すると λ の罰則を使わず、能動分散 ≤
            ``te_max²`` の制約にする（t048）。
    """

    lam: float = 8.0
    ic: float = 0.08
    tax: bool = True
    cap: float = OPT_CAP
    te_max: float | None = None


@lru_cache(maxsize=512)
def _risk(t_int: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """GEMLT の当月のエクスポージャーと因子共分散（小数² 年率）。

    Args:
        t_int (int): 月（YYYYMM）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (銘柄 × 因子、因子 × 因子)。
    """
    s = data.store()
    x = s.exposure("GEMLT", t_int)
    f = s.factor_covariance("GEMLT", t_int)
    cols = [c for c in x.columns if c in f.index]
    return x[cols].astype(float), f.loc[cols, cols].astype(float) / 1e4


def alpha_from_pct(pct: pd.Series, omega: pd.Series, ic: float) -> pd.Series:
    """Grinold の式で、パーセンタイルから期待超過（年率）を作る。

    Args:
        pct (pd.Series): 銘柄 → パーセンタイル（0〜1）。
        omega (pd.Series): 銘柄 → 固有ボラティリティ（年率）。
        ic (float): IC。

    Returns:
        pd.Series: 銘柄 → ``ic × ω × z``（``z`` は正規分位点を標準化したもの）。

    Examples:
        >>> a = alpha_from_pct(pd.Series({"a": 0.9, "b": 0.1}), pd.Series({"a": 0.3, "b": 0.3}), 0.08)
        >>> bool(a["a"] > 0 > a["b"])
        True
    """
    z = pd.Series(norm.ppf(pct.clip(0.005, 0.995)), index=pct.index)
    sd = float(z.std())
    z = (z - z.mean()) / (sd if sd > 0 else 1.0)
    return ic * omega.reindex(pct.index) * z


def optimize_weights(
    alpha: pd.Series,
    omega: pd.Series,
    expo: pd.DataFrame,
    fcov: pd.DataFrame,
    bench: pd.Series,
    pre: pd.Series,
    tax: pd.Series,
    spec: OptSpec,
) -> pd.Series:
    """1 か月分の最適化を解く。

    ``max α'w − λ × (‖Lᵀ Xᵀ (w − b)‖² + Σ ω² (w − b)²) − c_b Σ buy − Σ (c_s + 税) sell``、
    ``w = pre + buy − sell``、``w ≥ 0``、``Σw = 1``、``w ≤ cap``。``spec.te_max`` を指定すると、λ の項の
    代わりに能動分散 ≤ ``te_max²`` の制約を付ける。

    Args:
        alpha (pd.Series): 銘柄 → 期待超過（年率）。この銘柄の集合で解く。
        omega (pd.Series): 銘柄 → 固有ボラティリティ（年率）。
        expo (pd.DataFrame): 銘柄 × 因子のエクスポージャー（無い銘柄は 0）。
        fcov (pd.DataFrame): 因子共分散（小数² 年率）。
        bench (pd.Series): 銘柄 → BM ウェイト（集合の中で合計 1）。
        pre (pd.Series): 銘柄 → ドリフト後の保有ウェイト（集合の外の保有は売る前提で、ここには入れない）。
        tax (pd.Series): 銘柄 → 1 単位売ったときの税（保有額比、損なら負）。
        spec (OptSpec): 設定。

    Returns:
        pd.Series: 銘柄 → ウェイト（合計 1、小さいものを 0 にする前）。

    Raises:
        RuntimeError: 解けないとき。

    Examples:
        >>> w = optimize_weights(alpha, omega, expo, fcov, bench, pre, tax, OptSpec())  # doctest: +SKIP
    """
    import cvxpy as cp

    names = alpha.index
    n = len(names)
    a = alpha.to_numpy()
    X = expo.reindex(names).fillna(0.0).to_numpy()
    F = fcov.to_numpy()
    evals, evecs = np.linalg.eigh((F + F.T) / 2.0)
    L = evecs * np.sqrt(np.clip(evals, 0.0, None))
    B = X @ L
    d = omega.reindex(names).to_numpy()
    b = bench.reindex(names).fillna(0.0).to_numpy()
    p = pre.reindex(names).fillna(0.0).to_numpy()
    tx = tax.reindex(names).fillna(0.0).to_numpy() if spec.tax else np.zeros(n)
    buy = cp.Variable(n, nonneg=True)
    sell = cp.Variable(n, nonneg=True)
    w = p + buy - sell
    act = w - b
    risk = cp.sum_squares(B.T @ act) + cp.sum_squares(cp.multiply(d, act))
    cost = BUY_COST * cp.sum(buy) + (SELL_COST + tx) @ sell
    cons = [w >= 0, cp.sum(w) == 1, w <= spec.cap, sell <= p]
    if spec.te_max is None:
        obj = a @ w - spec.lam * risk - cost
    else:
        obj = a @ w - cost
        cons.append(risk <= spec.te_max**2)
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        prob.solve(solver=cp.OSQP, eps_abs=1e-7, eps_rel=1e-7, max_iter=200000)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"最適化が解けない: {prob.status}")
    out = np.clip(p + buy.value - sell.value, 0.0, None)
    return pd.Series(out / out.sum(), index=names)


def optimize_build(
    score: pd.DataFrame, spec: OptSpec | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """毎月 :func:`optimize_weights` を解いて組む（t043）。

    対象はスコアのあるユニバースの構成銘柄。保有中でスコアの無い構成銘柄も、α = 0 で対象に入れる。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        spec (OptSpec | None): 設定（``None`` なら :class:`OptSpec` の既定）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコア月 × 銘柄のウェイトと、月ごとの記録
        （``n``、``n_new``、``ex_ante_te``、``alpha_port``、``tax_paid_est``）。

    Examples:
        >>> w, log = optimize_build(score)  # doctest: +SKIP
    """
    spec = spec or OptSpec()
    pct_all = cs_pct(score)
    omega_all = resid_vol()
    bm = data.benchmark()
    bm.index = data.to_month_end(bm.index)
    rows: dict[pd.Timestamp, dict[str, float]] = {}

    def decide(s: BuildState) -> pd.Series:
        pct = (
            pct_all.loc[s.t].dropna()
            if s.t in pct_all.index
            else pd.Series(dtype=float)
        )
        pct = pct[pct.index.isin(s.members)]
        held = s.pre[s.pre.index.isin(s.members)]
        expo, fcov = _risk(int(s.t.strftime("%Y%m")))
        names = pct.index.intersection(expo.index).union(held.index)
        om = (
            omega_all.loc[s.t].reindex(names)
            if s.t in omega_all.index
            else pd.Series(np.nan, index=names)
        )
        med = float(om.median()) if om.notna().any() else 0.3
        om = 0.5 * om.fillna(med) + 0.5 * med
        alpha = (
            alpha_from_pct(pct, om.reindex(pct.index), spec.ic)
            .reindex(names)
            .fillna(0.0)
        )
        bench = (
            bm.loc[s.t].reindex(names).fillna(0.0)
            if s.t in bm.index
            else pd.Series(0.0, index=names)
        )
        bench = bench / float(bench.sum()) if bench.sum() > 0 else bench
        tax = (
            first_lot_cost(s.book, s.t, held.index)
            if len(held)
            else pd.Series(dtype=float)
        )
        w = optimize_weights(alpha, om, expo, fcov, bench, held, tax, spec)
        kept = w[w >= OPT_TINY]
        if len(kept) >= config.MIN_HOLDINGS:
            w = kept / float(kept.sum())
        w = w[w > 0]
        X = expo.reindex(names).fillna(0.0)
        act = w.reindex(names).fillna(0.0) - bench
        fv = X.T.to_numpy() @ act.to_numpy()
        te2 = float(fv @ fcov.to_numpy() @ fv + ((om * act) ** 2).sum())
        sold = (held - w.reindex(held.index).fillna(0.0)).clip(lower=0.0)
        rows[s.t] = {
            "n": float(len(w)),
            "n_new": float(len(w.index.difference(held.index))),
            "ex_ante_te": float(np.sqrt(max(te2, 0.0))),
            "alpha_port": float((alpha.reindex(w.index) * w).sum()),
            "tax_paid_est": float((sold * tax.reindex(sold.index).fillna(0.0)).sum()),
        }
        return w

    weights = run_builder(decide, cap=spec.cap + 1e-9)
    return weights, pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# 学び方を変える（t045、t046）
# --------------------------------------------------------------------------------------


def recency_weight(half_life: float) -> Callable[[pd.Series], np.ndarray]:
    """学習の各行に ``0.5^(経過月 / half_life)`` の重みを付ける関数を返す（t045）。

    経過月は、その年の学習データの最後の形成月からの月数。

    Args:
        half_life (float): 半減期（月）。

    Returns:
        Callable[[pd.Series], np.ndarray]: 学習の目的変数（(月, 銘柄) が索引）→ 重み。

    Examples:
        >>> y = pd.Series([0.1, 0.2], index=pd.MultiIndex.from_tuples(
        ...     [(pd.Timestamp("2010-01-31"), "a"), (pd.Timestamp("2015-01-31"), "a")], names=["month", "bid"]))
        >>> recency_weight(60)(y).round(2).tolist()
        [0.5, 1.0]
    """

    def fn(tr: pd.Series) -> np.ndarray:
        m = tr.index.get_level_values("month")
        last = m.max()
        age = (last.year - m.year) * 12 + (last.month - m.month)
        return np.power(0.5, np.asarray(age, dtype=float) / half_life)

    return fn


def monotone_signs(X: pd.DataFrame, y: pd.Series, h: int, t_min: float) -> list[int]:
    """学習データだけで、各特徴量の単調性の制約の符号を決める（t046）。

    月ごとに特徴量と目的変数の順位相関を取り、平均と t 値（月数の平方根 × 平均 / 標準偏差を、目的変数が
    ``h`` か月重なる分 √h で割る）を出す。|t| ≥ ``t_min`` なら平均の符号、それ以外は 0。

    Args:
        X (pd.DataFrame): 学習の特徴量（(月, 銘柄) × 特徴量、パーセンタイル）。
        y (pd.Series): 学習の目的変数（同じ索引）。
        h (int): 目的変数の月数。
        t_min (float): 制約を付ける t 値の下限。

    Returns:
        list[int]: 特徴量の順の −1 / 0 / 1。

    Examples:
        >>> signs = monotone_signs(Xtr, ytr, 3, 3.0)  # doctest: +SKIP
    """
    df = X.copy()
    df["__y"] = y.to_numpy()
    month = df.index.get_level_values("month")
    rk = df.groupby(month).rank(pct=True)
    yr = rk.pop("__y")
    ics = []
    for _, g in rk.groupby(month):
        yy = yr.loc[g.index]
        ics.append(g.corrwith(yy))
    ic = pd.DataFrame(ics)
    t = ic.mean() / ic.std() * np.sqrt(ic.count()) / np.sqrt(h)
    sign = np.sign(ic.mean()).where(t.abs() >= t_min, 0.0)
    return [int(v) for v in sign.reindex(X.columns).fillna(0.0)]


def walkforward_custom(
    X: pd.DataFrame,
    y: pd.Series,
    h: int,
    model: str,
    sample_weight: Callable[[pd.Series], np.ndarray] | None = None,
    mono_t: float | None = None,
    seeds: tuple[int, ...] = ml.SEEDS,
) -> pd.DataFrame:
    """:func:`ml.walkforward` に、リッジの重みと LightGBM の単調性の制約を足した版。

    学び直しの時期・学習データの範囲・予測のパーセンタイル化は :func:`ml.walkforward` と同じ。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量。
        y (pd.Series): (月, 銘柄) → 目的変数。
        h (int): 目的変数の月数。
        model (str): ``"ridge"`` か ``"lgbm"``。
        sample_weight (Callable | None): 学習の行の重み（:func:`recency_weight`）。
        mono_t (float | None): LightGBM の単調性の制約を付ける t 値の下限。``None`` なら付けない。
        seeds (tuple[int, ...]): LightGBM の乱数種。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア（0〜1）。

    Examples:
        >>> s = walkforward_custom(X, y, 3, "lgbm", mono_t=3.0)  # doctest: +SKIP
    """
    from sklearn.linear_model import RidgeCV

    months = data.score_months()
    month_idx = X.index.get_level_values("month")
    ym = y.index.get_level_values("month")
    preds = []
    for year in sorted(set(months.year)):
        t_sel = pd.Timestamp(f"{year - 1}-12-31")
        last_formation = t_sel - pd.offsets.MonthEnd(h)
        tr = y.loc[(ym >= ml.TRAIN_START) & (ym <= last_formation)].sort_index()
        Xtr_df = X.reindex(tr.index)
        te_mask = (month_idx.year == year) & month_idx.isin(months)
        Xte = X.loc[te_mask]
        if Xte.empty:
            continue
        sw = sample_weight(tr) if sample_weight is not None else None
        if model == "ridge":
            reg = RidgeCV(alphas=np.logspace(0, 5, 11))
            reg.fit(
                np.nan_to_num(Xtr_df.to_numpy() - 0.5), tr.to_numpy(), sample_weight=sw
            )
            p = pd.Series(
                reg.predict(np.nan_to_num(Xte.to_numpy() - 0.5)), index=Xte.index
            )
            preds.append(p.groupby(level="month").rank(pct=True))
            print(f"  ridge {year}: train {len(tr):,}", flush=True)
            continue
        params = dict(ml.PARAMS)
        n_mono = 0
        if mono_t is not None:
            signs = monotone_signs(Xtr_df, tr, h, mono_t)
            n_mono = sum(1 for v in signs if v != 0)
            params.update(
                {
                    "monotone_constraints": signs,
                    "monotone_constraints_method": "intermediate",
                }
            )
        acc = pd.Series(0.0, index=Xte.index)
        for seed in seeds:
            reg = lgb.LGBMRegressor(objective="regression", random_state=seed, **params)
            reg.fit(Xtr_df.to_numpy(), tr.to_numpy(), sample_weight=sw)
            p = pd.Series(reg.predict(Xte.to_numpy()), index=Xte.index)
            acc += p.groupby(level="month").rank(pct=True) / len(seeds)
        preds.append(acc)
        print(f"  lgbm {year}: train {len(tr):,}, monotone {n_mono}", flush=True)
    return pd.concat(preds).unstack("bid")


__all__ = [
    "VETO_CAP",
    "OptSpec",
    "alpha_from_pct",
    "config",
    "inverse_vol_sizer",
    "listing_age",
    "listing_veto",
    "monotone_signs",
    "optimize_build",
    "optimize_weights",
    "recency_weight",
    "resid_vol",
    "total_vol",
    "walkforward_custom",
]
