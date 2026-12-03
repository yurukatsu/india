"""``comp_ew`` の Q5 の新規買いに夜間モメンタムのタイブレークをかけ、税控除後で評価するための小道具。

``experiments/daynight/04_tiebreak.ipynb`` から使う。``experiments/daynight/README.md`` の「使えるとすれば」の
検証: 大型・中型で 12−2 の夜間リターン（``on_12_2``）が高い銘柄は翌月に負け（区分内の五分位で −0.46%/月）、
``comp_ew`` を除いた残差 IC も −0.023 ある。これを、Q5 に**新しく入る**銘柄の選別だけに使う。

- :func:`segment_flag` は、区分（例: 大型・中型）の中でシグナルが上位 ``top_frac`` の銘柄に印を付ける。
- :func:`tiebreak_membership` は Q5 の組入を逐次計算する。前月から持っている銘柄は ``comp_ew`` の規則どおりに
  残し（売りの判断は変えない）、新規に入る銘柄のうち印の付いたものを外し、次に順位の高い印の無い銘柄で埋める。
  印が全て ``False`` なら ``alphaeval.quantile.quantile_membership`` と一致する。
- :func:`top_leg` は組入から等ウェイトの Q5 を作り、``alphaeval.compute_alpha_report`` と同じ規約で
  対ベンチマーク超過・税控除後の超過・回転率を返す（同じ組入なら同じ数字になる）。
- :func:`swap_spread` は、基準とタイブレーク後で保有の異なる銘柄（外した銘柄と代わりの銘柄）の翌月リターンの差。
- :func:`persistent_random_score` は、プラセボ用の持続するランダムなスコア（銘柄ごとの AR(1)）。

日付の規約は ``alphaeval`` と同じ: 組入・印はスコア月 ``t``、超過系列はリターン月 ``t+1`` に日付が付く。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from daynight_eval_tiebreak import segment_flag, tiebreak_membership, top_leg
        flag = segment_flag(on_12_2, size_seg <= 2, univ, top_frac=0.2)
        member = tiebreak_membership(comp, flag, univ, buffer=0.1)
        leg = top_leg(member, univ, bm, returns, schedule, cost_buy=0.0015, cost_sell=0.0025)
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from alphaeval.dates import ensure_datetime_index
from alphaeval.quantile import (
    portfolio_returns,
    rank_percentile,
    turnover,
    weight_portfolio,
)
from alphaeval.tax.ledger import simulate_after_tax
from alphaeval.tax.schedule import TaxSchedule


def segment_flag(
    signal: pd.DataFrame,
    segment: pd.DataFrame,
    universe: pd.DataFrame,
    top_frac: float = 0.2,
) -> pd.DataFrame:
    """区分の中でシグナルが上位 ``top_frac`` の銘柄に印を付ける。

    順位は各月、``universe`` に入っていて ``segment`` が ``True`` でシグナルのある銘柄の中で付ける
    （中央順位パーセンタイル :math:`(\\mathrm{rank}-0.5)/N \\ge 1 - \\mathrm{top\\_frac}`）。

    Args:
        signal (pd.DataFrame): 日付 × 銘柄のシグナル（高いほど印が付きやすい）。
        segment (pd.DataFrame): 日付 × 銘柄の bool（NaN は ``False`` 扱い）。
        universe (pd.DataFrame): ユニバース（非構成銘柄は NaN）。
        top_frac (float): 印を付ける割合（0 < top_frac ≤ 1）。

    Returns:
        pd.DataFrame: 日付 × 銘柄の bool（``signal`` と同じ形）。

    Raises:
        ValueError: ``top_frac`` が (0, 1] の外のとき。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> sig = pd.DataFrame({"A": [5.0], "B": [4.0], "C": [3.0], "D": [9.0]}, index=idx)
        >>> seg = pd.DataFrame({"A": [True], "B": [True], "C": [True], "D": [False]}, index=idx)
        >>> u = pd.DataFrame(1.0, index=idx, columns=sig.columns)
        >>> segment_flag(sig, seg, u, top_frac=1 / 3).iloc[0].to_dict()
        {'A': True, 'B': False, 'C': False, 'D': False}
    """
    if not 0 < top_frac <= 1:
        raise ValueError("top_frac は (0, 1] で指定してください")
    signal = ensure_datetime_index(signal)
    seg = (
        ensure_datetime_index(segment)
        .reindex(index=signal.index, columns=signal.columns)
        .fillna(False)
        .astype(bool)
    )
    u = ensure_datetime_index(universe).reindex(
        index=signal.index, columns=signal.columns
    )
    pct = rank_percentile(signal.where(seg & u.notna()))
    return (pct >= 1.0 - top_frac - 1e-12).fillna(False).astype(bool)


def tiebreak_membership(
    score: pd.DataFrame,
    flag: pd.DataFrame,
    universe: pd.DataFrame,
    n_quantiles: int = 5,
    buffer: float = 0.0,
    replace: bool = True,
    exclude_held: bool = False,
) -> pd.DataFrame:
    """最上位分位の組入を、新規の買いにだけ印による除外をかけて逐次計算する。

    各月 ``t`` で ``p`` を ``score`` のユニバース内の中央順位パーセンタイル、
    :math:`\\theta_{in} = 1 - 1/n`、:math:`\\theta_{out} = \\theta_{in} - \\mathrm{buffer}` とする。

    1. 維持: 前月の保有のうち :math:`p \\ge \\theta_{out}` の銘柄（``exclude_held=True`` なら印の付いた銘柄は外す）。
    2. 新規の候補: 前月に持っていない :math:`p \\ge \\theta_{in}` の銘柄。その数を ``k`` とする
       （``exclude_held=True`` かつ ``replace=True`` なら、印で外した保有の数も ``k`` に足す）。
    3. ``replace=True`` なら、維持に入らず印の無い銘柄を ``p`` の高い順に ``k`` 銘柄買う
       （印の付いた候補の代わりに、:math:`\\theta_{in}` を下回る銘柄も入りうる）。
       ``replace=False`` なら、新規の候補から印の付いた銘柄を除くだけ（保有数が減る）。

    印が全て ``False`` なら、通常分位（``buffer=0``）・バッファ付き分位と同じ組入になる。

    Args:
        score (pd.DataFrame): 日付 × 銘柄のスコア（高いほど良い）。
        flag (pd.DataFrame): 日付 × 銘柄の bool（``True`` = 新規に買わない。NaN は ``False``）。
        universe (pd.DataFrame): ユニバース（非構成銘柄は NaN）。
        n_quantiles (int): 分位数（最上位分位は上位 ``1/n_quantiles``）。
        buffer (float): バッファ幅 :math:`\\theta_{in} - \\theta_{out}`。
        replace (bool): 外した新規の買いを次の順位の銘柄で埋めるか。
        exclude_held (bool): 印の付いた保有も売るか（``False`` なら売りの判断は ``comp_ew`` のまま）。

    Returns:
        pd.DataFrame: 日付 × 銘柄の bool（``score`` の日付・列）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> s = pd.DataFrame({c: [float(v)] * 2 for c, v in zip("ABCDEFGHIJ", range(10, 0, -1))}, index=idx)
        >>> s.loc[idx[1], "B"] = 0.5  # B は 2 月に Q5 から落ち、C が新規に入る
        >>> u = pd.DataFrame(1.0, index=idx, columns=s.columns)
        >>> f = pd.DataFrame(False, index=idx, columns=s.columns)
        >>> m = tiebreak_membership(s, f, u)
        >>> sorted(m.columns[m.iloc[1]])
        ['A', 'C']
        >>> f.loc[idx[1], "C"] = True  # C を新規に買わない → D で埋める
        >>> m = tiebreak_membership(s, f, u)
        >>> sorted(m.columns[m.iloc[1]])
        ['A', 'D']
        >>> m = tiebreak_membership(s, f, u, replace=False)
        >>> sorted(m.columns[m.iloc[1]])
        ['A']
    """
    score = ensure_datetime_index(score)
    pct = rank_percentile(score, universe).to_numpy(dtype=float)
    fl = (
        ensure_datetime_index(flag)
        .reindex(index=score.index, columns=score.columns)
        .fillna(False)
        .astype(bool)
        .to_numpy()
    )
    theta_in = 1.0 - 1.0 / n_quantiles
    theta_out = theta_in - buffer
    held = np.zeros(pct.shape[1], dtype=bool)
    out = np.zeros(pct.shape, dtype=bool)
    for i in range(pct.shape[0]):
        p = pct[i]
        valid = ~np.isnan(p)
        stay = valid & (p >= theta_out)
        keep = held & stay
        n_dropped_flagged = 0
        if exclude_held:
            n_dropped_flagged = int((keep & fl[i]).sum())
            keep = keep & ~fl[i]
        entrants = valid & (p >= theta_in) & ~held
        if replace:
            k = int(entrants.sum()) + n_dropped_flagged
            cand = np.flatnonzero(valid & ~keep & ~fl[i])
            order = cand[np.argsort(-p[cand], kind="stable")]
            new = np.zeros_like(held)
            new[order[:k]] = True
        else:
            new = entrants & ~fl[i]
        held = keep | new
        out[i] = held
    return pd.DataFrame(out, index=score.index, columns=score.columns)


def top_leg(
    member: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark: pd.DataFrame,
    returns: Mapping[str, pd.DataFrame],
    tax_schedule: TaxSchedule | None = None,
    cost_buy: float = 0.0,
    cost_sell: float = 0.0,
    burn_in: int = 12,
    tax_kind: str | None = None,
) -> dict[str, pd.Series]:
    """組入から等ウェイトの Q5 を作り、``compute_alpha_report`` と同じ規約で超過系列を返す。

    Args:
        member (pd.DataFrame): 日付 × 銘柄の bool（:func:`tiebreak_membership` の戻り値）。
        universe (pd.DataFrame): ユニバース（組入をユニバース内に絞るのに使う）。
        benchmark (pd.DataFrame): ベンチマークウェイト。
        returns (Mapping[str, pd.DataFrame]): リターン種別 → 日付 × 銘柄のリターン。
        tax_schedule (TaxSchedule | None): 税率スケジュール（``None`` なら税控除後 = 税控除前）。
        cost_buy (float): 買付コスト率。
        cost_sell (float): 売却コスト率。
        burn_in (int): 先頭から除外する月数。
        tax_kind (str | None): 税シミュレーションに使うリターン種別（既定は最初のキー）。

    Returns:
        dict[str, pd.Series]: ``ew_excess_{kind}``・``after_tax_excess``（``tax_kind``）・``ret_{kind}``
        （以上はリターン月）、``turnover``（リバランス月、``compute_alpha_report`` の ``turnover`` と同じ）、
        ``n_holdings``（スコア月、バーンイン後）。

    Examples:
        >>> leg = top_leg(member, univ, bm, {"drtn": rtn}, india_tax_schedule())  # doctest: +SKIP
        >>> leg["after_tax_excess"].mean() * 12  # doctest: +SKIP
    """
    kinds = list(returns)
    tax_kind = tax_kind or kinds[0]
    m = ensure_datetime_index(member).fillna(False).astype(bool)
    u = ensure_datetime_index(universe).reindex(index=m.index, columns=m.columns)
    m = m & u.notna()
    w = weight_portfolio(m, "equal")
    out: dict[str, pd.Series] = {}
    for kind in kinds:
        r = returns[kind]
        ret = portfolio_returns(w, r)
        bm_ret = portfolio_returns(benchmark, r).reindex(ret.index)
        out[f"ret_{kind}"] = ret.iloc[burn_in:]
        out[f"ew_excess_{kind}"] = (ret - bm_ret).iloc[burn_in:]
    gross = out[f"ew_excess_{tax_kind}"]
    if tax_schedule is not None:
        tax = simulate_after_tax(
            w,
            returns[tax_kind],
            tax_schedule,
            cost_buy=cost_buy,
            cost_sell=cost_sell,
        )
        drag = (tax.monthly["r_gross"] - tax.monthly["r_net"]).iloc[1:]
        out["after_tax_excess"] = gross - drag.reindex(gross.index).fillna(0.0)
    else:
        out["after_tax_excess"] = gross.copy()
    out["turnover"] = turnover(w, returns[tax_kind]).iloc[burn_in:]
    out["n_holdings"] = m.sum(axis=1).iloc[burn_in:]
    return out


def persistent_random_score(
    like: pd.DataFrame, rho: float = 0.955, seed: int = 0
) -> pd.DataFrame:
    """銘柄ごとに独立な AR(1) のランダムなスコア（プラセボの印に使う）。

    :math:`z_{i,t} = \\rho z_{i,t-1} + \\sqrt{1-\\rho^2}\\,e_{i,t}`、:math:`z_{i,0} \\sim N(0,1)`。
    実際のシグナル（12−2 の累積など）は月ごとの順位がほとんど変わらないので、毎月独立な乱数の印では
    同じ銘柄を何か月も避けることが起きず、比較にならない。``rho`` を実際の順位の自己相関に合わせる。

    Args:
        like (pd.DataFrame): 形（日付 × 銘柄）を借りるパネル。
        rho (float): 月次の自己相関（0 ≤ rho < 1）。
        seed (int): 乱数シード。

    Returns:
        pd.DataFrame: ``like`` と同じ日付・列の標準正規の値。

    Raises:
        ValueError: ``rho`` が [0, 1) の外のとき。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=200, freq="M")
        >>> z = persistent_random_score(pd.DataFrame(index=idx, columns=range(300)), 0.9, seed=1)
        >>> z.shape
        (200, 300)
        >>> 0.85 < float(z.stack().groupby(level=1).apply(lambda s: s.autocorr()).mean()) < 0.92
        True
    """
    if not 0 <= rho < 1:
        raise ValueError("rho は [0, 1) で指定してください")
    rng = np.random.default_rng(seed)
    n_t, n_i = like.shape
    e = rng.standard_normal((n_t, n_i))
    z = np.empty((n_t, n_i))
    z[0] = e[0]
    s = np.sqrt(1.0 - rho**2)
    for t in range(1, n_t):
        z[t] = rho * z[t - 1] + s * e[t]
    return pd.DataFrame(z, index=like.index, columns=like.columns)


def swap_spread(
    base: pd.DataFrame,
    alt: pd.DataFrame,
    fwd: pd.DataFrame,
) -> pd.DataFrame:
    """タイブレーク後と基準とで保有が異なる銘柄の翌月リターン（等ウェイト）とその差。

    ``out`` は基準にあってタイブレーク後に無い銘柄、``in`` はその逆。どちらも**その月の保有の差**（ストック）で、
    その月に新しく入れ替えた件数（フロー）ではない（バッファ付きでは経路がずれるので、印の消えた銘柄も入りうる）。
    翌月リターンの欠損は ``alphaeval.quantile.portfolio_returns`` の既定と同じく 0 とみなす。

    Args:
        base (pd.DataFrame): 基準の組入（bool、日付 × 銘柄）。
        alt (pd.DataFrame): タイブレーク後の組入（bool）。
        fwd (pd.DataFrame): スコア月に日付を付けた翌月リターン（``alphaeval.panel.forward_returns``）。

    Returns:
        pd.DataFrame: スコア月 × ``["out", "in", "in−out", "n_out", "n_in", "sum_out", "sum_in"]``。
        ``out`` / ``in`` は月内の等ウェイト平均（差の無い月は NaN、件数は 0）、``sum_*`` は月内の合計。
        銘柄で加重した（月をまたいでプールした）差は ``sum_in.sum() / n_in.sum() − sum_out.sum() / n_out.sum()``。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> b = pd.DataFrame({"A": [True], "B": [True], "C": [False]}, index=idx)
        >>> a = pd.DataFrame({"A": [True], "B": [False], "C": [True]}, index=idx)
        >>> f = pd.DataFrame({"A": [0.0], "B": [-0.02], "C": [0.01]}, index=idx)
        >>> swap_spread(b, a, f).round(3).iloc[0].tolist()
        [-0.02, 0.01, 0.03, 1.0, 1.0, -0.02, 0.01]
    """
    base = ensure_datetime_index(base).fillna(False).astype(bool)
    alt = (
        ensure_datetime_index(alt)
        .reindex(index=base.index, columns=base.columns)
        .fillna(False)
        .astype(bool)
    )
    f = (
        ensure_datetime_index(fwd)
        .reindex(index=base.index, columns=base.columns)
        .fillna(0.0)
    )
    out_m, in_m = base & ~alt, alt & ~base
    res = pd.DataFrame(
        {
            "out": f.where(out_m).mean(axis=1),
            "in": f.where(in_m).mean(axis=1),
            "n_out": out_m.sum(axis=1).astype(float),
            "n_in": in_m.sum(axis=1).astype(float),
            "sum_out": f.where(out_m).sum(axis=1),
            "sum_in": f.where(in_m).sum(axis=1),
        }
    )
    res["in−out"] = res["in"] - res["out"]
    return res[["out", "in", "in−out", "n_out", "n_in", "sum_out", "sum_in"]]
