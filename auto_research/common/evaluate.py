"""税後評価: ウェイトから主指標と補助指標を計算し、``results.csv`` に記録する。

主指標は **現行税率を全期間に当てはめた、税・コスト控除後の MSCI India 超過（%/年）**。

計算の流れ（スコア月 ``s`` に組んだウェイト ``w_s`` が月 ``s+1`` のリターンを得る）:

1. 税控除前: ``port(s) = Σ w_s · r_{s+1}``、``bm(s)`` は MSCI India プロキシ、``ew(s)`` はユニバース等ウェイト。
   ``gross_excess = port − bm``。
2. 税・コスト: ``alphaeval.simulate_after_tax``（FIFO ロット台帳、コスト 買 15bp / 売 25bp）を
   現行税率（主）と当時の税率（参考）で 2 回走らせる。台帳の行 ``s`` のコスト・税（``s`` のリバランス分）を
   **その判断をしたスコア月 ``s``** に付ける（従来の ``q5_construction.evaluate`` は 1 か月後ろに付けていた。
   開発期間と封印期間の境目をきれいに分けるため変えた。長い期間の平均はほぼ変わらない）。
   ``at_excess(s) = gross_excess(s) − (r_gross − r_net)_s``。
3. 期間: 開発期間 2009-01〜2021-12（スコア月）。2008 年は台帳の初期化に使い、評価しない。
   封印解除時は 2022-01〜2026-06 も計算する。
4. 補助指標: TE・IR、回転率、短期比率、清算時の税（期末の含み益に課税した場合）、インパクト
   （AUM 2.5 億ドル、平方根則）、アクティブシェア、BM 外ウェイト、ベータ、ユニバース EW 対比、
   最大ドローダウン、サブ期間など。

Examples:
    >>> from auto_research.common.evaluate import evaluate, record
    >>> ev = evaluate(weights, "t001_example")  # doctest: +SKIP
    >>> ev.metrics["dev_at_excess"]  # doctest: +SKIP
    >>> record("t001", "example", "-", "説明", ev)  # doctest: +SKIP
"""

from __future__ import annotations

import fcntl
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from alphaeval.quantile import portfolio_returns
from alphaeval.tax.ledger import TaxSimulationResult, simulate_after_tax

from . import config, data
from .fingerprint import input_tag
from .ledger import HarvestRule, simulate_after_tax_ext

#: results.csv の列（この順で書く）
RESULT_COLUMNS: list[str] = [
    "trial",
    "name",
    "parent",
    "updated",
    "summary",
    # 入力データの指紋（common/fingerprint.py。空なら第 10 ラウンドの訂正より前に計算した行）
    "input_tag",
    # 開発期間（主指標と分解）
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_at_excess_hist",
    "dev_pretax_excess",
    "dev_cost_drag",
    "dev_tax_drag",
    "dev_tax_drag_hist",
    "dev_at_excess_liq",
    "dev_impact",
    "dev_at_excess_net_impact",
    # リスクと形
    "dev_te",
    "dev_ir_at",
    "dev_beta",
    "dev_maxdd_at",
    "dev_worst12m_at",
    "dev_turnover",
    "dev_short_ratio",
    "dev_n_hold",
    "dev_max_w_pre",
    "dev_active_share",
    "dev_bm_out",
    "dev_liq_days",
    "dev_ex_vs_ew",
    "dev_ann_ret_at",
    "dev_bm_ret",
    "dev_ls_q5q1",
    "dev_ls_t",
    "dev_ic1",
    # サブ期間（税後超過）
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
    # 親トライとの差（月次の税後超過の差、第 3 ラウンドで追加）
    "dev_diff_parent",
    "dev_diff_parent_t",
    "dev_sub_wins",
    # 税の履歴を評価の初め（2009-01）で切り捨てた台帳（第 4 ラウンドで追加。:mod:`.ledger`）
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_tax_drag_rs",
    "dev_at_excess_rs_liq",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
    "dev_diff_parent_rs",
    "dev_diff_parent_rs_t",
    "dev_sub_wins_rs",
    # 封印期間（最後に埋める）
    "h_at_excess",
    "h_at_excess_t",
    "h_at_excess_hist",
    "h_pretax_excess",
    "h_cost_drag",
    "h_tax_drag",
    "h_at_excess_liq",
    "h_impact",
    "h_te",
    "h_ir_at",
    "h_turnover",
    "h_short_ratio",
    "h_n_hold",
    "h_maxdd_at",
    "h_ls_q5q1",
    "h_ic1",
]


@dataclass
class Evaluation:
    """:func:`evaluate` の結果。

    Attributes:
        name (str): 戦略名。
        metrics (dict[str, float]): 期間ごとの指標（キーの頭に ``dev_`` / ``h_``、サブ期間は末尾）。
        monthly (pd.DataFrame): スコア月 × 系列（``port`` ``bm`` ``ew`` ``gross_excess``
            ``at_excess`` ``at_excess_hist`` ``cost_drag`` ``tax_drag`` ``tax_drag_hist`` ``turnover``
            ``impact`` ``n_hold`` など）。
        sims (dict[str, TaxSimulationResult]): ``"current"`` / ``"historical"`` / ``"reset"``
            （現行税率で、税の履歴を ``EVAL_START`` で切り捨てた台帳）の税台帳。
        weights (pd.DataFrame): 評価したウェイト（スコア月 × 銘柄）。
    """

    name: str
    metrics: dict[str, float]
    monthly: pd.DataFrame
    sims: dict[str, TaxSimulationResult]
    weights: pd.DataFrame


def check_weights(
    weights: pd.DataFrame,
    max_weight: float = config.MAX_WEIGHT,
    min_holdings: int = config.MIN_HOLDINGS,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """ウェイトが規約（制約）を満たすかを確かめ、評価用に整える。

    規約: スコア月 ``BUILD_START``〜最終スコア月の全月があり、非負、合計 1、1 銘柄 ``max_weight`` 以下、
    保有 ``min_holdings`` 銘柄以上、ユニバース構成銘柄のみ。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のリバランス後ウェイト（非保有は 0 / NaN）。
        max_weight (float): 1 銘柄の上限。
        min_holdings (int): 保有銘柄数の下限。
        tol (float): 許容誤差。

    Returns:
        pd.DataFrame: 月末インデックス・非保有 0 のウェイト（評価期間に切り出し済み）。

    Raises:
        ValueError: 規約を満たさないとき（違反した月と内容を示す）。

    Examples:
        >>> w = check_weights(weights)  # doctest: +SKIP
    """
    w = weights.copy()
    w.index = data.to_month_end(w.index)
    w = w.sort_index().fillna(0.0)
    w = w.loc[(w.index >= config.BUILD_START) & (w.index <= config.last_score_month())]
    need = data.score_months()
    missing = need.difference(w.index)
    if len(missing):
        raise ValueError(
            f"ウェイトの無いスコア月があります: {list(missing[:5])} ほか {len(missing)} か月"
        )
    w = w.loc[need]
    w = w.loc[:, (w != 0).any(axis=0)]
    if (w < -tol).to_numpy().any():
        raise ValueError("負のウェイトがあります")
    sums = w.sum(axis=1)
    bad = sums[(sums - 1.0).abs() > tol]
    if len(bad):
        raise ValueError(f"合計が 1 でない月があります: {bad.head().to_dict()}")
    mx = w.max(axis=1)
    bad = mx[mx > max_weight + tol]
    if len(bad):
        raise ValueError(
            f"上限 {max_weight} を超える月があります: {bad.head().to_dict()}"
        )
    cnt = (w > 0).sum(axis=1)
    bad = cnt[cnt < min_holdings]
    if len(bad):
        raise ValueError(
            f"保有が {min_holdings} 銘柄未満の月があります: {bad.head().to_dict()}"
        )
    mem = data.members().reindex(index=w.index, columns=w.columns).fillna(False)
    out_of_univ = (w > 0) & ~mem
    if out_of_univ.to_numpy().any():
        d = out_of_univ.any(axis=1)
        raise ValueError(
            f"ユニバース外の銘柄にウェイトがある月があります: {list(d[d].index[:5])}"
        )
    return w


def drifted_weights(weights: pd.DataFrame, rtn: pd.DataFrame) -> pd.DataFrame:
    """リバランス直前のウェイト（前月のウェイトを当月のリターンでドリフトさせたもの）を返す。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のリバランス後ウェイト（非保有 0）。
        rtn (pd.DataFrame): 月 × 銘柄のリターン（欠損は 0 とみなす）。

    Returns:
        pd.DataFrame: ``weights`` と同じ形。行 ``t`` は ``w_{t-1}(1+r_t)/Σ``、最初の行は 0。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> w = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=idx)
        >>> r = pd.DataFrame({"A": [0.0, 1.0], "B": [0.0, 0.0]}, index=idx)
        >>> drifted_weights(w, r).iloc[1].round(4).tolist()
        [0.6667, 0.3333]
    """
    r = rtn.reindex(index=weights.index, columns=weights.columns).fillna(0.0).to_numpy()
    prev = weights.shift(1).fillna(0.0).to_numpy()
    grown = prev * (1.0 + r)
    tot = grown.sum(axis=1, keepdims=True)
    pre = np.divide(grown, tot, out=np.zeros_like(grown), where=tot > 0)
    return pd.DataFrame(pre, index=weights.index, columns=weights.columns)


@lru_cache(maxsize=1)
def liquidity() -> dict[str, pd.DataFrame]:
    """月末ごとの ADV（売買代金の直近 ``LIQ_WINDOW`` 営業日の中央値、INR）と日次ボラを返す。

    Returns:
        dict[str, pd.DataFrame]: ``"adv"``（INR）と ``"sigma"``（日次リターンの標準偏差）。
        どちらも月末 × 銘柄。

    Examples:
        >>> liq = liquidity()  # doctest: +SKIP
        >>> liq["adv"].loc["2015-06-30"].median() > 0  # doctest: +SKIP
        True
    """
    value = data.daily("value")
    ret = data.daily("ret").reindex(index=value.index, columns=value.columns)
    last_days = data.month_end_last_day(value.index)
    pos = value.index.get_indexer(last_days.to_numpy())
    v_arr = value.to_numpy(dtype=float)
    r_arr = ret.to_numpy(dtype=float)
    win = config.LIQ_WINDOW
    adv = np.full((len(pos), v_arr.shape[1]), np.nan)
    sig = np.full((len(pos), v_arr.shape[1]), np.nan)
    for k, p in enumerate(pos):
        lo = max(0, p - win + 1)
        vv = v_arr[lo : p + 1]
        rr = r_arr[lo : p + 1]
        ok_v = np.isfinite(vv).sum(axis=0) >= win // 3
        ok_r = np.isfinite(rr).sum(axis=0) >= win // 3
        with np.errstate(all="ignore"):
            adv[k] = np.where(ok_v, np.nanmedian(vv, axis=0), np.nan)
            sig[k] = np.where(ok_r, np.nanstd(rr, axis=0, ddof=1), np.nan)
    idx = last_days.index
    return {
        "adv": pd.DataFrame(adv, index=idx, columns=value.columns),
        "sigma": pd.DataFrame(sig, index=idx, columns=value.columns),
    }


def impact_series(
    weights: pd.DataFrame,
    pre: pd.DataFrame,
    aum_usd: float = config.AUM_USD,
    y: float = config.IMPACT_Y,
) -> pd.DataFrame:
    """平方根則のマーケットインパクト（純資産比）と、保有の ADV 日数を月ごとに返す。

    銘柄 ``i`` の売買額 ``T_i = |w_i − w⁻_i|·AUM``、インパクト率 ``Y·σ_i·√(T_i / ADV_i)``
    （上限 ``IMPACT_CAP``）。ADV が無い銘柄は上限の率、σ が無い銘柄は当月の中央値で補う。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のリバランス後ウェイト。
        pre (pd.DataFrame): :func:`drifted_weights` のリバランス前ウェイト。
        aum_usd (float): 運用資産（USD、全期間一定）。
        y (float): インパクト係数。

    Returns:
        pd.DataFrame: スコア月 × ``impact``（純資産比）・``liq_days``（保有額 / ADV の加重平均、日）。

    Examples:
        >>> impact_series(w, drifted_weights(w, rtn))  # doctest: +SKIP
    """
    liq = liquidity()
    adv = liq["adv"].reindex(index=weights.index, columns=weights.columns)
    sig = liq["sigma"].reindex(index=weights.index, columns=weights.columns)
    sig = sig.apply(lambda row: row.fillna(row.median()), axis=1)
    fxr = data.fx().reindex(weights.index).ffill().to_numpy()[:, None]
    trade = (weights - pre).abs().to_numpy()
    adv_usd = adv.to_numpy() / fxr
    with np.errstate(all="ignore"):
        part = np.where(adv_usd > 0, trade * aum_usd / adv_usd, np.inf)
        rate = np.minimum(config.IMPACT_CAP, y * sig.to_numpy() * np.sqrt(part))
    rate = np.where(trade > 0, np.nan_to_num(rate, nan=config.IMPACT_CAP), 0.0)
    impact = (trade * rate).sum(axis=1)
    w_arr = weights.to_numpy()
    with np.errstate(all="ignore"):
        days = np.where(adv_usd > 0, w_arr * aum_usd / adv_usd, np.nan)
    held = w_arr > 0
    liq_days = np.nansum(np.where(held, w_arr * days, 0.0), axis=1)
    return pd.DataFrame({"impact": impact, "liq_days": liq_days}, index=weights.index)


def _sim_frame(sim: TaxSimulationResult, index: pd.DatetimeIndex) -> pd.DataFrame:
    """税台帳の月次表から、スコア月（判断月）ごとの負担を取り出す。"""
    m = sim.monthly.reindex(index)
    return pd.DataFrame(
        {
            "drag": m["r_gross"] - m["r_net"],
            "cost_drag": m["r_gross"] - m["r_net_tc"],
            "tax_drag": m["r_net_tc"] - m["r_net"],
            "turnover": m["turnover"],
            "gain_short": m["gain_short"],
            "gain_long": m["gain_long"],
            "liq_tax": m["liquidation_tax"] / m["value"],
            "harvest_turnover": (
                m["harvest_value"] / m["value"]
                if "harvest_value" in m.columns
                else pd.Series(0.0, index=index)
            ),
        },
        index=index,
    )


def build_monthly(
    weights: pd.DataFrame,
    harvest: HarvestRule | None = None,
) -> tuple[pd.DataFrame, dict[str, TaxSimulationResult]]:
    """ウェイトからスコア月ごとの系列を作る（期間で切り出す前の全月）。

    税台帳は 3 つ: 主指標の ``current``（現行税率、2008-01 から続く台帳）、参考の ``historical``（当時の税率）、
    ``reset``（現行税率で、税の履歴を ``EVAL_START`` で切り捨てた台帳。:mod:`.ledger`）。

    Args:
        weights (pd.DataFrame): :func:`check_weights` 済みのウェイト。
        harvest (HarvestRule | None): 損出しの規則（3 つの台帳すべてに当てる）。``None`` なら損出しをしない。

    Returns:
        tuple[pd.DataFrame, dict[str, TaxSimulationResult]]: スコア月 × 系列と、3 つの税台帳。

    Examples:
        >>> monthly, sims = build_monthly(check_weights(weights))  # doctest: +SKIP
    """
    rtn = data.returns("rtn")
    idx = weights.index
    bm_w = data.benchmark().reindex(index=idx).fillna(0.0)
    mem = data.members().reindex(index=idx).fillna(False)
    ew_w = mem.astype(float).div(mem.sum(axis=1), axis=0)

    def by_score_month(x: pd.Series) -> pd.Series:
        y = x.copy()
        y.index = pd.DatetimeIndex(y.index) - pd.offsets.MonthEnd(1)
        return y.reindex(idx)

    port = by_score_month(portfolio_returns(weights, rtn))
    bm = by_score_month(portfolio_returns(bm_w, rtn))
    ew = by_score_month(portfolio_returns(ew_w, rtn))
    costs = (config.COST_BUY, config.COST_SELL)
    if harvest is None:
        sims = {
            "current": simulate_after_tax(weights, rtn, config.tax_current(), *costs),
            "historical": simulate_after_tax(
                weights, rtn, config.tax_historical(), *costs
            ),
        }
    else:
        sims = {
            "current": simulate_after_tax_ext(
                weights, rtn, config.tax_current(), *costs, rule=harvest
            ),
            "historical": simulate_after_tax_ext(
                weights, rtn, config.tax_historical(), *costs, rule=harvest
            ),
        }
    sims["reset"] = simulate_after_tax_ext(
        weights,
        rtn,
        config.tax_current(),
        *costs,
        rule=harvest,
        reset_at=config.EVAL_START,
    )
    cur = _sim_frame(sims["current"], idx)
    hist = _sim_frame(sims["historical"], idx)
    rs = _sim_frame(sims["reset"], idx)
    pre = drifted_weights(weights, rtn)
    imp = impact_series(weights, pre)
    bm_aligned = bm_w.reindex(
        columns=weights.columns.union(bm_w.columns), fill_value=0.0
    )
    w_aligned = weights.reindex(columns=bm_aligned.columns, fill_value=0.0)
    active_share = 0.5 * (w_aligned - bm_aligned).abs().sum(axis=1)
    in_bm = bm_aligned > 0
    bm_out = w_aligned.where(~in_bm, 0.0).sum(axis=1)
    gross_excess = port - bm
    monthly = pd.DataFrame(
        {
            "port": port,
            "bm": bm,
            "ew": ew,
            "gross_excess": gross_excess,
            "at_excess": gross_excess - cur["drag"],
            "at_excess_hist": gross_excess - hist["drag"],
            "net_ret": port - cur["drag"],
            "cost_drag": cur["cost_drag"],
            "tax_drag": cur["tax_drag"],
            "tax_drag_hist": hist["tax_drag"],
            "turnover": cur["turnover"],
            "gain_short": cur["gain_short"],
            "gain_long": cur["gain_long"],
            "liq_tax": cur["liq_tax"],
            "impact": imp["impact"],
            "liq_days": imp["liq_days"],
            "n_hold": (weights > 0).sum(axis=1).astype(float),
            "max_w": weights.max(axis=1),
            "max_w_pre": pre.max(axis=1),
            "active_share": active_share,
            "bm_out": bm_out,
            "at_excess_rs": gross_excess - rs["drag"],
            "tax_drag_rs": rs["tax_drag"],
            "liq_tax_rs": rs["liq_tax"],
            "harvest_turnover": cur["harvest_turnover"],
        },
        index=idx,
    )
    return monthly, sims


def _maxdd(x: pd.Series) -> float:
    """累和（%）の最大ドローダウンを返す。"""
    cum = x.cumsum() * 100
    peak = np.maximum.accumulate(np.r_[0.0, cum.to_numpy()])[1:]
    dd = cum.to_numpy() - peak
    return float(dd.min()) if len(dd) else np.nan


def window_metrics(
    monthly: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, float]:
    """1 つの期間（スコア月 ``[start, end]``）の指標を返す。単位は %/年・回/年・銘柄数など。

    Args:
        monthly (pd.DataFrame): :func:`build_monthly` の系列。
        start (pd.Timestamp): 最初のスコア月。
        end (pd.Timestamp): 最後のスコア月。

    Returns:
        dict[str, float]: ``at_excess``（主指標）ほかの指標。

    Examples:
        >>> window_metrics(monthly, config.EVAL_START, config.DEV_END)["at_excess"]  # doctest: +SKIP
    """
    m = monthly.loc[(monthly.index >= start) & (monthly.index <= end)]
    m = m[m["port"].notna() & m["bm"].notna()]
    n = len(m)
    if n == 0:
        return {}
    at = m["at_excess"]
    gross = m["gross_excess"]
    te = float(gross.std() * np.sqrt(12) * 100)
    te_at = float(at.std() * np.sqrt(12) * 100)
    at_ann = float(at.mean() * 1200)
    years = n / 12
    liq_end = float(m["liq_tax"].iloc[-1]) if pd.notna(m["liq_tax"].iloc[-1]) else 0.0
    gs = m["gain_short"].clip(lower=0).sum()
    gl = m["gain_long"].clip(lower=0).sum()
    var_b = float(m["bm"].var())
    impact = float(m["impact"].mean() * 1200)

    def geo(x: pd.Series) -> float:
        return float(((1 + x).prod() ** (12 / len(x)) - 1) * 100)

    return {
        "at_excess": at_ann,
        "at_excess_t": newey_west_t(at, config.NW_LAGS),
        "at_excess_hist": float(m["at_excess_hist"].mean() * 1200),
        "pretax_excess": float(gross.mean() * 1200),
        "cost_drag": float(m["cost_drag"].mean() * 1200),
        "tax_drag": float(m["tax_drag"].mean() * 1200),
        "tax_drag_hist": float(m["tax_drag_hist"].mean() * 1200),
        "at_excess_liq": at_ann - liq_end * 100 / years,
        "impact": impact,
        "at_excess_net_impact": at_ann - impact,
        "te": te,
        "ir_at": at_ann / te_at if te_at > 0 else np.nan,
        "beta": float(m["port"].cov(m["bm"]) / var_b) if var_b > 0 else np.nan,
        "maxdd_at": _maxdd(at),
        "worst12m_at": float(at.rolling(12).sum().min() * 100) if n >= 12 else np.nan,
        "turnover": float(m["turnover"].mean() * 12),
        "short_ratio": float(gs / (gs + gl)) if gs + gl > 0 else np.nan,
        "n_hold": float(m["n_hold"].mean()),
        "max_w_pre": float(m["max_w_pre"].max()),
        "active_share": float(m["active_share"].mean()),
        "bm_out": float(m["bm_out"].mean()),
        "liq_days": float(m["liq_days"].mean()),
        "ex_vs_ew": float((m["port"] - m["ew"]).mean() * 1200),
        "ann_ret_at": geo(m["net_ret"]),
        "bm_ret": geo(m["bm"]),
        "n_months": float(n),
        **_reset_metrics(m, years),
    }


def _reset_metrics(m: pd.DataFrame, years: float) -> dict[str, float]:
    """税の履歴を切り捨てた台帳の指標（``at_excess_rs`` などの列が無い古い系列では空）。"""
    if "at_excess_rs" not in m.columns:
        return {}
    rs = m["at_excess_rs"]
    rs_ann = float(rs.mean() * 1200)
    last = m["liq_tax_rs"].iloc[-1]
    liq_end = float(last) if pd.notna(last) else 0.0
    out = {
        "at_excess_rs": rs_ann,
        "at_excess_rs_t": newey_west_t(rs, config.NW_LAGS),
        "tax_drag_rs": float(m["tax_drag_rs"].mean() * 1200),
        "at_excess_rs_liq": rs_ann - liq_end * 100 / years,
    }
    if "harvest_turnover" in m.columns:
        out["harvest_turnover"] = float(m["harvest_turnover"].mean() * 12)
    return out


def evaluate(
    weights: pd.DataFrame,
    name: str,
    check: bool = True,
    harvest: HarvestRule | None = None,
) -> Evaluation:
    """ウェイトを税後で評価する。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のリバランス後ウェイト（``BUILD_START`` から最終スコア月まで）。
        name (str): 戦略名。
        check (bool): :func:`check_weights` で規約を確かめるか（False は参照用のベンチマークなどだけ）。
        harvest (HarvestRule | None): 損出しの規則（:mod:`.ledger`）。``None`` なら損出しをしない。

    Returns:
        Evaluation: 指標・月次系列・税台帳。

    Examples:
        >>> ev = evaluate(weights, "example")  # doctest: +SKIP
        >>> round(ev.metrics["dev_at_excess"], 2)  # doctest: +SKIP
    """
    if check:
        w = check_weights(weights)
    else:
        w = weights.copy()
        w.index = data.to_month_end(w.index)
        w = w.loc[data.score_months()].fillna(0.0)
        w = w.loc[:, (w != 0).any(axis=0)]
    monthly, sims = build_monthly(w, harvest)
    metrics: dict[str, float] = {}
    for k, v in window_metrics(monthly, config.EVAL_START, config.DEV_END).items():
        metrics[f"dev_{k}"] = v
    for label, (a, b) in config.SUB_PERIODS.items():
        sub = window_metrics(monthly, pd.Timestamp(a), pd.Timestamp(b))
        metrics[f"dev_at_excess_{label}"] = sub.get("at_excess", np.nan)
        metrics[f"dev_pretax_excess_{label}"] = sub.get("pretax_excess", np.nan)
        metrics[f"dev_at_excess_rs_{label}"] = sub.get("at_excess_rs", np.nan)
    if config.unsealed():
        for k, v in window_metrics(
            monthly, config.HOLDOUT_START, config.HOLDOUT_END
        ).items():
            metrics[f"h_{k}"] = v
    return Evaluation(name=name, metrics=metrics, monthly=monthly, sims=sims, weights=w)


def _evaluate_light(
    args: tuple[str, pd.DataFrame, HarvestRule | None],
) -> tuple[str, Evaluation]:
    """並列評価用: 税台帳とウェイトを落とした評価を返す。"""
    name, w, harvest = args
    ev = evaluate(w, name, harvest=harvest)
    return name, Evaluation(
        name=name,
        metrics=ev.metrics,
        monthly=ev.monthly,
        sims={},
        weights=pd.DataFrame(),
    )


def evaluate_many(
    weights: dict[str, pd.DataFrame],
    n_jobs: int = 8,
    harvest: HarvestRule | dict[str, HarvestRule | None] | None = None,
) -> dict[str, Evaluation]:
    """複数のウェイトを並列に評価する（変種のグリッド用。税台帳とウェイトは返さない）。

    Args:
        weights (dict[str, pd.DataFrame]): 名前 → ウェイト。
        n_jobs (int): プロセス数（1 なら逐次）。
        harvest (HarvestRule | dict[str, HarvestRule | None] | None): 損出しの規則。全部に同じ規則を当てるか、
            名前ごとに指定する（無い名前は損出しなし）。

    Returns:
        dict[str, Evaluation]: 名前 → 評価（``sims`` と ``weights`` は空）。

    Examples:
        >>> evs = evaluate_many({"a": w_a, "b": w_b})  # doctest: +SKIP
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # 親で読み込んでから fork する（子は lru_cache を引き継ぐ）
    data.universe(), data.benchmark(), data.returns("rtn"), liquidity(), data.fx()
    rules = harvest if isinstance(harvest, dict) else {k: harvest for k in weights}
    items = [(k, w, rules.get(k)) for k, w in weights.items()]
    if n_jobs <= 1 or len(items) <= 1:
        return dict(_evaluate_light(it) for it in items)
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(items)), mp_context=ctx) as ex:
        return dict(ex.map(_evaluate_light, items))


def metrics_frame(
    evals: dict[str, Evaluation], keys: list[str] | None = None
) -> pd.DataFrame:
    """複数の評価の指標を 1 つの表にまとめる。

    Args:
        evals (dict[str, Evaluation]): 名前 → 評価。
        keys (list[str] | None): 表に出す指標（既定は主な開発期間の指標）。

    Returns:
        pd.DataFrame: 行 = 名前、列 = 指標。

    Examples:
        >>> metrics_frame({"a": ev_a, "b": ev_b})  # doctest: +SKIP
    """
    keys = keys or [
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_pretax_excess",
        "dev_cost_drag",
        "dev_tax_drag",
        "dev_at_excess_hist",
        "dev_at_excess_liq",
        "dev_impact",
        "dev_te",
        "dev_ir_at",
        "dev_turnover",
        "dev_short_ratio",
        "dev_n_hold",
        "dev_max_w_pre",
        "dev_bm_out",
        "dev_ex_vs_ew",
        "dev_at_excess_2009_13",
        "dev_at_excess_2014_17",
        "dev_at_excess_2018_21",
        "dev_at_excess_rs",
        "dev_at_excess_rs_t",
        "dev_tax_drag_rs",
        "dev_at_excess_rs_liq",
        "dev_at_excess_rs_2009_13",
        "dev_at_excess_rs_2014_17",
        "dev_at_excess_rs_2018_21",
    ]
    rows = {
        name: {k: ev.metrics.get(k, np.nan) for k in keys} for name, ev in evals.items()
    }
    return pd.DataFrame(rows).T


def save_outputs(ev: Evaluation, out_dir: Path, figure: bool = True) -> None:
    """評価の結果をトライのフォルダに保存する。

    ``metrics.json``（指標）、``monthly.csv``（スコア月ごとの系列）、``weights.pkl``（git 管理外）、
    ``cumulative.png``（累積超過の図）を書く。

    Args:
        ev (Evaluation): 評価結果。
        out_dir (Path): 出力先（なければ作る）。
        figure (bool): 図を書くか。

    Returns:
        None

    Examples:
        >>> save_outputs(ev, Path("auto_research/t001_x/output"))  # doctest: +SKIP
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = {k: (None if pd.isna(v) else float(v)) for k, v in ev.metrics.items()}
    (out_dir / "metrics.json").write_text(
        json.dumps(clean, indent=2, ensure_ascii=False)
    )
    ev.monthly.to_csv(out_dir / "monthly.csv", float_format="%.6g")
    ev.weights.to_pickle(out_dir / "weights.pkl")
    if figure:
        plot_cumulative({ev.name: ev}, out_dir / "cumulative.png")


def plot_cumulative(evals: dict[str, Evaluation], path: Path) -> None:
    """税控除前・税後（現行税率）の MSCI India 超過の累和を図にする。

    Args:
        evals (dict[str, Evaluation]): 名前 → 評価。
        path (Path): 保存先の PNG。

    Returns:
        None

    Examples:
        >>> plot_cumulative({"a": ev}, Path("cum.png"))  # doctest: +SKIP
    """
    import japanize_matplotlib  # noqa: F401
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    end = config.last_score_month()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for name, ev in evals.items():
        m = ev.monthly.loc[config.EVAL_START : end]
        axes[0].plot(m.index, m["gross_excess"].cumsum() * 100, label=name)
        axes[1].plot(m.index, m["at_excess"].cumsum() * 100, label=name)
    axes[0].set_title("税控除前の MSCI India 超過（累和、%）")
    axes[1].set_title("税・コスト控除後（現行税率）の超過（累和、%）")
    for ax in axes:
        ax.axhline(0, color="grey", lw=0.8)
        ax.grid(alpha=0.3)
        if config.unsealed():
            ax.axvline(config.HOLDOUT_START, color="red", lw=0.8, ls="--")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def ls_reference(score: pd.DataFrame) -> dict[str, float]:
    """スコアのロング・ショート（参考）指標を返す。ポートフォリオの評価とは別に、シグナルそのものの強さを見る。

    - ``ls_q5q1``: ユニバース内 5 分位の最上位 − 最下位（等ウェイト、毎月リバランス、税・コスト控除前、%/年）。
    - ``ls_t``: その Newey–West t 値（ラグ 6）。
    - ``ic1``: 翌月リターンとの順位 IC の平均。

    ロングオンリーの判断には使わない（参考として併記する）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア（高いほど良い）。

    Returns:
        dict[str, float]: ``dev_ls_q5q1``、``dev_ls_t``、``dev_ic1``。封印解除時は ``h_ls_q5q1``、``h_ic1`` も。

    Examples:
        >>> ls_reference(data.core("roe_act"))["dev_ic1"]  # doctest: +SKIP
    """
    from alphaeval.quantile import quantile_analysis

    months = data.score_months()
    rtn = data.returns()
    q = quantile_analysis(
        score.reindex(index=months),
        rtn,
        data.universe().loc[months],
        n_quantiles=5,
        buffer=0.0,
    )
    spread = q.returns["spread"].copy()
    spread.index = spread.index - pd.offsets.MonthEnd(1)  # リターン月 → スコア月
    nxt = rtn.shift(-1).reindex(index=months)  # 行 t = 月 t+1 のリターン
    mem = data.members().reindex(index=months).fillna(False).astype(bool)
    sc = score.reindex(index=months, columns=mem.columns).where(mem)
    nx = nxt.reindex(columns=mem.columns).where(mem)
    ok = sc.notna() & nx.notna()
    ic = sc.where(ok).rank(axis=1).corrwith(nx.where(ok).rank(axis=1), axis=1)
    ic = ic.where(ok.sum(axis=1) >= 20)
    out: dict[str, float] = {}
    windows = [("dev", config.EVAL_START, config.DEV_END)]
    if config.unsealed():
        windows.append(("h", config.HOLDOUT_START, config.HOLDOUT_END))
    for prefix, start, end in windows:
        sp = spread.loc[start:end].dropna()
        out[f"{prefix}_ls_q5q1"] = float(sp.mean() * 12 * 100) if len(sp) else np.nan
        if prefix == "dev":
            out["dev_ls_t"] = (
                float(newey_west_t(sp, config.NW_LAGS)) if len(sp) else np.nan
            )
        out[f"{prefix}_ic1"] = float(ic.loc[start:end].mean())
    return out


def trial_monthly(trial: str) -> pd.DataFrame:
    """保存済みのトライの月次系列（``{trial}_*/output/monthly.csv``）を読む。

    Args:
        trial (str): トライ ID（例 ``"t014"``）。

    Returns:
        pd.DataFrame: スコア月 × 系列（:attr:`Evaluation.monthly` と同じ列）。

    Raises:
        FileNotFoundError: トライのフォルダか ``monthly.csv`` が無いとき。

    Examples:
        >>> trial_monthly("t014")["at_excess"].notna().any()  # doctest: +SKIP
        True
    """
    hits = sorted(config.AR_DIR.glob(f"{trial}_*/output/monthly.csv"))
    if not hits:
        raise FileNotFoundError(trial)
    return pd.read_csv(hits[0], index_col=0, parse_dates=True)


def compare_monthly(
    monthly: pd.DataFrame, base: pd.DataFrame, col: str = "at_excess"
) -> dict[str, float]:
    """2 つの戦略の月次の税後超過の差（``monthly − base``）を、開発期間で要約する。

    同じ月どうしの差を取るので、市場全体の動きが打ち消され、平均の差の t 値は 2 つの t 値の比較より
    ずっと鋭い。

    Args:
        monthly (pd.DataFrame): 新しい戦略の月次系列（``col`` 列）。
        base (pd.DataFrame): 比べる相手（親）の月次系列。
        col (str): 比べる列。``"at_excess"``（主指標）か ``"at_excess_rs"``（税の履歴を切り捨てた台帳）。
            後者では、返すキーの末尾に ``_rs`` が付く（``dev_diff_parent_rs`` など）。

    Returns:
        dict[str, float]: ``dev_diff_parent``（差の平均、%/年）、``dev_diff_parent_t``（Newey–West t）、
        ``dev_sub_wins``（3 つのサブ期間のうち差が正の数）。どちらかに ``col`` が無ければ空。

    Examples:
        >>> compare_monthly(ev.monthly, trial_monthly("t014"))  # doctest: +SKIP
        {'dev_diff_parent': 0.4, 'dev_diff_parent_t': 1.1, 'dev_sub_wins': 2.0}
    """
    if col not in monthly.columns or col not in base.columns:
        return {}
    d = (monthly[col] - base[col].reindex(monthly.index)).loc[
        config.EVAL_START : config.DEV_END
    ]
    d = d.dropna()
    if d.empty:
        return {}
    wins = sum(
        float(d.loc[pd.Timestamp(a) : pd.Timestamp(b)].mean() > 0)
        for a, b in config.SUB_PERIODS.values()
    )
    sfx = "" if col == "at_excess" else col.removeprefix("at_excess")
    return {
        f"dev_diff_parent{sfx}": float(d.mean() * 1200),
        f"dev_diff_parent{sfx}_t": float(newey_west_t(d, config.NW_LAGS)),
        f"dev_sub_wins{sfx}": wins,
    }


def compare_table(
    evals: dict[str, Evaluation], keys: list[str], parent: str
) -> pd.DataFrame:
    """変種の指標の表に、親トライとの月次の差（:func:`compare_monthly`）の列を足す。

    Args:
        evals (dict[str, Evaluation]): 名前 → 評価。
        keys (list[str]): 表に出す指標。
        parent (str): 比べる相手のトライ ID（保存済みの ``monthly.csv`` を使う）。

    Returns:
        pd.DataFrame: 行 = 名前、列 = 指標と ``dev_diff_parent``・``dev_diff_parent_t``・``dev_sub_wins``。

    Examples:
        >>> compare_table(evals, ["dev_at_excess"], "t014")  # doctest: +SKIP
    """
    base = trial_monthly(parent)
    diffs = {
        name: {
            **compare_monthly(ev.monthly, base),
            **compare_monthly(ev.monthly, base, "at_excess_rs"),
        }
        for name, ev in evals.items()
    }
    return metrics_frame(evals, keys).join(pd.DataFrame(diffs).T)


@contextmanager
def results_lock() -> Iterator[None]:
    """``results.csv`` の読み書きを、ほかのプロセスと排他にする。

    複数のトライを並行して回すと、ほぼ同時に終わったトライの書き込みが互いを上書きしうる。
    :func:`record` と :func:`update_columns` は読み込みから書き込みまでをこのロックの中で行う。
    ロックのファイルは ``cache/results.lock``（git 管理外）。

    Yields:
        None: ロックを持っている間だけ処理を続ける。

    Examples:
        >>> with results_lock():  # doctest: +SKIP
        ...     df = pd.read_csv(config.RESULTS_CSV)
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.CACHE_DIR / "results.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def update_columns(trial: str, values: dict[str, float]) -> None:
    """``results.csv`` の既存の行の一部の列だけを書き換える（再評価せずに参考指標を足すとき用）。

    Args:
        trial (str): トライ ID。
        values (dict[str, float]): 列名 → 値（:data:`RESULT_COLUMNS` にある列だけ）。

    Returns:
        None

    Raises:
        KeyError: 行が無いとき、または列が :data:`RESULT_COLUMNS` に無いとき。

    Examples:
        >>> update_columns("t001", {"dev_ic1": 0.03})  # doctest: +SKIP
    """
    bad = [k for k in values if k not in RESULT_COLUMNS]
    if bad:
        raise KeyError(bad)
    with results_lock():
        df = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str})
        df = df.reindex(columns=RESULT_COLUMNS)
        hit = df["trial"] == trial
        if not hit.any():
            raise KeyError(trial)
        for k, v in values.items():
            df.loc[hit, k] = round(float(v), 4) if pd.notna(v) else np.nan
        df.to_csv(config.RESULTS_CSV, index=False)


def finish_trial(
    trial: str,
    name: str,
    parent: str,
    summary: str,
    weights: pd.DataFrame,
    out_dir: Path,
    variants: dict[str, Evaluation] | None = None,
    score: pd.DataFrame | None = None,
    harvest: HarvestRule | None = None,
) -> Evaluation:
    """トライの定型処理: 評価・保存・results.csv への記録・主要指標の表示。

    Args:
        trial (str): トライ ID（例 ``t001``）。
        name (str): 短い名前。
        parent (str): 改良元のトライ ID（無ければ ``-``）。
        summary (str): 戦略と改良点の 1 行説明（results.csv の ``summary``）。
        weights (pd.DataFrame): 採用する構成のウェイト。
        out_dir (Path): 出力先（トライのフォルダの ``output``）。
        variants (dict[str, Evaluation] | None): 比べた変種の評価（``variants.csv`` に書く）。
        score (pd.DataFrame | None): 本命のスコア。渡すとロング・ショートの参考指標（:func:`ls_reference`）も記録する。
            ``parent`` のフォルダに ``monthly.csv`` があれば、親との月次の差（:func:`compare_monthly`）も記録する
            （主指標と、税の履歴を切り捨てた台帳の両方。後者は親の ``monthly.csv`` に ``at_excess_rs`` があるとき）。
        harvest (HarvestRule | None): 損出しの規則（:mod:`.ledger`）。``None`` なら損出しをしない。

    Returns:
        Evaluation: 採用した構成の評価。

    Examples:
        >>> finish_trial("t001", "x", "-", "説明", w, Path("auto_research/t001_x/output"))  # doctest: +SKIP
    """
    ev = evaluate(weights, name, harvest=harvest)
    if score is not None:
        ev.metrics.update(ls_reference(score))
    if parent != "-":
        try:
            base = trial_monthly(parent)
        except FileNotFoundError:
            base = None
        if base is not None:
            ev.metrics.update(compare_monthly(ev.monthly, base))
            ev.metrics.update(compare_monthly(ev.monthly, base, "at_excess_rs"))
    save_outputs(ev, out_dir)
    record(trial, name, parent, summary, ev)
    if variants:
        table = metrics_frame({**variants, f"*{name}": ev})
        table.round(4).to_csv(out_dir / "variants.csv")
    keys = [
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_pretax_excess",
        "dev_cost_drag",
        "dev_tax_drag",
        "dev_at_excess_hist",
        "dev_at_excess_liq",
        "dev_impact",
        "dev_te",
        "dev_ir_at",
        "dev_turnover",
        "dev_short_ratio",
        "dev_n_hold",
        "dev_bm_out",
        "dev_ex_vs_ew",
        "dev_at_excess_2009_13",
        "dev_at_excess_2014_17",
        "dev_at_excess_2018_21",
        "dev_diff_parent",
        "dev_diff_parent_t",
        "dev_sub_wins",
        "dev_at_excess_rs",
        "dev_at_excess_rs_t",
        "dev_tax_drag_rs",
        "dev_at_excess_rs_2009_13",
        "dev_at_excess_rs_2014_17",
        "dev_at_excess_rs_2018_21",
        "dev_diff_parent_rs",
        "dev_diff_parent_rs_t",
        "dev_sub_wins_rs",
    ]
    if config.unsealed():
        keys += [
            "h_at_excess",
            "h_at_excess_t",
            "h_pretax_excess",
            "h_tax_drag",
            "h_turnover",
        ]
    print(pd.Series({k: ev.metrics.get(k, np.nan) for k in keys}).round(3).to_string())
    return ev


def record(
    trial: str, name: str, parent: str, summary: str, ev: Evaluation
) -> pd.DataFrame:
    """トライの主な結果を ``results.csv`` に書く（同じ ``trial`` の行は置き換える）。

    Args:
        trial (str): トライ ID（例 ``t001``）。
        name (str): 短い名前（フォルダ名の後半）。
        parent (str): 改良元のトライ ID（無ければ ``-``）。
        summary (str): 戦略と改良点の 1 行説明。
        ev (Evaluation): 評価結果。

    Returns:
        pd.DataFrame: 書き込んだ後の results.csv の中身。

    Examples:
        >>> record("t001", "naive_mf", "-", "素朴なマルチファクター", ev)  # doctest: +SKIP
    """
    row: dict[str, object] = {c: np.nan for c in RESULT_COLUMNS}
    row.update(
        {
            "trial": trial,
            "name": name,
            "parent": parent,
            "updated": pd.Timestamp.today().strftime("%Y-%m-%d"),
            "summary": summary,
            "input_tag": input_tag(),
        }
    )
    for c in RESULT_COLUMNS[6:]:
        if c in ev.metrics:
            row[c] = (
                round(float(ev.metrics[c]), 4) if pd.notna(ev.metrics[c]) else np.nan
            )
    path = config.RESULTS_CSV
    with results_lock():
        if path.exists():
            df = pd.read_csv(path, dtype={"trial": str})
            if not config.unsealed():
                # 封印中は h_* 列を上書きしない（既に埋めた値を残す）
                prev = df[df["trial"] == trial]
                if len(prev):
                    for c in RESULT_COLUMNS:
                        if c.startswith("h_") and c in prev.columns:
                            row[c] = prev[c].iloc[0]
            df = df[df["trial"] != trial]
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        df = (
            df.reindex(columns=RESULT_COLUMNS)
            .sort_values("trial")
            .reset_index(drop=True)
        )
        df.to_csv(path, index=False)
    return df
