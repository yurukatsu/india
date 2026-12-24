"""t025 の上書き: 除外が決まった保有銘柄を発表の翌営業日に売ったときの、ポートフォリオ側の月次リターンと評価。

- :func:`deletion_returns`: 除外のイベントごとに、月次リターン ``R_{t,i}`` を
  ``R′ = (1 + R)(1 + B(S, d_t])(1 − 0.004) / (1 + r_i(S, d_t]) − 1`` に置き換えた表と、監査の表を返す。
  元の表は写してから書き換える（``data.returns`` のキャッシュは書き換えない）。表は全銘柄に共通。
- :func:`additions_returns`: 診断 (b) 用。新しく買う採用銘柄を、効力発生日 T（= 判断日）の翌営業日に買う
  （ポートフォリオごと）。
- :func:`exits_at_reviews`: 診断 (c) 用。見直し月の月末にユニバースから外れた銘柄すべて。
- :func:`build_monthly_exec` / :func:`evaluate_exec` / :func:`evaluate_many_exec`:
  ``common.evaluate`` の ``build_monthly`` / ``evaluate`` / ``evaluate_many`` の写し（損出しなし）。
  ポートフォリオのリターン・リバランス前のウェイト（インパクト）・3 つの税台帳には上書きした表を使い、
  BM とユニバース等ウェイトには元の ``data.returns("rtn")`` を使う。上書きしない表を渡せば、共通の
  ``evaluate`` と完全に一致する（``guards.py`` で確かめる）。
- :func:`finish_exec`: ``common.evaluate.finish_trial`` の手順の写し（``finish_trial`` は表を受け取れないため）。
- :func:`extra_sale_impact`: 条件 4 用。早めの売りごとに、``impact_series`` と同じ式のインパクトを 1 回分。

Examples:
    >>> rtn_port, audit = deletion_overlay()  # doctest: +SKIP
    >>> ev = evaluate_exec(weights, "t014_exec", rtn_port)  # doctest: +SKIP
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.quantile import portfolio_returns
from alphaeval.tax.ledger import TaxSimulationResult, simulate_after_tax
from auto_research.common import config, data
from auto_research.common.evaluate import (
    Evaluation,
    _sim_frame,
    check_weights,
    compare_monthly,
    drifted_weights,
    impact_series,
    liquidity,
    ls_reference,
    metrics_frame,
    record,
    save_outputs,
    trial_monthly,
    window_metrics,
)
from auto_research.common.ledger import simulate_after_tax_ext
from auto_research.t025_msci_deletion_exec import events as ev_mod

#: 置いた額に 1 回だけ払う、ETF・先物の往復のコスト
PARK_COST: float = 0.004
#: (S, d_t] の日次リターンの欠損の上限（これを超えると除外）
MAX_MISSING: int = 2
#: (d_{t−1}, d_t] の日次リターンの積み上げと月次リターンのずれの上限（これを超えると除外）
MAX_MONTH_GAP: float = 0.05
#: 本命のイベントの種類（小型株指数からの除外）
DEL_KIND: str = "small_del"
#: 診断 (b) のイベントの種類（採用）
ADD_KINDS: tuple[str, ...] = ("small_add", "std_add")
#: MSCI India のプロキシ（日次リターン）の列
BENCH_COL: str = "cw_msci"

#: 上書きした
APPLIED: str = "applied"
#: (S, d_t] の日次リターンの欠損が多すぎる
EXCL_MISSING: str = "excl_missing"
#: 日次の積み上げが月次リターンと合わない（月次リターンが欠損も含む）
EXCL_MISMATCH: str = "excl_mismatch"
#: 見直し月の日付が無い
NO_CALENDAR: str = "no_calendar"
#: S が前月の判断日より前
NOT_AFTER_PREV: str = "sell_not_after_prev"
#: t でまだユニバースの構成銘柄
MEMBER_AT_T: str = "member_at_t"
#: 診断 (b): 効力発生日が判断日ではない
NOT_AT_DECISION: str = "effective_not_decision_day"

#: 監査の表の列
AUDIT_COLUMNS: list[str] = [
    "t",
    "bid",
    "S",
    "T",
    "d_t",
    "d_prev",
    "R",
    "r_i",
    "B",
    "r_month",
    "n_missing",
    "avoided",
    "R_new",
    "status",
    "excluded",
]


def window_return(
    daily: pd.Series,
    days: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[float, int]:
    """``(start, end]`` の営業日の日次リターンを複利で積む（欠損の日は 0）。

    Args:
        daily (pd.Series): 日 → 日次リターン（小数）。営業日が無い銘柄は空でよい。
        days (pd.DatetimeIndex): 営業日（:func:`events.trading_days`）。
        start (pd.Timestamp): 区間の始まり（含まない）。
        end (pd.Timestamp): 区間の終わり（含む）。

    Returns:
        tuple[float, int]: 積んだリターンと、区間の営業日のうち欠損の日数。

    Examples:
        >>> days = pd.bdate_range("2020-01-01", periods=4)
        >>> s = pd.Series([0.5, 0.1, np.nan, 0.1], index=days)
        >>> r, n = window_return(s, days, days[0], days[-1])
        >>> round(r, 4), n
        (0.21, 1)
    """
    sel = days[(days > start) & (days <= end)]
    seg = daily.reindex(sel)
    n_missing = int(seg.isna().sum())
    r = float(np.prod(1.0 + seg.fillna(0.0).to_numpy()) - 1.0)
    return r, n_missing


def _cell(frame: pd.DataFrame, row: pd.Timestamp, col: str) -> float:
    """表の 1 つの値（行か列が無ければ NaN）。"""
    if row in frame.index and col in frame.columns:
        return float(frame.at[row, col])
    return np.nan


def deletion_returns(
    rtn: pd.DataFrame,
    ret_daily: pd.DataFrame,
    bench: pd.Series,
    events: pd.DataFrame,
    calendar: pd.DataFrame,
    members: pd.DataFrame,
    days: pd.DatetimeIndex,
    park_cost: float = PARK_COST,
    max_missing: int = MAX_MISSING,
    max_gap: float = MAX_MONTH_GAP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """除外のイベントの月次リターンを、早めに売って指数に置いた場合の値に置き換える。

    イベント (i, t) ごとに、次の順に確かめる。

    1. 見直し月 t の日付が ``calendar`` にある（無ければ ``no_calendar``）。
    2. ``S > d_prev``（でなければ ``sell_not_after_prev``）。
    3. i が月末 t にユニバースの外（でなければ ``member_at_t``）。
    4. (S, d_t] の日次リターンの欠損が ``max_missing`` 以下（でなければ ``excl_missing``）。
    5. (d_prev, d_t] の日次リターンの積み上げと ``R_{t,i}`` の差が ``max_gap`` 以下で、R が欠損でない
       （でなければ ``excl_mismatch``）。

    すべて満たせば ``R′ = (1 + R)(1 + B)(1 − park_cost) / (1 + r_i) − 1`` を書き込む（``applied``）。

    Args:
        rtn (pd.DataFrame): 月末 × 銘柄の月次リターン（``data.returns("rtn")``）。書き換えない。
        ret_daily (pd.DataFrame): 日 × 銘柄の日次リターン（``data.daily("ret")``）。
        bench (pd.Series): 日 → MSCI India のプロキシの日次リターン（``data.daily("index")["cw_msci"]``）。
        events (pd.DataFrame): 列 ``bid``・``known``（見直し月の月末）のイベント。
        calendar (pd.DataFrame): :func:`events.review_calendar` の日付（行 = 月末 t）。
        members (pd.DataFrame): 月末 × 銘柄のユニバースの構成（``data.members()``）。
        days (pd.DatetimeIndex): 営業日。
        park_cost (float): 置いた額に払うコスト。
        max_missing (int): (S, d_t] の欠損の上限。
        max_gap (float): 月の積み上げと月次リターンの差の上限。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 上書きした月次リターン（``rtn`` の写し）と、監査の表
        （列は :data:`AUDIT_COLUMNS`。``avoided`` = B − r_i、``excluded`` は 4・5 で外れた行）。

    Raises:
        ValueError: 同じ (銘柄, 月) のイベントが 2 つ以上あるとき。

    Examples:
        >>> rtn_port, audit = deletion_returns(rtn, ret, bench, dels, cal, members, days)  # doctest: +SKIP
        >>> audit["status"].value_counts()  # doctest: +SKIP
    """
    ev = events[["bid", "known"]].copy()
    ev["known"] = pd.DatetimeIndex(ev["known"]) + pd.offsets.MonthEnd(0)
    if ev.duplicated().any():
        raise ValueError("同じ (銘柄, 月) のイベントが複数あります")
    out = rtn.copy()
    rows = []
    for bid, t in ev.itertuples(index=False):
        t = pd.Timestamp(t)
        row: dict[str, object] = {c: np.nan for c in AUDIT_COLUMNS}
        row.update({"t": t, "bid": bid})
        if t not in calendar.index:
            row["status"] = NO_CALENDAR
            rows.append(row)
            continue
        c = calendar.loc[t]
        row.update({"S": c["S"], "T": c["T"], "d_t": c["d_t"], "d_prev": c["d_prev"]})
        if not bool(c["apply"]):
            row["status"] = NOT_AFTER_PREV
        elif bool(_cell(members, t, bid) == 1.0):
            row["status"] = MEMBER_AT_T
        else:
            daily_i = (
                ret_daily[bid] if bid in ret_daily.columns else pd.Series(dtype=float)
            )
            R = _cell(rtn, t, bid)
            r_i, n_miss = window_return(daily_i, days, c["S"], c["d_t"])
            b, _ = window_return(bench, days, c["S"], c["d_t"])
            r_m, _ = window_return(daily_i, days, c["d_prev"], c["d_t"])
            row.update(
                {
                    "R": R,
                    "r_i": r_i,
                    "B": b,
                    "r_month": r_m,
                    "n_missing": n_miss,
                    "avoided": b - r_i,
                }
            )
            if n_miss > max_missing:
                row["status"] = EXCL_MISSING
            elif not np.isfinite(R) or abs(r_m - R) > max_gap:
                row["status"] = EXCL_MISMATCH
            else:
                new = (1.0 + R) * (1.0 + b) * (1.0 - park_cost) / (1.0 + r_i) - 1.0
                out.at[t, bid] = new
                row["R_new"] = new
                row["status"] = APPLIED
        rows.append(row)
    audit = pd.DataFrame(rows, columns=AUDIT_COLUMNS)
    audit["excluded"] = audit["status"].isin([EXCL_MISSING, EXCL_MISMATCH])
    return out, audit


def additions_returns(
    weights: pd.DataFrame,
    rtn: pd.DataFrame,
    ret_daily: pd.DataFrame,
    events: pd.DataFrame,
    calendar: pd.DataFrame,
    days: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """診断 (b): 新しく買う採用銘柄を、効力発生日 T の翌営業日 T1 の終値で買う（1 日は現金）。

    対象は、採用のイベント (i, t) のうち、効力発生日 T が判断日 d_t と同じ月で、ポートフォリオが t で
    新しく買う（w_{t−1,i} = 0 かつ w_{t,i} > 0）銘柄。翌月のリターンを
    ``R′_{t+1,i} = (1 + R_{t+1,i}) / (1 + r_i(T, T1]) − 1`` にする。(T, T1] のリターンか R が欠損なら除外。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト（:func:`check_weights` 済み）。
        rtn (pd.DataFrame): 月末 × 銘柄の月次リターン（除外の上書きをした表でもよい）。書き換えない。
        ret_daily (pd.DataFrame): 日 × 銘柄の日次リターン。
        events (pd.DataFrame): 列 ``bid``・``known`` の採用のイベント。
        calendar (pd.DataFrame): :func:`events.review_calendar` の日付。
        days (pd.DatetimeIndex): 営業日。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: 上書きした月次リターン（``rtn`` の写し）と、監査の表
        （新しく買った行だけ。列 ``t``・``bid``・``weight``・``T``・``T1``・``R``・``g``・``R_new``・``status``）。

    Examples:
        >>> rtn_b, audit_b = additions_returns(w, rtn_port, ret, adds, cal, days)  # doctest: +SKIP
    """
    w = weights.copy()
    w.index = data.to_month_end(w.index)
    w = w.fillna(0.0)
    out = rtn.copy()
    rows = []
    ev = events[["bid", "known"]].drop_duplicates()
    for bid, t in ev.itertuples(index=False):
        t = pd.Timestamp(t) + pd.offsets.MonthEnd(0)
        prev = t - pd.offsets.MonthEnd(1)
        w_t = _cell(w, t, bid)
        w_prev = _cell(w, prev, bid)
        w_prev = 0.0 if not np.isfinite(w_prev) else w_prev
        if not (np.isfinite(w_t) and w_t > 0 and w_prev == 0):
            continue
        row: dict[str, object] = {"t": t, "bid": bid, "weight": w_t}
        if t not in calendar.index:
            row["status"] = NO_CALENDAR
            rows.append(row)
            continue
        c = calendar.loc[t]
        row.update({"T": c["T"], "T1": c["T1"]})
        if c["T"] != c["d_t"] or pd.isna(c["T1"]):
            row["status"] = NOT_AT_DECISION
            rows.append(row)
            continue
        nxt = t + pd.offsets.MonthEnd(1)
        R = _cell(rtn, nxt, bid)
        daily_i = ret_daily[bid] if bid in ret_daily.columns else pd.Series(dtype=float)
        g, n_miss = window_return(daily_i, days, c["T"], c["T1"])
        row.update({"R": R, "g": g})
        if n_miss > 0 or not np.isfinite(R):
            row["status"] = EXCL_MISSING
        else:
            new = (1.0 + R) / (1.0 + g) - 1.0
            out.at[nxt, bid] = new
            row["R_new"] = new
            row["status"] = APPLIED
        rows.append(row)
    cols = ["t", "bid", "weight", "T", "T1", "R", "g", "R_new", "status"]
    return out, pd.DataFrame(rows).reindex(columns=cols)


def exits_at_reviews(
    members: pd.DataFrame,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
    months: tuple[int, ...] = ev_mod.REVIEW_MONTHS,
) -> pd.DataFrame:
    """診断 (c): 見直し月の月末 t（``start`` < t ≤ ``end``）に、ユニバースから外れた銘柄すべて。

    Args:
        members (pd.DataFrame): 月末 × 銘柄のユニバースの構成（bool）。
        start (pd.Timestamp): この月末より後の見直し月から。
        end (pd.Timestamp): この月末以前の見直し月まで。
        months (tuple[int, ...]): 見直しの月。

    Returns:
        pd.DataFrame: 列 ``bid``・``known``（月末 t−1 に構成銘柄、月末 t に構成外）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])
        >>> m = pd.DataFrame({"a": [True, False, False], "b": [True, True, False]}, index=idx)
        >>> exits_at_reviews(m, pd.Timestamp("2015-01-31"), pd.Timestamp("2015-03-31")).values.tolist()
        [['a', Timestamp('2015-02-28 00:00:00')]]
    """
    m = members.copy()
    m.index = data.to_month_end(m.index)
    m = m.fillna(False).astype(bool)
    rows = []
    for t in m.index:
        if not (start < t <= end) or t.month not in months:
            continue
        prev = t - pd.offsets.MonthEnd(1)
        if prev not in m.index:
            continue
        left = m.loc[prev] & ~m.loc[t]
        rows += [{"bid": b, "known": t} for b in left[left].index]
    return pd.DataFrame(rows, columns=["bid", "known"])


def held_events(audit: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """監査の表に、前月末のウェイト w_{t−1,i}（``weight``）と t のウェイト（``w_t``）を付け、保有していた行を返す。

    Args:
        audit (pd.DataFrame): :func:`deletion_returns` の監査の表。
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト。

    Returns:
        pd.DataFrame: ``weight > 0`` の行（列 ``weight``・``w_t`` を足したもの）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
        >>> w = pd.DataFrame({"a": [0.02, 0.0], "b": [0.0, 0.0]}, index=idx)
        >>> a = pd.DataFrame({"t": [idx[1], idx[1]], "bid": ["a", "b"]})
        >>> held_events(a, w)[["bid", "weight"]].values.tolist()
        [['a', 0.02]]
    """
    w = weights.copy()
    w.index = data.to_month_end(w.index)
    w = w.fillna(0.0)
    prev = [pd.Timestamp(t) - pd.offsets.MonthEnd(1) for t in audit["t"]]
    w_prev = [
        np.nan_to_num(_cell(w, p, b)) for p, b in zip(prev, audit["bid"], strict=True)
    ]
    w_t = [
        np.nan_to_num(_cell(w, pd.Timestamp(t), b))
        for t, b in zip(audit["t"], audit["bid"], strict=True)
    ]
    out = audit.assign(weight=w_prev, w_t=w_t)
    return out[out["weight"] > 0].reset_index(drop=True)


def changed_cells(
    new: pd.DataFrame, old: pd.DataFrame
) -> set[tuple[pd.Timestamp, str]]:
    """2 つの同じ形の表で、値が違うセル（欠損の位置の違いも含む）の (行, 列) を返す。

    Args:
        new (pd.DataFrame): 比べる表。
        old (pd.DataFrame): 元の表（同じインデックス・列）。

    Returns:
        set[tuple[pd.Timestamp, str]]: 違うセルの (行, 列)。

    Raises:
        ValueError: 形（インデックスか列）が違うとき。

    Examples:
        >>> a = pd.DataFrame({"x": [1.0, np.nan]}, index=[0, 1])
        >>> sorted(changed_cells(a.assign(x=[2.0, np.nan]), a))
        [(0, 'x')]
    """
    if not (new.index.equals(old.index) and new.columns.equals(old.columns)):
        raise ValueError("表の形が違います")
    a = new.to_numpy(dtype=float)
    b = old.to_numpy(dtype=float)
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    rr, cc = np.nonzero(diff)
    return {(new.index[r], new.columns[c]) for r, c in zip(rr, cc, strict=True)}


def daily_inputs() -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """日次リターン・MSCI India のプロキシの日次リターン・営業日（封印つきの読み込み）。

    Returns:
        tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]: ``data.daily("ret")``、
        ``data.daily("index")["cw_msci"]``、営業日。

    Examples:
        >>> ret, bench, days = daily_inputs()  # doctest: +SKIP
    """
    ret = data.daily("ret")
    bench = data.daily("index")[BENCH_COL]
    return ret, bench, ev_mod.trading_days(ret)


def deletion_overlay(
    lag: int = ev_mod.SELL_LAG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """本命（``lag=9``）か診断 (a)（``lag=5``）の上書きした表を、封印つきのデータから作る。

    Args:
        lag (int): 売りの日を T の何営業日前にするか。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 上書きした月次リターン、監査の表、見直し月の日付。

    Examples:
        >>> rtn_port, audit, cal = deletion_overlay()  # doctest: +SKIP
    """
    rev, eff = ev_mod.load_events()
    ret, bench, days = daily_inputs()
    cal = ev_mod.review_calendar(ev_mod.effective_series(eff), days, lag)
    dels = rev[rev["kind"] == DEL_KIND]
    rtn_port, audit = deletion_returns(
        data.returns("rtn"), ret, bench, dels, cal, data.members(), days
    )
    return rtn_port, audit, cal


def coverage_overlay() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """診断 (c) の上書きした表（見直し月の月末にユニバースから外れた銘柄すべて、2009-02〜2021-11）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 上書きした月次リターン、監査の表、見直し月の日付
        （効力発生日の表に無い月は T = d_t）。

    Examples:
        >>> rtn_c, audit_c, cal_c = coverage_overlay()  # doctest: +SKIP
    """
    _, eff = ev_mod.load_events()
    ret, bench, days = daily_inputs()
    cal = ev_mod.review_calendar(
        ev_mod.proxy_effective_series(eff, days), days, ev_mod.SELL_LAG
    )
    exits = exits_at_reviews(data.members())
    rtn_c, audit = deletion_returns(
        data.returns("rtn"), ret, bench, exits, cal, data.members(), days
    )
    return rtn_c, audit, cal


def build_monthly_exec(
    weights: pd.DataFrame, rtn_port: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, TaxSimulationResult]]:
    """``common.evaluate.build_monthly``（損出しなし）の写し。ポートフォリオの側だけ ``rtn_port`` を使う。

    ``rtn_port`` を使うのは、ポートフォリオのリターン ``port``、リバランス前のウェイト（``max_w_pre`` と
    インパクト）、3 つの税台帳（``current``・``historical``・``reset``）。BM（``bm``）とユニバース等ウェイト
    （``ew``）は元の ``data.returns("rtn")`` を使う。

    Args:
        weights (pd.DataFrame): :func:`check_weights` 済みのウェイト。
        rtn_port (pd.DataFrame): ポートフォリオの側の月次リターン（月末 × 銘柄）。

    Returns:
        tuple[pd.DataFrame, dict[str, TaxSimulationResult]]: スコア月 × 系列と、3 つの税台帳。

    Examples:
        >>> monthly, sims = build_monthly_exec(check_weights(w), data.returns("rtn").copy())  # doctest: +SKIP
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

    port = by_score_month(portfolio_returns(weights, rtn_port))
    bm = by_score_month(portfolio_returns(bm_w, rtn))
    ew = by_score_month(portfolio_returns(ew_w, rtn))
    costs = (config.COST_BUY, config.COST_SELL)
    sims = {
        "current": simulate_after_tax(weights, rtn_port, config.tax_current(), *costs),
        "historical": simulate_after_tax(
            weights, rtn_port, config.tax_historical(), *costs
        ),
    }
    sims["reset"] = simulate_after_tax_ext(
        weights,
        rtn_port,
        config.tax_current(),
        *costs,
        rule=None,
        reset_at=config.EVAL_START,
    )
    cur = _sim_frame(sims["current"], idx)
    hist = _sim_frame(sims["historical"], idx)
    rs = _sim_frame(sims["reset"], idx)
    pre = drifted_weights(weights, rtn_port)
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


def evaluate_exec(
    weights: pd.DataFrame,
    name: str,
    rtn_port: pd.DataFrame,
    check: bool = True,
) -> Evaluation:
    """``common.evaluate.evaluate``（損出しなし）の写し。ポートフォリオの側だけ ``rtn_port`` を使う。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のリバランス後ウェイト。
        name (str): 戦略名。
        rtn_port (pd.DataFrame): ポートフォリオの側の月次リターン。
        check (bool): :func:`check_weights` で規約を確かめるか。

    Returns:
        Evaluation: 指標・月次系列・税台帳・ウェイト。

    Examples:
        >>> ev = evaluate_exec(w, "t014_exec", rtn_port)  # doctest: +SKIP
        >>> ev.metrics["dev_at_excess_rs"]  # doctest: +SKIP
    """
    if check:
        w = check_weights(weights)
    else:
        w = weights.copy()
        w.index = data.to_month_end(w.index)
        w = w.loc[data.score_months()].fillna(0.0)
        w = w.loc[:, (w != 0).any(axis=0)]
    monthly, sims = build_monthly_exec(w, rtn_port)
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


def _evaluate_light_exec(
    args: tuple[str, pd.DataFrame, pd.DataFrame],
) -> tuple[str, Evaluation]:
    """並列評価用: 税台帳とウェイトを落とした :func:`evaluate_exec` の結果を返す。"""
    name, w, rtn_port = args
    ev = evaluate_exec(w, name, rtn_port)
    return name, Evaluation(
        name=name,
        metrics=ev.metrics,
        monthly=ev.monthly,
        sims={},
        weights=pd.DataFrame(),
    )


def evaluate_many_exec(
    items: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    n_jobs: int = 4,
) -> dict[str, Evaluation]:
    """複数の (ウェイト, ポートフォリオの側の月次リターン) を並列に評価する（``evaluate_many`` の写し）。

    Args:
        items (dict[str, tuple[pd.DataFrame, pd.DataFrame]]): 名前 → (ウェイト, 月次リターン)。
        n_jobs (int): プロセス数（1 なら逐次）。共有の環境なので 4 以下にする。

    Returns:
        dict[str, Evaluation]: 名前 → 評価（``sims`` と ``weights`` は空）。

    Examples:
        >>> evs = evaluate_many_exec({"a": (w_a, rtn_port)}, n_jobs=1)  # doctest: +SKIP
    """
    # 親で読み込んでから fork する（子は lru_cache を引き継ぐ）
    data.universe(), data.benchmark(), data.returns("rtn"), liquidity(), data.fx()
    data.members()
    args = [(k, w, r) for k, (w, r) in items.items()]
    if n_jobs <= 1 or len(args) <= 1:
        return dict(_evaluate_light_exec(a) for a in args)
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(args)), mp_context=ctx) as ex:
        return dict(ex.map(_evaluate_light_exec, args))


def extra_sale_impact(
    weights: pd.DataFrame,
    pre: pd.DataFrame,
    sales: pd.DataFrame,
    aum_usd: float,
) -> pd.Series:
    """条件 4: 早めの売りのそれぞれに、``impact_series`` と同じ式のインパクトを 1 回分ずつ足した額（純資産比）。

    売った額は ``pre``（上書きした表でのリバランス前のウェイト）の (t, i) の値。σ と ADV は月末 t の値
    （``liquidity()``）、σ の欠損は月の中央値、ADV の欠損は上限の率（``impact_series`` と同じ）。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト（行と列の形だけ使う）。
        pre (pd.DataFrame): :func:`drifted_weights` のリバランス前のウェイト（上書きした表で計算したもの）。
        sales (pd.DataFrame): 列 ``t``・``bid`` の早めの売り（上書きを当てた保有銘柄）。
        aum_usd (float): 運用額（USD）。

    Returns:
        pd.Series: スコア月 t → 追加のインパクト（純資産比。売りの無い月は 0）。

    Examples:
        >>> extra_sale_impact(w, pre, held, 50e6).loc["2009-01-31":].mean() * 1200  # doctest: +SKIP
    """
    mask = pd.DataFrame(False, index=weights.index, columns=weights.columns)
    for t, b in sales[["t", "bid"]].itertuples(index=False):
        mask.at[pd.Timestamp(t), b] = True
    pre_x = pre.reindex(index=weights.index, columns=weights.columns).where(mask, 0.0)
    zero = pd.DataFrame(0.0, index=weights.index, columns=weights.columns)
    return impact_series(zero, pre_x, aum_usd=aum_usd)["impact"]


def finish_exec(
    trial: str,
    name: str,
    parent: str,
    summary: str,
    ev: Evaluation,
    out_dir: Path,
    variants: dict[str, Evaluation] | None = None,
    score: pd.DataFrame | None = None,
) -> Evaluation:
    """``common.evaluate.finish_trial`` の手順の写し（評価は済ませた ``ev`` を受け取る）。

    L/S の参考指標（``score`` を渡したとき）、親との月次の差（従来の台帳と、切り捨てた台帳）を足し、
    ``metrics.json``・``monthly.csv``・``weights.pkl``・``cumulative.png`` を保存し、``results.csv`` に記録する。

    Args:
        trial (str): トライ ID。
        name (str): 短い名前。
        parent (str): 親のトライ ID。
        summary (str): results.csv の ``summary``（末尾に（採用）/（不採用））。
        ev (Evaluation): :func:`evaluate_exec` の評価（指標をこの関数で書き足す）。
        out_dir (Path): 出力先。
        variants (dict[str, Evaluation] | None): 診断の変種の評価（``variants.csv`` に書く）。
        score (pd.DataFrame | None): スコア（L/S の参考指標に使う）。

    Returns:
        Evaluation: 指標を書き足した ``ev``。

    Examples:
        >>> finish_exec("t025", "x", "t014", "説明（不採用）", ev, OUT)  # doctest: +SKIP
    """
    if score is not None:
        ev.metrics.update(ls_reference(score))
    if parent != "-":
        base = trial_monthly(parent)
        ev.metrics.update(compare_monthly(ev.monthly, base))
        ev.metrics.update(compare_monthly(ev.monthly, base, "at_excess_rs"))
    save_outputs(ev, out_dir)
    record(trial, name, parent, summary, ev)
    if variants:
        table = metrics_frame({**variants, f"*{name}": ev})
        table.round(4).to_csv(out_dir / "variants.csv")
    keys = [
        "dev_at_excess_rs",
        "dev_at_excess_rs_t",
        "dev_tax_drag_rs",
        "dev_at_excess_rs_2009_13",
        "dev_at_excess_rs_2014_17",
        "dev_at_excess_rs_2018_21",
        "dev_diff_parent_rs",
        "dev_diff_parent_rs_t",
        "dev_sub_wins_rs",
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_diff_parent",
        "dev_diff_parent_t",
        "dev_sub_wins",
        "dev_pretax_excess",
        "dev_tax_drag",
        "dev_turnover",
        "dev_impact",
        "dev_te",
        "dev_n_hold",
        "dev_ex_vs_ew",
    ]
    print(pd.Series({k: ev.metrics.get(k, np.nan) for k in keys}).round(3).to_string())
    return ev
