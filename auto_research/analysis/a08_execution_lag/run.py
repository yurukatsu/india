"""a08: 売買を月末の終値でなく L 営業日後に行った場合の、税前の BM 超過（開発期間）。

評価の規約は「スコア月の月末の終値で売買する」。超過の多くは流動性の低い小型株から来ているので、
月末の値で売買できる前提がどれだけ効いているかを測る。

- 日次リターン（``data.daily("ret")``）で、判断月 ``t`` のウェイト ``w_t`` を持つ期間を
  「``t`` の最終営業日から L 営業日後の引け」〜「翌月の最終営業日から L 営業日後の引け」とし、その間の
  銘柄の累積リターン ``R`` で ``Σ w_t R`` を計算する（期間中は売買しないので、買って持つのと同じ）。
- BM（MSCI India のウェイト）にも同じずれを当て、差を超過とする。L = 0 も同じ日次の計算でやり直し、
  ずれによる変化だけを見る。
- 日次データは封印で 2021-12-31 までなので、比べる期間はスコア月 2009-01〜2021-11。
- 税・コストは見ない（売買の量は L によらず同じ）。判定には使わない。

実行: ``uv run python -m auto_research.analysis.a08_execution_lag.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data

OUT = Path(__file__).resolve().parent / "output"
LAGS: tuple[int, ...] = (0, 1, 3, 5)
#: 比べる戦略（保存済みのウェイト）
TRIALS: tuple[str, ...] = ("t014", "t022", "t020", "t032", "t062")


def period_returns(
    daily: pd.DataFrame, months: pd.DatetimeIndex, lag: int
) -> pd.DataFrame:
    """判断月ごとに、ウェイトを持つ期間（L 営業日ずらす）の銘柄の累積リターンを返す。

    Args:
        daily (pd.DataFrame): 営業日 × 銘柄の日次リターン（欠損は 0 とみなす）。
        months (pd.DatetimeIndex): 判断月（月末）。
        lag (int): ずらす営業日数。

    Returns:
        pd.DataFrame: 判断月 × 銘柄の累積リターン。期間の終わりが日次データの外になる月は除く。

    Examples:
        >>> period_returns(data.daily("ret"), months, 1)  # doctest: +SKIP
    """
    days = daily.index
    logr = np.log1p(daily.fillna(0.0).to_numpy())
    cum = np.vstack([np.zeros((1, logr.shape[1])), np.cumsum(logr, axis=0)])
    out = {}
    for t in months:
        nxt = t + pd.offsets.MonthEnd(1)
        a = days.searchsorted(t, side="right") - 1  # t 以前の最終営業日
        b = days.searchsorted(nxt, side="right") - 1  # 翌月の最終営業日
        if a < 0 or days[b].to_period("M") != nxt.to_period("M"):
            continue
        if b + lag >= len(days):
            continue
        # 営業日 a+lag の引けから b+lag の引けまで（日 a+lag+1 〜 b+lag のリターン）
        out[t] = np.expm1(cum[b + lag + 1] - cum[a + lag + 1])
    return pd.DataFrame(out, index=daily.columns).T


def main() -> None:
    """戦略ごとの税前の超過を、ずらす営業日数ごとに計算する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    daily = data.daily("ret")
    months = data.score_months()
    months = months[(months >= config.EVAL_START) & (months <= config.DEV_END)]
    bm = data.benchmark().reindex(index=months).fillna(0.0)
    ws = {
        k: pd.read_pickle(min(config.AR_DIR.glob(f"{k}_*/output/weights.pkl")))
        for k in TRIALS
    }
    rows = {}
    series = {}
    for lag in LAGS:
        R = period_returns(daily, months, lag)
        idx = R.index
        bm_r = (bm.reindex(index=idx, columns=R.columns).fillna(0.0) * R).sum(axis=1)
        for k, w in ws.items():
            ww = w.reindex(index=idx, columns=R.columns).fillna(0.0)
            ex = (ww * R).sum(axis=1) - bm_r
            series[(k, lag)] = ex
    common = None
    for s in series.values():
        common = s.index if common is None else common.intersection(s.index)
    for (k, lag), s in series.items():
        s = s.reindex(common)
        base = series[(k, 0)].reindex(common)
        d = s - base
        rows[(k, lag)] = {
            "pretax_excess": float(s.mean() * 1200),
            "t": float(newey_west_t(s, config.NW_LAGS)),
            "diff_vs_lag0": float(d.mean() * 1200),
            "diff_t": float(newey_west_t(d, config.NW_LAGS)) if lag else np.nan,
            "months": float(len(s)),
        }
    table = pd.DataFrame(rows).T
    table.index.names = ["trial", "lag"]
    table.to_csv(OUT / "lag_table.csv", float_format="%.4f")
    print(table.round(3).to_string())
    # 参考: 月次の GEMLT リターンでの税前の超過（同じ月）との差
    ref = {}
    for k in TRIALS:
        m = pd.read_csv(
            min(config.AR_DIR.glob(f"{k}_*/output/monthly.csv")),
            index_col=0,
            parse_dates=True,
        )
        ref[k] = float(m["gross_excess"].reindex(common).mean() * 1200)
    pd.Series(ref, name="gemlt_gross_excess").to_csv(
        OUT / "gemlt_reference.csv", float_format="%.4f"
    )
    print(pd.Series(ref).round(3).to_string())


if __name__ == "__main__":
    main()
