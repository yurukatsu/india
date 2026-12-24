"""a07: t014 の税の出どころ（売りの理由・保有期間別）を、切り捨てた台帳で分ける。

台帳（:func:`auto_research.common.ledger.simulate_after_tax_ext`、``reset_at=EVAL_START``）のロット単位の
実現損益（``realized``）を、開発期間（スコア月 2009-01〜2021-12）について、売った理由で分ける。

| 理由 | 判定（判断月 ``t``、銘柄 ``i``） |
| --- | --- |
| exit_rank | ``w_t(i) = 0`` でユニバース内（順位が下がって全部売った） |
| exit_dropped | ``w_t(i) = 0`` でユニバース外（外れて全部売った） |
| trim_cap | ``0 < w_t(i) < w⁻_t(i)`` で ``w_t(i)`` が 5% の上限 |
| trim_funding | ``0 < w_t(i) < w⁻_t(i)`` で上限でない（新規の買いの資金を作る切り詰め） |
| prorata | ``w_t(i) ≥ w⁻_t(i)``（組み方は売らないが、前月の税とコストの支払いで台帳が全銘柄を少しずつ売る） |

``w⁻`` はドリフト後のウェイト（:func:`auto_research.common.evaluate.drifted_weights`）。税は年度内の通算・
繰越を経てかかるので、ロットごとには決まらない。ここでは近似として、ロットの損益 × その区分の税率
（短期 23.92%、長期 14.95%、損は負）を足して割合を出す。

実行: ``uv run python -m auto_research.analysis.a07_tax_sources.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import drifted_weights
from auto_research.common.ledger import simulate_after_tax_ext

OUT = Path(__file__).resolve().parent / "output"
RATES = {"S": 0.2392, "L": 0.1495}
#: 保有月数の区切り
BUCKETS = [-1, 3, 6, 9, 12, 18, 24, 1000]


def classify(
    realized: pd.DataFrame,
    weights: pd.DataFrame,
    pre: pd.DataFrame,
    members: pd.DataFrame,
) -> pd.Series:
    """実現損益の各行に、売った理由を付ける。

    Args:
        realized (pd.DataFrame): 台帳の ``realized``（``date``・``code`` の列）。
        weights (pd.DataFrame): リバランス後のウェイト。
        pre (pd.DataFrame): ドリフト後のウェイト。
        members (pd.DataFrame): ユニバース構成（真偽）。

    Returns:
        pd.Series: 行 → 理由（モジュールの説明の表）。

    Examples:
        >>> classify(sim.realized, w, pre, data.members())  # doctest: +SKIP
    """
    idx = pd.MultiIndex.from_arrays([realized["date"], realized["code"]])
    w = weights.stack().reindex(idx).fillna(0.0).to_numpy()
    p = pre.stack().reindex(idx).fillna(0.0).to_numpy()
    m = members.stack().reindex(idx).fillna(False).astype(bool).to_numpy()
    cap = w >= config.MAX_WEIGHT - 1e-9
    out = np.where(
        w <= 0,
        np.where(m, "exit_rank", "exit_dropped"),
        np.where(
            w < p * (1 - 1e-9), np.where(cap, "trim_cap", "trim_funding"), "prorata"
        ),
    )
    return pd.Series(out, index=realized.index)


def main() -> None:
    """t014 の税の出どころの表を作る。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    w = pd.read_pickle(min(config.AR_DIR.glob("t014_*/output/weights.pkl")))
    rtn = data.returns("rtn")
    sim = simulate_after_tax_ext(
        w,
        rtn,
        config.tax_current(),
        config.COST_BUY,
        config.COST_SELL,
        reset_at=config.EVAL_START,
    )
    r = sim.realized
    r = r[(r["date"] >= config.EVAL_START) & (r["date"] <= config.DEV_END)].copy()
    pre = drifted_weights(w, rtn)
    r["reason"] = classify(r, w, pre, data.members())
    r["tax"] = r["gain"] * r["class"].map(RATES)
    r["months"] = r["holding_days"] / 30.4375
    r["bucket"] = pd.cut(r["months"], BUCKETS)

    by_reason = r.groupby("reason").agg(
        gain=("gain", "sum"),
        tax=("tax", "sum"),
        gain_short=("gain", lambda g: g[r.loc[g.index, "class"] == "S"].sum()),
        gain_long=("gain", lambda g: g[r.loc[g.index, "class"] == "L"].sum()),
        n=("gain", "size"),
    )
    by_reason["tax_share"] = by_reason["tax"] / by_reason["tax"].sum()
    by_reason.to_csv(OUT / "by_reason.csv", float_format="%.4f")
    print(by_reason.round(3).to_string())

    by_age = r.groupby(["bucket", "class"], observed=True).agg(
        gain=("gain", "sum"), tax=("tax", "sum"), n=("gain", "size")
    )
    by_age["tax_share"] = by_age["tax"] / r["tax"].sum()
    by_age.to_csv(OUT / "by_age.csv", float_format="%.4f")
    print(by_age.round(3).to_string())

    st = r[r["class"] == "S"]
    near = st[st["months"] > 9]
    cross = (near.groupby("reason")["gain"].sum() / st["gain"].sum()).rename(
        "share_of_short_gain_9_12m"
    )
    cross.to_csv(OUT / "short_gain_9_12m_by_reason.csv", float_format="%.4f")
    print(cross.round(3).to_string())

    wd, pd_ = (
        w.loc[config.EVAL_START : config.DEV_END],
        pre.loc[config.EVAL_START : config.DEV_END],
    )
    cont = (wd > 0) & (pd_ > 0)
    trim = cont & (wd < pd_ * (1 - 1e-9))
    capm = trim & (wd >= config.MAX_WEIGHT - 1e-9)
    years = len(wd) / 12
    vol = {
        "trim_funding_per_year": float(
            (pd_ - wd).where(trim & ~capm, 0.0).sum().sum() / years
        ),
        "trim_cap_per_year": float((pd_ - wd).where(capm, 0.0).sum().sum() / years),
        "trim_funding_months": float((trim & ~capm).any(axis=1).sum()),
        "trim_cap_events": float(capm.sum().sum()),
    }
    m = sim.monthly.loc[config.EVAL_START : config.DEV_END]
    vol["bill_per_year"] = float(((m["cost"] + m["tax"]) / m["value"]).mean() * 12)
    pd.Series(vol).to_csv(OUT / "volumes.csv", header=["value"], float_format="%.4f")
    print(pd.Series(vol).round(4).to_string())


if __name__ == "__main__":
    main()
