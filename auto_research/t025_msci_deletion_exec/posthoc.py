"""t025 の事後の検算と参考（採否には使わない。本計算の後に足した）。

1. 条件 4 の追加のインパクトを、``impact_series`` を通さずに 1 件ずつ計算し直し、``liquidity.csv`` と一致するか
   を確かめる（売った額・σ・ADV・率・上限に当たったか）。
2. 参考: t014 との差（切り捨てた台帳）と追加のインパクトが釣り合う運用額（損益分岐）。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t025_msci_deletion_exec.posthoc``
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import drifted_weights, liquidity
from auto_research.t025_msci_deletion_exec import overlay as ov
from auto_research.t025_msci_deletion_exec.run import OUT, PARENT, applied_held
from auto_research.t025_msci_deletion_exec.saved import saved_weights

#: 検算する運用額（USD）
AUMS: tuple[float, ...] = (25e6, 50e6, 100e6, 250e6)


def event_impacts(
    sales: pd.DataFrame, pre: pd.DataFrame, cols: pd.Index, aum_usd: float
) -> pd.DataFrame:
    """早めの売り 1 件ずつのインパクト（``impact_series`` と同じ式を、1 件ずつ書き下したもの）。

    Args:
        sales (pd.DataFrame): 列 ``t``・``bid`` の売り。
        pre (pd.DataFrame): 上書きした表でのリバランス前のウェイト。
        cols (pd.Index): σ の欠損を埋める中央値を取る銘柄（ポートフォリオのウェイトの列）。
        aum_usd (float): 運用額（USD）。

    Returns:
        pd.DataFrame: 1 件 1 行（``trade``・``sigma``・``adv_usd``・``rate``・``capped``・``impact``）。

    Examples:
        >>> event_impacts(app14, pre, w.columns, 50e6)["impact"].sum()  # doctest: +SKIP
    """
    liq = liquidity()
    fx = data.fx()
    rows = []
    for t, b in sales[["t", "bid"]].itertuples(index=False):
        t = pd.Timestamp(t)
        trade = float(pre.at[t, b])
        sig_row = liq["sigma"].reindex(columns=cols).loc[t]
        sigma = float(liq["sigma"].at[t, b])
        if not np.isfinite(sigma):
            sigma = float(sig_row.median())
        adv_usd = float(liq["adv"].at[t, b]) / float(fx.reindex([t]).ffill().iloc[0])
        if np.isfinite(adv_usd) and adv_usd > 0:
            raw = config.IMPACT_Y * sigma * np.sqrt(trade * aum_usd / adv_usd)
        else:
            raw = np.inf
        rate = (
            config.IMPACT_CAP if not np.isfinite(raw) else min(config.IMPACT_CAP, raw)
        )
        rows.append(
            {
                "t": t,
                "bid": b,
                "trade": trade,
                "sigma": sigma,
                "adv_usd_m": adv_usd / 1e6,
                "trade_over_adv": trade * aum_usd / adv_usd,
                "rate": rate,
                "capped": bool(raw >= config.IMPACT_CAP),
                "impact": trade * rate,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """検算と損益分岐の運用額を書く（``posthoc.json``・``event_impact_50m.csv``）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    rtn_port, audit, _ = ov.deletion_overlay()
    w14 = ov.check_weights(saved_weights(PARENT))
    app14 = applied_held(audit, w14)
    pre = drifted_weights(w14, rtn_port)
    saved = pd.read_csv(OUT / "liquidity.csv", index_col=0)
    diff_rs = float(saved["diff_rs"].iloc[0])
    n_months = len(w14.loc[config.EVAL_START : config.DEV_END])
    out: dict[str, object] = {"n_events": len(app14), "n_months": n_months}
    for aum in AUMS:
        ev = event_impacts(app14, pre, w14.columns, aum)
        ann = float(ev["impact"].sum() / n_months * 1200)
        key = f"{aum / 1e6:.0f}m"
        via = ov.extra_sale_impact(w14, pre, app14, aum)
        via_ann = float(via.loc[config.EVAL_START : config.DEV_END].mean() * 1200)
        out[key] = {
            "extra_impact_by_event": ann,
            "extra_impact_impact_series": via_ann,
            "saved": float(saved.loc[key, "extra_impact"])
            if key in saved.index
            else None,
            "n_capped": int(ev["capped"].sum()),
            "median_rate": float(ev["rate"].median()),
            "median_trade_over_adv": float(ev["trade_over_adv"].median()),
            "net": diff_rs - ann,
        }
        if aum == 50e6:
            ev.to_csv(OUT / "event_impact_50m.csv", index=False, float_format="%.6g")

    def net(aum: float) -> float:
        v = ov.extra_sale_impact(w14, pre, app14, aum)
        return diff_rs - float(v.loc[config.EVAL_START : config.DEV_END].mean() * 1200)

    lo, hi = np.log(1e5), np.log(1e10)
    if net(np.exp(lo)) <= 0:
        be = 0.0
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if net(np.exp(mid)) > 0 else (lo, mid)
        be = float(np.exp(0.5 * (lo + hi)))
    out["break_even_aum_musd"] = be / 1e6
    (OUT / "posthoc.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
