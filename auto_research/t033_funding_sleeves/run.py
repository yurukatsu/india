"""t033: t031 の資金の作り方を、t032 の 3 つの袖の組み直しに当てた合成。

仕様と採用の条件は README（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t033_funding_sleeves.run``
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import compare_monthly, evaluate_many, finish_trial
from auto_research.common.round5 import (
    PANEL,
    check_base,
    forbid_training,
    load_scores,
    paired,
    write_decision,
)
from auto_research.common.taxbuild import sleeve_build, tax_build

TRIAL = "t033"
NAME = "funding_sleeves"
PARENT = "t031"
SUMMARY = (
    "t031 の資金の作り方を、t032 の 3 つの袖（3 か月に 1 回、1 か月ずつずらして組み直す）に当てた合成"
    "（容量の版）"
)
OUT = Path(__file__).resolve().parent / "output"
#: 第 4 ラウンドの容量の層の基準
FLOOR = -0.30
SUB_FLOOR = -0.50
IMPACT_RATIO = 0.85


def main() -> None:
    """10 スコアで t031 の規則と t033 を組み、t031 と比べて判定し、t014 × t033 を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    check_base(tax_build(scores["t014"])[0])
    ws: dict[str, pd.DataFrame] = {}
    for k in ("t014", *PANEL):
        ws[f"{k}_a"], _ = tax_build(scores[k], funding="tax")
        ws[f"{k}_c"], _ = sleeve_build(scores[k], 3, funding="tax")
        print(f"built {k}", flush=True)
    saved31 = pd.read_pickle(min(config.AR_DIR.glob("t031_*/output/weights.pkl")))
    gap = float(
        (ws["t014_a"].reindex_like(saved31).fillna(0.0) - saved31)
        .abs()
        .to_numpy()
        .max()
    )
    assert gap <= 1e-12, f"t031 の組み直しが保存済みと一致しない（差 {gap}）"
    evals = evaluate_many(ws, n_jobs=6)
    rows = {}
    for k in ("t014", *PANEL):
        a, c = f"{k}_a", f"{k}_c"
        rows[k] = {
            "t031_rs": evals[a].metrics["dev_at_excess_rs"],
            "t033_rs": evals[c].metrics["dev_at_excess_rs"],
            **paired(evals[c], evals[a], ws[c], ws[a]),
        }
    table = pd.DataFrame(rows).T.astype(float)
    table.to_csv(OUT / "panel.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)

    d = (
        evals["t014_c"].monthly["at_excess_rs"]
        - evals["t014_a"].monthly["at_excess_rs"]
    ).loc[config.EVAL_START : config.DEV_END]
    subs = {
        label: float(d.loc[pd.Timestamp(a) : pd.Timestamp(b)].mean() * 1200)
        for label, (a, b) in config.SUB_PERIODS.items()
    }
    me = table.loc["t014"]
    c1 = bool(me["diff"] >= FLOOR)
    c2 = sum(v >= SUB_FLOOR for v in subs.values()) >= 2
    ratio = float(me["impact250_new"] / me["impact250_base"])
    c3 = ratio <= IMPACT_RATIO
    verdict = {
        "c1_diff_vs_t031": c1,
        "diff": float(me["diff"]),
        "diff_t": float(me["diff_t"]),
        "c2_sub_floor": c2,
        **{f"sub_{k}": v for k, v in subs.items()},
        "c3_impact_ratio": c3,
        "impact_ratio": ratio,
        "panel_wins": int((table.loc[list(PANEL), "diff"] > 0).sum()),
        "panel_mean": float(table.loc[list(PANEL), "diff"].mean()),
        "panel_net250_wins": int((table.loc[list(PANEL), "diff_net250"] > 0).sum()),
        "adopted": c1 and c2 and c3,
    }
    write_decision(verdict, OUT / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    vs14 = compare_monthly(
        evals["t014_c"].monthly,
        pd.read_csv(
            min(config.AR_DIR.glob("t014_*/output/monthly.csv")),
            index_col=0,
            parse_dates=True,
        ),
        "at_excess_rs",
    )
    print("vs t014:", vs14, flush=True)
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, ws["t014_c"], OUT, score=scores["t014"])


if __name__ == "__main__":
    main()
