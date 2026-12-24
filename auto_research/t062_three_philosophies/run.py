"""t062: 資本を、考え方の違う 3 つの袖（t032 の袖・t057 の最適化・t059 のコーヒーカン）に 3 等分する。

袖の間では売買しない（:func:`auto_research.common.taxbuild.combine_sleeves`）。売買が別の銘柄に散るので、
インパクトは資本の 1.5 乗で減る。

仕様・採用の条件は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t062_three_philosophies.run``
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial
from auto_research.common.round5 import (
    PANEL,
    forbid_training,
    load_scores,
    write_decision,
)
from auto_research.common.round10 import (
    build_many,
    check_saved,
    coffee_build,
    coffee_inputs,
    decide_d,
    impact_build,
    paired_net,
    panel_net,
)
from auto_research.common.taxbuild import combine_sleeves, sleeve_build

TRIAL = "t062"
NAME = "three_philosophies"
PARENT = "t032"
SUMMARY = (
    "資本を t032（学習スコアの 3 つの袖）・t057（インパクト入りの最適化）・"
    "t059（コーヒーカン）に 3 等分し、袖の間では売買しない"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """t032 の袖と、2.5 億ドルのインパクト控除後で比べ、族 (d) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    coffee_inputs()
    tasks = {"coffee": ((lambda _: coffee_build()), scores["t014"])}
    for k in ("t014", *PANEL):
        tasks[f"{k}_sleeve"] = ((lambda s: sleeve_build(s, 3)), scores[k])
        tasks[f"{k}_opt"] = (impact_build, scores[k])
    parts = {k: w for k, (w, _) in build_many(tasks).items()}
    check_saved("t032", parts["t014_sleeve"])
    check_saved("t057", parts["t014_opt"])
    check_saved("t059", parts["coffee"])
    ws = {}
    for k in ("t014", *PANEL):
        three = [parts[f"{k}_sleeve"], parts[f"{k}_opt"], parts["coffee"]]
        ws[f"{k}_base"] = parts[f"{k}_sleeve"]
        ws[f"{k}_main"] = combine_sleeves(three)
    ws["t014_diag_no_coffee"] = combine_sleeves(
        [parts["t014_sleeve"], parts["t014_opt"]]
    )
    ws["t014_diag_no_opt"] = combine_sleeves([parts["t014_sleeve"], parts["coffee"]])
    evals = evaluate_many(ws, n_jobs=6)
    me, rob = panel_net(evals)
    verdict = decide_d(me, rob, 7)
    pd.concat([pd.DataFrame({"t014": me}).T, rob]).to_csv(
        OUT / "panel_net250.csv", float_format="%.4f"
    )
    names = ["main", "diag_no_coffee", "diag_no_opt"]
    var = pd.DataFrame(
        {k: paired_net(evals[f"t014_{k}"], evals["t014_base"]) for k in names}
    ).T
    var.to_csv(OUT / "variants_vs_t032.csv", float_format="%.4f")
    print(var.round(2).T.to_string(), flush=True)
    print(rob.round(2).to_string(), flush=True)
    write_decision(verdict, OUT / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        ws["t014_main"],
        OUT,
        variants={k: evals[f"t014_{k}"] for k in names if k != "main"},
        score=scores["t014"],
    )


if __name__ == "__main__":
    main()
