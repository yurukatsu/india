"""t057: 評価と同じ形のインパクト（売買の 1.5 乗）を目的に入れた最適化で、2.5 億ドルを組む。

t043 の最適化から、インパクトの項を足し、期待超過の大きさを実現した傾きに合わせ、リスク回避を λ = 4 にする
（:func:`auto_research.common.round10.impact_build`）。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t057_impact_optimizer.run``
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import finish_trial
from auto_research.common.round5 import forbid_training, load_scores, write_decision
from auto_research.common.round10 import (
    ImpactSpec,
    check_saved,
    decide_d,
    impact_build,
    paired_net,
    panel_net,
    run_panel_fast,
)
from auto_research.common.taxbuild import sleeve_build

TRIAL = "t057"
NAME = "impact_optimizer"
PARENT = "t043"
SUMMARY = (
    "t043 の最適化に 2.5 億ドルのインパクト（売買の 1.5 乗）を入れ、期待超過の大きさを"
    "実現した傾きに合わせる（λ = 4）"
)
OUT = Path(__file__).resolve().parent / "output"
SPECS = {
    "main": ImpactSpec(),
    "diag_no_impact": ImpactSpec(aum=None),
    "diag_ic008": ImpactSpec(ic=0.08),
    "diag_lam8": ImpactSpec(lam=8.0),
    "diag_aum50": ImpactSpec(aum=50e6),
}


def main() -> None:
    """10 スコアで t032 の袖と、2.5 億ドルのインパクト控除後で比べ、族 (d) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    builders = {k: (lambda s, sp=sp: impact_build(s, sp)) for k, sp in SPECS.items()}
    evals, ws, logs = run_panel_fast(builders, scores, lambda s: sleeve_build(s, 3))
    check_saved("t032", ws["t014_base"])
    me, rob = panel_net(evals)
    verdict = decide_d(me, rob, 7)
    pd.concat([pd.DataFrame({"t014": me}).T, rob]).to_csv(
        OUT / "panel_net250.csv", float_format="%.4f"
    )
    var = pd.DataFrame(
        {k: paired_net(evals[f"t014_{k}"], evals["t014_base"]) for k in SPECS}
    ).T
    extra = ["dev_at_excess_rs", "dev_pretax_excess", "dev_tax_drag_rs", "dev_n_hold"]
    for c in extra:
        var[c] = [evals[f"t014_{k}"].metrics[c] for k in SPECS]
    var.to_csv(OUT / "variants_vs_t032.csv", float_format="%.4f")
    print(var.round(2).T.to_string(), flush=True)
    print(rob.round(2).to_string(), flush=True)
    logs["t014_main"].to_csv(OUT / "build_log_main.csv", float_format="%.6g")
    dev = logs["t014_main"].loc[config.EVAL_START : config.DEV_END]
    print(dev.mean().round(4).to_string(), flush=True)
    write_decision(verdict, OUT / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        ws["t014_main"],
        OUT,
        variants={k: evals[f"t014_{k}"] for k in SPECS if k != "main"},
        score=scores["t014"],
    )


if __name__ == "__main__":
    main()
