"""t032: 3 つの袖を、組み直す月を 1 か月ずつずらして 3 か月に 1 回組み直す。

仕様・採用の条件・診断は README と ``README.md`` §10.1（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t032_staggered_sleeves.run``
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import finish_trial
from auto_research.common.round5 import (
    decide,
    forbid_training,
    load_scores,
    run_panel,
    variant_table,
    write_decision,
)
from auto_research.common.taxbuild import sleeve_build, tax_build

TRIAL = "t032"
NAME = "staggered_sleeves"
PARENT = "t014"
SUMMARY = (
    "t014 の組み方を 3 つの袖に分け、袖ごとに 3 か月に 1 回、1 か月ずつずらして組み直す"
    "（組み直さない月はドリフト。売る判断の回数を 3 分の 1 に）"
)
OUT = Path(__file__).resolve().parent / "output"

BUILDERS = {
    "main": lambda s: sleeve_build(s, 3),
    "diag_q0": lambda s: tax_build(s, every=3, offset=0),
    "diag_q1": lambda s: tax_build(s, every=3, offset=1),
    "diag_q2": lambda s: tax_build(s, every=3, offset=2),
    "diag_s2": lambda s: sleeve_build(s, 2),
}


def main() -> None:
    """10 スコアで組み、評価し、採否（族 (a)、だめなら族 (c)）を決め、t014 × 本命を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    evals, ws, logs = run_panel(BUILDERS, scores)
    table, verdict = decide(evals, ws, "main", capacity_fallback=True)
    table.to_csv(OUT / "panel.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)
    vt = variant_table(evals, ws, list(BUILDERS))
    vt.to_csv(OUT / "variants_vs_t014.csv", float_format="%.4f")
    print(vt.round(3).T.to_string(), flush=True)
    off = {
        k: float(
            v.loc[
                (v.index >= config.EVAL_START) & (v.index <= config.DEV_END), "off"
            ].mean()
        )
        for k, v in logs.items()
    }
    pd.Series(off, name="off_share").to_csv(OUT / "off_share.csv", float_format="%.4f")
    write_decision(verdict, OUT / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        ws["t014_main"],
        OUT,
        variants={k: evals[f"t014_{k}"] for k in BUILDERS if k != "main"},
        score=scores["t014"],
    )


if __name__ == "__main__":
    main()
