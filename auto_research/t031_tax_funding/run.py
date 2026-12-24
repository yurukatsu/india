"""t031: 新規の買いの資金が足りない月に、継続保有を「1 単位売るときの税」の小さい順に切り詰めて資金を作る。

仕様・採用の条件・診断は README と ``README.md`` §10.1（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t031_tax_funding.run``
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
from auto_research.common.taxbuild import tax_build

TRIAL = "t031"
NAME = "tax_funding"
PARENT = "t014"
SUMMARY = (
    "t014 で、新規の買いの資金が足りない月だけ、継続保有を先頭ロットの税の小さい順に"
    "目標の 50% まで切り詰めて資金を作る（今の規則は最も離れた継続保有を目標に戻す）"
)
OUT = Path(__file__).resolve().parent / "output"

BUILDERS = {
    "main": lambda s: tax_build(s, funding="tax"),
    "diag_weight": lambda s: tax_build(s, funding="weight"),
    "diag_score": lambda s: tax_build(s, funding="score"),
    "diag_noscale": lambda s: tax_build(s, funding="noscale"),
}


def log_summary(log: pd.DataFrame) -> dict[str, float]:
    """組み立ての記録の要約（開発期間）。

    Args:
        log (pd.DataFrame): :func:`tax_build` の記録。

    Returns:
        dict[str, float]: 資金が足りなかった月数、今の規則に戻した月数、切り詰めた量の合計（ウェイト）、
        切り詰めた先頭ロットの税の加重平均。

    Examples:
        >>> log_summary(log)["short_months"]  # doctest: +SKIP
        25.0
    """
    d = log.loc[config.EVAL_START : config.DEV_END]
    trim = d["trim"].sum()
    cost = (
        (d["trim"] * d["trim_cost"].fillna(0.0)).sum() / trim
        if trim > 0
        else float("nan")
    )
    return {
        "short_months": float(d["short"].sum()),
        "fallback_months": float(d["fallback"].sum()),
        "trim_total": float(trim),
        "trim_cost_avg": float(cost),
    }


def main() -> None:
    """10 スコアで組み、評価し、採否を決め、t014 × 本命を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    evals, ws, logs = run_panel(BUILDERS, scores)
    table, verdict = decide(evals, ws, "main")
    table.to_csv(OUT / "panel.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)
    vt = variant_table(evals, ws, list(BUILDERS))
    vt.to_csv(OUT / "variants_vs_t014.csv", float_format="%.4f")
    print(vt.round(3).T.to_string(), flush=True)
    summ = {k: log_summary(v) for k, v in logs.items()}
    pd.DataFrame(summ).T.to_csv(OUT / "build_log_summary.csv", float_format="%.4f")
    logs["t014_main"].to_csv(OUT / "build_log_main.csv", float_format="%.6g")
    print(pd.DataFrame(summ).T.round(4).to_string(), flush=True)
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
