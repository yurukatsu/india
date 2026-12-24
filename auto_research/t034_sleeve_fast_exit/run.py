"""t034: t032 の袖に、組み直さない月の「速い売り」（順位 0.50 未満を売る）を足す。

仕様・採用の条件・診断は README と ``README.md`` §11.1（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t034_sleeve_fast_exit.run``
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
from auto_research.common.taxbuild import sleeve_build

TRIAL = "t034"
NAME = "sleeve_fast_exit"
PARENT = "t032"
SUMMARY = (
    "t032 の 3 つの袖で、組み直さない月にも順位 0.50 未満に落ちた保有を売る"
    "（売った分は袖のほかの保有に比例して配る）"
)
OUT = Path(__file__).resolve().parent / "output"
#: 2.5 億ドルのインパクトの上限（t032 比）
IMPACT_RATIO = 1.15

BUILDERS = {
    "main": lambda s: sleeve_build(s, 3, fast_exit=0.5),
    "diag_x40": lambda s: sleeve_build(s, 3, fast_exit=0.4),
    "diag_x60": lambda s: sleeve_build(s, 3, fast_exit=0.6),
    "diag_s4": lambda s: sleeve_build(s, 4),
    "diag_s4_x50": lambda s: sleeve_build(s, 4, fast_exit=0.5),
}


def base(score: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """比べる相手（t032 の袖）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ウェイトと記録。
    """
    return sleeve_build(score, 3)


def main() -> None:
    """10 スコアで組み、t032 と比べて採否を決め、t014 × 本命を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    evals, ws, logs = run_panel(BUILDERS, scores, base_builder=base)
    saved = pd.read_pickle(min(config.AR_DIR.glob("t032_*/output/weights.pkl")))
    gap = float(
        (ws["t014_base"].reindex_like(saved).fillna(0.0) - saved).abs().to_numpy().max()
    )
    assert gap <= 1e-12, f"t032 の組み直しが保存済みと一致しない（差 {gap}）"
    table, verdict = decide(evals, ws, "main")
    me = table.loc["t014"]
    ratio = float(me["impact250_new"] / me["impact250_base"])
    c4 = ratio <= IMPACT_RATIO
    verdict.pop("c4_impact50")
    verdict["c4_impact_ratio"] = c4
    verdict["impact_ratio"] = ratio
    primary = bool(
        verdict["c1_parent"] and verdict["c2_panel"] and verdict["c3_liq"] and c4
    )
    verdict["primary"] = primary
    verdict["adopted_as"] = "main" if primary else "none"
    verdict["adopted"] = primary
    table.to_csv(OUT / "panel.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)
    vt = variant_table(evals, ws, list(BUILDERS))
    vt.to_csv(OUT / "variants_vs_t032.csv", float_format="%.4f")
    print(vt.round(3).T.to_string(), flush=True)
    fast = {}
    for k, v in logs.items():
        d = v.loc[(v.index >= config.EVAL_START) & (v.index <= config.DEV_END)]
        fast[k] = {
            "fast_sold_per_year": float(d["fast_sold"].sum() / 13),
            "fast_sold_w_per_year": float(d["fast_sold_w"].sum() / 13),
        }
    pd.DataFrame(fast).T.to_csv(OUT / "fast_sold.csv", float_format="%.4f")
    print(pd.DataFrame(fast).T.round(3).to_string(), flush=True)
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
