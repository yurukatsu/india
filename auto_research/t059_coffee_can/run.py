"""t059: コーヒーカン（高い ROCE と売上成長が何年も続く銘柄を買い、長く持つ）。機械学習を使わない独立の戦略。

規則は :func:`auto_research.common.round10.coffee_build`。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t059_coffee_can.run``
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import evaluate_many, finish_trial
from auto_research.common.round5 import (
    forbid_training,
    load_scores,
    variant_table,
    write_decision,
)
from auto_research.common.round10 import (
    build_many,
    check_saved,
    coffee_build,
    coffee_inputs,
    decide_d,
    paired_net,
)
from auto_research.common.taxbuild import sleeve_build, tax_build

TRIAL = "t059"
NAME = "coffee_can"
SUMMARY = (
    "ROIC（金融は ROE）15% 以上かつ売上成長 10% 以上が年次で続く銘柄を買い、"
    "合格が半分を割るまで持つ（機械学習なし）"
)
OUT = Path(__file__).resolve().parent / "output"
#: 名前 → :func:`coffee_build` の引数
VERSIONS: dict[str, dict] = {
    "main": {},
    "near_low": {"q_min": 0.12, "g_min": 8.0},
    "near_high": {"q_min": 0.18, "g_min": 12.0},
    "diag_never_sell": {"never_sell": True},
    "diag_no_growth": {"use_growth": False},
    "diag_skip_expensive": {"skip_expensive": 0.3},
}


def main() -> None:
    """t032 の袖と、2.5 億ドルのインパクト控除後で比べ、族 (d) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    t014 = load_scores()["t014"]
    coffee_inputs()
    tasks = {
        "t014_base": (tax_build, t014),
        "t032": (lambda s: sleeve_build(s, 3), t014),
        **{
            f"t014_{k}": ((lambda _, kw=kw: coffee_build(**kw)), t014)
            for k, kw in VERSIONS.items()
        },
    }
    built = build_many(tasks)
    ws = {k: w for k, (w, _) in built.items()}
    check_saved("t032", ws["t032"])
    evals = evaluate_many(ws, n_jobs=6)
    net = pd.DataFrame(
        {k: paired_net(evals[f"t014_{k}"], evals["t032"]) for k in VERSIONS}
    ).T
    net.to_csv(OUT / "variants_vs_t032.csv", float_format="%.4f")
    print(net.round(2).T.to_string(), flush=True)
    vt = variant_table(evals, ws, list(VERSIONS))
    vt.to_csv(OUT / "variants_vs_t014.csv", float_format="%.4f")
    print(vt.round(2).T.to_string(), flush=True)
    log = built["t014_main"][1]
    log.to_csv(OUT / "build_log_main.csv", float_format="%.6g")
    print(log.loc[config.EVAL_START : config.DEV_END].describe().round(1).to_string())
    verdict = decide_d(net.loc["main"].to_dict(), net.loc[["near_low", "near_high"]])
    write_decision(verdict, OUT / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        TRIAL,
        NAME,
        "-",
        SUMMARY,
        ws["t014_main"],
        OUT,
        variants={k: evals[f"t014_{k}"] for k in VERSIONS if k != "main"},
    )


if __name__ == "__main__":
    main()
