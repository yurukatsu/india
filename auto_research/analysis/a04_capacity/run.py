"""a04: 運用額（AUM）ごとに、インパクト控除後の税後超過を見る（開発期間）。

インパクトは平方根則（率 = σ_日次 × √(売買額 / ADV)、1 回の売買で 10% が上限）で、運用額が大きいほど
重くなる。主な候補のウェイトはそのままに、運用額だけを変えてインパクトを計算し直す。税後超過（インパクト
控除前）は運用額に依らないので、差し引きで「どの運用額まで超過が残るか」が分かる。

実行: ``uv run python -m auto_research.analysis.a04_capacity.run``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import drifted_weights, impact_series

OUT = Path(__file__).resolve().parent / "output"
AUMS = (10e6, 25e6, 50e6, 100e6, 250e6)
TRIALS = {
    "t002": "t002_low_turnover_build",
    "t004": "t004_longonly_themes",
    "t009": "t009_blend_approaches",
    "t014": "t014_linear_tree_blend",
    "t020": "t020_construction_grid",
    "t022": "t022_all_model_average",
    "t031": "t031_tax_funding",
    "t032": "t032_staggered_sleeves",
    "t033": "t033_funding_sleeves",
    "t043": "t043_risk_optimizer",
    "t055": "t055_psu_swap_funding",
    "t056": "t056_psu_swap_sleeves",
    "t057": "t057_impact_optimizer",
    "t059": "t059_coffee_can",
    "t062": "t062_three_philosophies",
    "t063": "t063_er_optimizer_large",
    "t064": "t064_er_optimizer_mid",
    "t065": "t065_er_optimizer_gross",
    "t066": "t066_er_optimizer_sleeve",
}


def main() -> None:
    """候補ごと・運用額ごとのインパクト（%/年）と控除後の超過を表にする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    rtn = data.returns()
    rows = {}
    for trial, folder in TRIALS.items():
        w = pd.read_pickle(config.AR_DIR / folder / "output" / "weights.pkl")
        pre = drifted_weights(w, rtn)
        if trial not in res.index:
            continue
        at = float(res.loc[trial, "dev_at_excess"])
        at_rs = float(res.loc[trial, "dev_at_excess_rs"])
        row = {"dev_at_excess": at, "dev_at_excess_rs": at_rs}
        for aum in AUMS:
            imp = impact_series(w, pre, aum_usd=aum)
            imp = imp["impact"]
            imp = imp.loc[
                (imp.index >= config.EVAL_START) & (imp.index <= config.DEV_END)
            ]
            ann = float(imp.mean() * 12 * 100)
            row[f"impact_{aum / 1e6:.0f}M"] = ann
            row[f"net_{aum / 1e6:.0f}M"] = at - ann
            row[f"net_rs_{aum / 1e6:.0f}M"] = at_rs - ann
        rows[trial] = row
    table = pd.DataFrame(rows).T
    table.round(2).to_csv(OUT / "capacity.csv")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
