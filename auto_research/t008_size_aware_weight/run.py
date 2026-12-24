"""t008: 新規組入のウェイトを時価総額の平方根に比例させる（BM に対する小型株への偏りを減らす）。

これまでの組み方は選んだ銘柄を等ウェイトで入れるので、時価総額加重の MSCI India に対して小型株に大きく
偏る。その偏りが TE の多くを占め、大型株が主導した 2018〜2021 年の不振の一因と考えられる。また、運用額
2.5 億ドルでは小型株の売買がインパクトを大きくする。そこで新規組入のウェイトを時価総額の平方根に比例させる
（継続保有はこれまでどおりドリフト、1 銘柄 5% 上限）。

本命（main）は結果を見る前に決めた（``weighting="sqrt_cap"``）。スコアは t004 のもの。組み方の改善がスコアに
依らないかを見るため、t002 のスコア（教科書的）と t007 の 3 か月目的変数の学習スコア（walk-forward）でも
等ウェイト / 平方根 / 時価総額比例を比べる。

実行: ``uv run python -m auto_research.t008_size_aware_weight.run``（2 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t001_textbook_mf.run import build_score as score_t002
from auto_research.t004_longonly_themes.run import build_score as score_t004
from auto_research.t007_ml_walkforward.run import score_path

TRIAL = "t008"
NAME = "size_aware_weight"
PARENT = "t004"
SUMMARY = (
    "t004 のスコアと組み方（上位 10% で買い 30% 未満で売る、ドリフト）で、新規組入のウェイトを時価総額の平方根に"
    "比例させる（等ウェイトによる小型株への偏りを減らす）"
)
OUT = Path(__file__).resolve().parent / "output"
COLS = [
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_pretax_excess",
    "dev_tax_drag",
    "dev_turnover",
    "dev_impact",
    "dev_at_excess_net_impact",
    "dev_te",
    "dev_ir_at",
    "dev_beta",
    "dev_n_hold",
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
]


def main() -> None:
    """スコア × ウェイト付けの組み合わせを評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = {
        "t004": score_t004(),
        "t002": score_t002(),
        "t007h3": pd.read_pickle(score_path("h3")),
    }
    weights = {}
    for key, sc in scores.items():
        for wt in ("equal", "sqrt_cap", "cap"):
            weights[f"{key}_{wt}"] = hysteresis_portfolio(
                sc, enter=0.9, exit=0.7, rebalance="drift", weighting=wt
            )
    weights["main"] = weights.pop("t004_sqrt_cap")
    evals = evaluate_many(weights)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics_frame(evals, COLS).round(2).to_string())
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals)


if __name__ == "__main__":
    main()
