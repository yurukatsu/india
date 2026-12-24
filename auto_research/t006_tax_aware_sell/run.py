"""t006: 含み損益と保有期間で売りの閾値を変える（税を意識した売り）。

t002 以降の組み方（上位 10% で買い、30% 未満で売る、継続保有はドリフト）は、売りの幅を広く取ることで
益の実現（税）を減らしている。ただ、この幅は含み損の銘柄には要らない（売っても税がかからず、実現損は
他の益と相殺できる）。逆に、あと少しで長期（保有 12 か月超）になる含み益の銘柄は、待てば税率が
23.92% → 14.95% に下がる。そこで売りの閾値を銘柄ごとに変える（:func:`tax_aware_portfolio`）。

- 含み損: パーセンタイル 0.8 未満で売る（通常は 0.7）。
- 短期の含み益で、3 か月以内に全ロットが長期になる: 0.5 未満まで売らない。

本命（main）の設定は結果を見る前に決めた（``exit_loss=0.8, exit_defer=0.5, defer_months=3``）。スコアは
t004 のもの。組み方の改善がスコアに依らないかを見るため、t002 のスコア（教科書的）と t005 のスコア
（walk-forward）でも同じ比較をする。

実行: ``uv run python -m auto_research.t006_tax_aware_sell.run``（3 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import tax_aware_portfolio
from auto_research.t001_textbook_mf.run import build_score as score_t002
from auto_research.t004_longonly_themes.run import build_score as score_t004
from auto_research.t005_walkforward_select.run import build_scores as scores_t005

TRIAL = "t006"
NAME = "tax_aware_sell"
PARENT = "t004"
SUMMARY = (
    "t004 のスコアで、売りの閾値を銘柄ごとに変える: 含み損は 0.8 未満で売り（損出し）、3 か月以内に長期になる"
    "短期の含み益は 0.5 未満まで待つ（長期税率を待つ）。それ以外は t004 と同じ（上位 10% で買い 30% 未満で売る）"
)
OUT = Path(__file__).resolve().parent / "output"
MAIN = {"exit_loss": 0.8, "exit_defer": 0.5, "defer_months": 3}
OFF = {"exit_loss": None, "exit_defer": None}


def main() -> None:
    """設定とスコアの組み合わせを評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    s4 = score_t004()
    settings = {
        "base": OFF,
        "main": MAIN,
        "loss_only": {"exit_loss": 0.8, "exit_defer": None},
        "defer_only": {"exit_loss": None, "exit_defer": 0.5, "defer_months": 3},
        "loss0.9": {"exit_loss": 0.9, "exit_defer": 0.5, "defer_months": 3},
        "defer0.3_6m": {"exit_loss": 0.8, "exit_defer": 0.3, "defer_months": 6},
    }
    weights = {k: tax_aware_portfolio(s4, **v) for k, v in settings.items()}
    others = {"t002": score_t002(), "t005": scores_t005()["main"][0]}
    for key, sc in others.items():
        weights[f"{key}_base"] = tax_aware_portfolio(sc, **OFF)
        weights[f"{key}_main"] = tax_aware_portfolio(sc, **MAIN)
    evals = evaluate_many(weights)
    cols = [
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_pretax_excess",
        "dev_cost_drag",
        "dev_tax_drag",
        "dev_at_excess_hist",
        "dev_at_excess_liq",
        "dev_turnover",
        "dev_short_ratio",
        "dev_impact",
        "dev_te",
        "dev_n_hold",
        "dev_at_excess_2009_13",
        "dev_at_excess_2014_17",
        "dev_at_excess_2018_21",
    ]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics_frame(evals)[cols].round(2).to_string())
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals)


if __name__ == "__main__":
    main()
