"""t009: 作り方の違うスコアを合成する（理論で決めたスコア × walk-forward の学習スコア）。

ここまでで選択の偏りが入りにくいスコアは 2 つある。

- t002 のスコア: 教科書的な 4 ファクター（バリュー・クオリティ・モメンタム・低ボラ）。データで何も選んでいない。
- t007 の h3: LightGBM を walk-forward で学習（3 か月先が目的変数）。

情報源と作り方が違うので、超過リターンの相関が低ければ、合成で IR が上がるはず。本命（main）は結果を見る前に
決めた: 2 つのパーセンタイルの等ウェイト平均。組み方は t004 と同じ（上位 10% で買い 30% 未満で売る、ドリフト）。

変種: t004 のスコア（開発期間全体で選んだテーマ）も加えた 3 者合成、t004 × h3、学習スコアの目的変数の
合成（h3 × 12 か月）。

実行: ``uv run python -m auto_research.t009_blend_approaches.run``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t001_textbook_mf.run import build_score as score_t002
from auto_research.t004_longonly_themes.run import build_score as score_t004
from auto_research.t007_ml_walkforward.run import score_path

TRIAL = "t009"
NAME = "blend_approaches"
PARENT = "t007"
SUMMARY = (
    "t002 のスコア（教科書的 4 ファクター）と t007 の 3 か月目的変数の学習スコア（walk-forward）のパーセンタイルを"
    "等ウェイト平均。組み方は t004 と同じ（上位 10% で買い 30% 未満で売る、ドリフト）"
)
OUT = Path(__file__).resolve().parent / "output"
COLS = [
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_pretax_excess",
    "dev_tax_drag",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_ir_at",
    "dev_n_hold",
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
]


def blend_scores() -> dict[str, pd.DataFrame]:
    """合成スコアの候補を作る。

    Returns:
        dict[str, pd.DataFrame]: 版の名前 → 合成スコア（月末 × 銘柄）。

    Examples:
        >>> sorted(blend_scores())  # doctest: +SKIP
        ['main', 'ml_h3_h12', 't002_t004_h3', 't004_h3']
    """
    p = {
        "t002": cs_pct(score_t002()),
        "t004": cs_pct(score_t004()),
        "h3": cs_pct(pd.read_pickle(score_path("h3"))),
        "h12": cs_pct(pd.read_pickle(score_path("main"))),
    }
    return {
        "main": combine({k: p[k] for k in ("t002", "h3")}),
        "t002_t004_h3": combine({k: p[k] for k in ("t002", "t004", "h3")}),
        "t004_h3": combine({k: p[k] for k in ("t004", "h3")}),
        "ml_h3_h12": combine({k: p[k] for k in ("h3", "h12")}),
        "t002": p["t002"],
        "h3": p["h3"],
        "t004": p["t004"],
    }


def main() -> None:
    """合成スコアを評価して記録し、単独スコアとの超過の相関を出す。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = blend_scores()
    weights = {
        k: hysteresis_portfolio(sc, enter=0.9, exit=0.7, rebalance="drift")
        for k, sc in scores.items()
    }
    evals = evaluate_many(weights)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics_frame(evals, COLS).round(2).to_string())
    ex = pd.DataFrame(
        {
            k: evals[k].monthly["at_excess"]
            for k in ("t002", "h3", "t004")
            if evals[k].monthly is not None
        }
    )
    if not ex.empty:
        corr = ex.corr().round(2)
        corr.to_csv(OUT / "excess_corr.csv")
        print("税後超過（月次）の相関:")
        print(corr.to_string())
    singles = {k: v for k, v in evals.items() if k not in ("t002", "h3", "t004")}
    finish_trial(TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=singles)


if __name__ == "__main__":
    main()
