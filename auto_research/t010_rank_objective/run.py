"""t010: 上位に重みを置く順位学習（LambdaRank）で学習スコアを作る。

t007 の h3 は、3 か月先リターンのパーセンタイルを回帰で当てにいく。回帰は下位の誤差も上位の誤差も同じに扱うが、
ロングオンリーで使うのは上位 10% だけ。そこで月をクエリにした順位学習（LambdaRank）に替え、上位を正しく
並べることに学習を集中させる。

- ラベル: 3 か月先リターンのユニバース内パーセンタイルを 10 段階（十分位、0〜9）にしたもの。
- ゲイン: LightGBM の既定（2^ラベル − 1）。最上位の十分位の重みが 511 で、上位ほど急に重くなる。
- 打ち切り: 既定の 30 位（1 か月のユニバース約 250〜300 銘柄の上位 10% ほど）。
- 特徴量・学習の期間・ハイパーパラメータ・乱数種は t007 と同じ（:mod:`auto_research.common.ml`）。
- 組み方: t004 と同じ（上位 10% で買い 30% 未満で売る、ドリフト）。

本命（main）は結果を見る前に決めた（``lambdarank``）。変種: ``rank_xendcg``（別の順位学習）と、同じコードで
回帰にした版（``regression``。t007 h3 と同じ設定だが、乱数種の平均をパーセンタイルで取る点だけ違う）。

実行: ``uv run python -m auto_research.t010_rank_objective.run``（5 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ml
from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t010"
NAME = "rank_objective"
PARENT = "t007"
SUMMARY = (
    "学習スコアの目的関数を回帰から LambdaRank（月をクエリ、3 か月先リターンの十分位ラベル、上位ほど重いゲイン）に"
    "替え、上位の並びに学習を集中させる。特徴量・学習の手順・組み方は t007 h3 と同じ"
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
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
]


def ml_scores() -> dict:
    """目的関数ごとの学習スコア（キャッシュつき）。

    Returns:
        dict: 目的関数 → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(ml_scores())  # doctest: +SKIP
        ['lambdarank', 'rank_xendcg', 'regression']
    """
    state: dict = {}

    def xy():
        if not state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
            state["y"] = target(3)
        return state["X"], state["y"]

    out = {}
    for obj in ("lambdarank", "rank_xendcg", "regression"):
        out[obj] = ml.cached(
            f"{obj}_h3", lambda obj=obj: ml.walkforward(*xy(), 3, objective=obj)
        )
    return out


def main() -> None:
    """目的関数ごとに評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = ml_scores()
    weights = {
        k: hysteresis_portfolio(sc, enter=0.9, exit=0.7, rebalance="drift")
        for k, sc in scores.items()
    }
    evals = evaluate_many(weights)
    print(metrics_frame(evals, COLS).round(2).to_string())
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        weights["lambdarank"],
        OUT,
        variants=evals,
        score=scores["lambdarank"],
    )


if __name__ == "__main__":
    main()
