"""t011: 目的変数の期間（1・3・6 か月先）が違う学習スコアを合成する。

t007 では目的変数の期間で成績が大きく変わった（12 か月 3.1%、3 か月 7.1%）。どの期間が良いかを開発期間で
選ぶと偏りが入るので、近い期間の 3 つを等ウェイトで合成する。期間ごとに効く情報が少しずつ違い、1 つの
モデルのばらつき（乱数種や学習データの揺れ）も平均で薄まるはず。

- 目的関数は回帰（t010 で順位学習より良かったもの。開発期間だけでの判断）。
- 1・3・6 か月先リターンのパーセンタイルをそれぞれ目的変数にした 3 つのモデル（各 3 乱数種）の予測を、
  月ごとのパーセンタイルにして等ウェイトで平均する。
- 特徴量・学習の手順・組み方は t007 h3 と同じ。

本命（main）は結果を見る前に決めた（1・3・6 か月の等ウェイト）。変種: 各期間の単独、3 と 6 か月の合成。

実行: ``uv run python -m auto_research.t011_multi_horizon.run``（5 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ml
from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t011"
NAME = "multi_horizon"
PARENT = "t010"
SUMMARY = (
    "1・3・6 か月先リターンをそれぞれ目的変数にした回帰の学習スコア（walk-forward）を等ウェイトで合成する。"
    "特徴量・学習の手順・組み方は t007 h3 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"
HORIZONS = (1, 3, 6)


def horizon_scores() -> dict:
    """期間ごとの回帰の学習スコア（キャッシュつき）。

    Returns:
        dict: ``"h{月数}"`` → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(horizon_scores())  # doctest: +SKIP
        ['h1', 'h3', 'h6']
    """
    state: dict = {}

    def X():
        if "X" not in state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
        return state["X"]

    return {
        f"h{h}": ml.cached(
            f"regression_h{h}",
            lambda h=h: ml.walkforward(X(), target(h), h, objective="regression"),
        )
        for h in HORIZONS
    }


def blended() -> dict:
    """合成スコアと単独スコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。

    Examples:
        >>> blended()["main"].shape  # doctest: +SKIP
    """
    hs = horizon_scores()
    p = {k: cs_pct(v) for k, v in hs.items()}
    return {
        "main": combine(p),
        "h3_h6": combine({k: p[k] for k in ("h3", "h6")}),
        **hs,
    }


def main() -> None:
    """合成と単独を評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = blended()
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
        weights["main"],
        OUT,
        variants=evals,
        score=scores["main"],
    )


if __name__ == "__main__":
    main()
