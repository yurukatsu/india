"""t014: 線形モデル（リッジ）と木のモデル（LightGBM）の学習スコアを合成する。

木のモデルは非線形の組み合わせを拾えるが、学習データの揺れで予測がぶれやすい。リッジは各特徴量を直線で
足し合わせるだけで、ぶれは小さい。性質の違う 2 つを平均すると、予測のばらつきが減って安定するはず。

- リッジ: 特徴量（パーセンタイル、欠損は 0.5）から 3 か月先リターンのパーセンタイルを当てる。正則化の強さは
  毎年の学習データの中だけで、一個抜きの交差検証により選ぶ（開発期間の成績では選ばない）。
- LightGBM: t010 の ``regression``（= t007 h3 と同じ設定）。
- 本命（main）は 2 つのパーセンタイルの等ウェイト平均。結果を見る前に決めた。
- 学習の手順（毎年末に学び直し、実現済みの形成月だけ）・特徴量・組み方は t007 h3 と同じ。

実行: ``uv run python -m auto_research.t014_linear_tree_blend.run``（3 分ほど）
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

TRIAL = "t014"
NAME = "linear_tree_blend"
PARENT = "t010"
SUMMARY = (
    "3 か月先リターンを当てるリッジ回帰（正則化は学習データ内の交差検証で選択）と LightGBM 回帰の学習スコアを"
    "等ウェイトで合成する（どちらも walk-forward）。特徴量・組み方は t007 h3 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict:
    """リッジ・LightGBM・合成のスコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['lgbm', 'main', 'ridge']
    """
    state: dict = {}

    def xy():
        if not state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
            state["y"] = target(3)
        return state["X"], state["y"]

    ridge = ml.cached("ridge_h3", lambda: ml.walkforward(*xy(), 3, objective="ridge"))
    lgbm = ml.cached(
        "regression_h3", lambda: ml.walkforward(*xy(), 3, objective="regression")
    )
    return {
        "main": combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)}),
        "ridge": ridge,
        "lgbm": lgbm,
    }


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scores()
    weights = {
        k: hysteresis_portfolio(s, enter=0.9, exit=0.7, rebalance="drift")
        for k, s in sc.items()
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
        score=sc["main"],
    )


if __name__ == "__main__":
    main()
