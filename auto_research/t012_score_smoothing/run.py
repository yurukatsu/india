"""t012: 学習スコアを過去数か月で平均（平滑化）して、ノイズによる売買を減らす。

t011 では、1 か月先を目的変数にした学習スコアの税前超過が最も高かった（9.8%）。一方で回転が 2.3 回/年あり、
税（2.9%）とコストで大きく削られた。学習スコアは月ごとの揺れが大きく、閾値付近の銘柄が出入りして
売買（と益の実現）が増える。そこでスコアを直近 3 か月のパーセンタイルの平均にしてから組む。
平均は過去のスコアだけを使うので、先読みは無い。

- 本命（main）: t011 の合成スコア（1・3・6 か月）の 3 か月平均。結果を見る前に決めた。
- 変種: 6 か月平均、1 か月先と 3 か月先の単独スコアの 3 か月平均、平滑化の代わりに売りの閾値を 0.6 に下げた版。
- 組み方は t004 と同じ（上位 10% で買い 30% 未満で売る、ドリフト）。

実行: ``uv run python -m auto_research.t012_score_smoothing.run``（1 分ほど。t011 の学習スコアのキャッシュを使う）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import cs_pct, hysteresis_portfolio
from auto_research.t010_rank_objective.run import COLS
from auto_research.t011_multi_horizon.run import blended

TRIAL = "t012"
NAME = "score_smoothing"
PARENT = "t011"
SUMMARY = (
    "t011 の合成学習スコア（1・3・6 か月先の回帰）を直近 3 か月のパーセンタイルの平均にしてから組む"
    "（月ごとの揺れによる売買と益の実現を減らす）。組み方は t004 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def smooth(score: pd.DataFrame, months: int) -> pd.DataFrame:
    """スコアを直近 ``months`` か月のパーセンタイルの平均にする（過去だけを使う）。

    ユニバースに入ったばかりの銘柄は、ある月だけで平均する。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        months (int): 平均する月数。

    Returns:
        pd.DataFrame: 平滑化したスコア（当月にスコアが無い銘柄は NaN）。

    Examples:
        >>> smooth(score, 3).loc["2015-06-30"]  # doctest: +SKIP
    """
    p = cs_pct(score)
    sm = p.rolling(months, min_periods=1).mean()
    return sm.where(p.notna())


def main() -> None:
    """平滑化の版を評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    b = blended()
    scores = {
        "main": smooth(b["main"], 3),
        "sm6": smooth(b["main"], 6),
        "h1_sm3": smooth(b["h1"], 3),
        "h3_sm3": smooth(b["h3"], 3),
        "raw": b["main"],
    }
    weights = {
        k: hysteresis_portfolio(sc, enter=0.9, exit=0.7, rebalance="drift")
        for k, sc in scores.items()
    }
    weights["raw_x0.6"] = hysteresis_portfolio(
        b["main"], enter=0.9, exit=0.6, rebalance="drift"
    )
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
