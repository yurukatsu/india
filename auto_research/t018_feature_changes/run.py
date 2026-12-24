"""t018: 企業データの順位の 12 か月の変化（改善しているか）を特徴量に加える。

これまでの特徴量は、その月の水準（ROE が高い、PER が低い）だけだった。同じ数字を 1 年前と比べると、
「収益性が上がってきた」「割安さが増した」という変化が分かる。水準が同じでも、改善中の企業と悪化中の企業では
先行きが違うはず。データは同じで、時間方向の使い方を変える。

- 変化: ユニバース内のパーセンタイルの 12 か月の差（:func:`auto_research.common.signals.changes`）。
  1 年前に構成銘柄でなかった銘柄は欠損。
- 対象: 企業データ（core の財務・予想系と Healthy Compounder、121 本）。価格・売買由来のもの（モメンタム、
  ボラティリティ、回転）と、それ自体が変化である予想改訂は除く（:data:`signals.PRICE_CORE`）。
- 変種 ``d3``: 3 か月の変化（121 本）も加える。

学習の手順・目的変数・組み方は t014 と同じ。

実行: ``uv run python -m auto_research.t018_feature_changes.run``（15 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import ml, signals
from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, target
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t018"
NAME = "feature_changes"
PARENT = "t014"
SUMMARY = (
    "t014 の 195 本の特徴量に、企業データ 121 本の順位の 12 か月の変化を加えた 316 本で、"
    "リッジ × LightGBM を学習する。組み方は t014 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def parent_signals() -> dict:
    """親（t014）の特徴量のもとになるシグナル。

    Returns:
        dict: 名前 → スコア月 × 銘柄。

    Examples:
        >>> len(parent_signals())  # doctest: +SKIP
        195
    """
    return signals.base()


def scores() -> dict:
    """本命（12 か月の変化）と変種（3 か月の変化も）の学習スコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。``main`` / ``ridge`` / ``lgbm`` と ``d3_*``。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['d3_lgbm', 'd3_main', 'd3_ridge', 'lgbm', 'main', 'ridge']
    """
    cache: dict = {}

    def par() -> dict:
        if "par" not in cache:
            cache["par"] = parent_signals()
        return cache["par"]

    def fund() -> dict:
        return signals.fundamentals(par())

    d12 = ml.blend(
        "chg12_h3",
        lambda: (design_matrix({**par(), **signals.changes(fund(), 12)}), target(3)),
    )
    d3 = ml.blend(
        "chg12_3_h3",
        lambda: (
            design_matrix(
                {
                    **par(),
                    **signals.changes(fund(), 12),
                    **signals.changes(fund(), 3),
                }
            ),
            target(3),
        ),
    )
    out = dict(d12)
    out.update({f"d3_{k}": v for k, v in d3.items()})
    return out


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
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / f"compare_{PARENT}.csv")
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
