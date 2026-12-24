"""t016: まだ使っていないデータ（日中 / 夜間のリターン分解、CGO、異常売買回転）を学習に加える。

t014（リッジ × LightGBM、3 か月先）の 195 本の特徴量は、a01 で調べたシグナルと株の年齢分布・Healthy
Compounder だけだった。インプットには、全期間（2003〜）そろうのに使っていないデータが 51 本ある。

- ``daynight``（32 本）: リターンを日中（寄り → 引け）と夜間（引け → 翌寄り）に分け、期間（1 か月〜5 年）・
  出来高の多い日 / 少ない日・値幅制限の日の除外で集計したもの。日中と夜間では投資家の層が違い、
  モメンタムとリバーサルの効き方が逆になるという研究がある。
- ``cgo``（16 本）: 遡及期間 1〜60 か月の Capital Gain Overhang（保有者の平均的な含み益）。
- ``abn_to``（3 本）: 異常な売買回転。

変種 ``all_data`` は、途中から始まるデータ（事業セグメント 2014〜、決算説明会の文章 2018〜、従業員の口コミ
2016〜、マクロ感応度 2014〜、ESG・不祥事・ニュース 2007〜2018〜、計 79 本）も加える。開発期間では
学習できる年が短いので、本命には含めない（結果を見る前に決めた）。

学習の手順・目的変数・組み方は t014 と同じ。

実行: ``uv run python -m auto_research.t016_more_data.run``（15 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import ml, signals
from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, target
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t016"
NAME = "more_data"
PARENT = "t014"
SUMMARY = (
    "t014 の特徴量に、全期間そろう未使用のデータ（日中 / 夜間のリターン分解 32 本、遡及期間別の CGO 16 本、"
    "異常売買回転 3 本）を加えた 246 本で、リッジ × LightGBM を学習する。組み方は t014 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict:
    """本命（全期間のデータを追加）と変種（途中からのデータも追加）の学習スコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。``main`` / ``ridge`` / ``lgbm`` と ``all_*``。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['all_lgbm', 'all_main', 'all_ridge', 'lgbm', 'main', 'ridge']
    """
    cache: dict = {}

    def sig(key: str) -> dict:
        if key not in cache:
            cache[key] = {
                "base": signals.base,
                "full": signals.new_full,
                "late": signals.new_late,
            }[key]()
        return cache[key]

    full = ml.blend(
        "more_full_h3",
        lambda: (design_matrix({**sig("base"), **sig("full")}), target(3)),
    )
    late = ml.blend(
        "more_all_h3",
        lambda: (
            design_matrix({**sig("base"), **sig("full"), **sig("late")}),
            target(3),
        ),
    )
    out = dict(full)
    out.update({f"all_{k}": v for k, v in late.items()})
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
    table.round(4).to_csv(OUT / "compare_t014.csv")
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
