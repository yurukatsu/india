"""i005: 事業階層（hierarchy）から作った特徴量 10 本を、t014 の学習（リッジ × LightGBM）に加える。

hierarchy データ（RBICS の事業セグメント別売上）は、GICS より細かく、複数事業の企業の中身まで分かる。そこから
「経済的な同業」を事業構成のコサイン類似度で定義し、次の特徴量を作った（``common/structure.py``）:

- 経済的な同業のモメンタム（12-1、6-1 か月）と予想改訂（``hier:peer_mom12`` / ``peer_mom6`` / ``peer_rev``）
- GICS 産業の同業の同じ量（``hier:gics_mom12`` / ``gics_rev``）と、そのずれ（``class_gap12`` / ``rev_gap``。
  GICS に沿った資金の流れと実際の事業の勢いのずれ）、同業に対する自社の遅れ（``lag_gap12``）
- 国営企業と競合している度合い（``x:psu_rival_rbics`` / ``x:psu_rival_gics``）

s01 では単独の IC はどれも小さい（|IC12| ≤ 0.06、t014 の上位の中では負か 0 付近）。事業構成は 2013-07 以降しか
無く、学習できる年が短い。それでも学習で他の特徴量との組み合わせとして効くかを、正式に確かめる。

- 本命（結果を見る前に決めた）: ``main``（リッジ × LightGBM の等ウェイト）。学習の手順・目的変数（3 か月先）・
  組み方は t014 と同じ。事業構成の無い月の特徴量は欠損（リッジは 0.5、LightGBM は欠損のまま）。親は t014。
- 変種: ``ridge`` / ``lgbm`` 単独。

実行: ``uv run python -m auto_research_india.i005_hier_features_ml.run``（10 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import ml, signals
from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, target
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import (
    code_hash,
    cross_signals,
    hierarchy_signals,
)

TRIAL = "i005"
NAME = "hier_features_ml"
PARENT = "t014"
SUMMARY = (
    "t014 の 195 本に、事業階層（RBICS の事業構成の類似度）から作った経済的な同業のモメンタム・予想改訂、"
    "GICS 分類とのずれ、国営企業との競合度の 10 本を加えて、リッジ × LightGBM を学習する。組み方は t014 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict:
    """本命と変種の学習スコア。

    Returns:
        dict: ``main`` / ``ridge`` / ``lgbm`` → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['lgbm', 'main', 'ridge']
    """
    return ml.blend(
        f"ari_hier_h3_{code_hash()}",
        lambda: (
            design_matrix({**signals.base(), **hierarchy_signals(), **cross_signals()}),
            target(3),
        ),
    )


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
    finish(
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
