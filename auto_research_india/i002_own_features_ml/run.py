"""i002: 保有者構成から作った構造の特徴量 13 本を、t014 の学習（リッジ × LightGBM）に加える。

t014 の 195 本には保有者構成の素の値（各内訳の % と変化）がすでに入っている。ここで加えるのは、インドの制度・
所有構造に沿って作り直した特徴量（``common/structure.py`` の ``own:*``）:

- 支配株主の型: MNC 子会社・PSU・国内企業グループ・創業家・支配株主なし（0/1）
- 最低浮動株規制（MPS）の超過分、支配の強さ
- 政府・事業会社・個人の持分の 12 か月変化、プロモーターの買い / 売り（0/1）、保有構成の変わりやすさ

素の % を順位にすると、0 が大半の内訳（政府・外国）は同順位の塊になり、閾値（過半の支配、75% 規制）が
線形のリッジでは表しにくい。型のフラグで直接与えると拾いやすくなるか、を確かめる。

- 本命（結果を見る前に決めた）: ``main``（リッジ × LightGBM の等ウェイト）。学習の手順・目的変数（3 か月先）・
  組み方は t014 と同じ。親は t014。
- 変種: ``ridge`` / ``lgbm`` 単独。

実行: ``uv run python -m auto_research_india.i002_own_features_ml.run``（10 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import ml, signals
from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, target
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import code_hash, ownership_signals

TRIAL = "i002"
NAME = "own_features_ml"
PARENT = "t014"
SUMMARY = (
    "t014 の 195 本に、保有者構成から作り直した構造の特徴量 13 本（支配株主の型・MPS 超過・持分の変化・"
    "プロモーターの売買）を加えて、リッジ × LightGBM を学習する。組み方は t014 と同じ"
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
        f"ari_own_h3_{code_hash()}",
        lambda: (design_matrix({**signals.base(), **ownership_signals()}), target(3)),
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
