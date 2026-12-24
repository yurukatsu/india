"""t020: 学習スコアに合う組み方を、閾値の格子で調べる（入る / 出る閾値、判断の間隔、ウェイト）。

組み方（上位 10% で買い、30% 未満で売る、継続保有はドリフト）は t002 で、理論で決めた 4 ファクターのスコアに
対して決めたものだった。学習スコア（3 か月先を当てる）は、ファクターのスコアより入れ替わりが速いので、
合う閾値が違うかもしれない。

- 格子: 入る閾値 0.80 / 0.85 / 0.90 / 0.95 × 出る閾値 0.5 / 0.6 / 0.7 / 0.8（16 通り）。
- **選び方（結果を見る前に決めた）**: 各点と上下左右の隣の点の税後超過の平均が最大の点（台地の中央）。
  1 点だけの当たりを避けるため。
- 判断の間隔: 2 か月・3 か月に 1 回だけ判断する（間の月はスコアを据え置き、売買しない）。
- ウェイト: 順位に比例（``rank``）。

スコアは親の本命のまま。

実行: ``uv run python -m auto_research.t020_construction_grid.run``（10 分ほど）
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t020"
NAME = "construction_grid"
PARENT = "t014"
SUMMARY = "親の学習スコアのまま、組み方（入る / 出る閾値、判断の間隔、ウェイト）を格子で調べ、台地の中央を選ぶ"
OUT = Path(__file__).resolve().parent / "output"
ENTERS = (0.80, 0.85, 0.90, 0.95)
EXITS = (0.5, 0.6, 0.7, 0.8)
BASE = (0.90, 0.7)


def parent_score() -> pd.DataFrame:
    """親の本命スコア。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> parent_score().shape[0] > 100  # doctest: +SKIP
        True
    """
    from auto_research.t014_linear_tree_blend.run import scores

    return scores()["main"]


def frozen(score: pd.DataFrame, k: int) -> pd.DataFrame:
    """``k`` か月に 1 回だけ更新するスコア（間の月は前回の判断月の値。新しい構成銘柄は欠損）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄。
        k (int): 判断の間隔（月）。

    Returns:
        pd.DataFrame: 据え置いたスコア。

    Examples:
        >>> frozen(score, 3).loc["2010-02-28"].equals(score.loc["2010-01-31"])  # doctest: +SKIP
        True
    """
    months = data.score_months()
    s = score.reindex(index=months)
    pos = pd.Series(range(len(months)), index=months)
    decision = pos % k == 0
    return s.where(decision, axis=0).ffill(limit=k - 1)


def plateau(table: pd.DataFrame) -> pd.DataFrame:
    """格子の各点と上下左右の隣の平均（台地の高さ）。

    Args:
        table (pd.DataFrame): 行 = 入る閾値、列 = 出る閾値の値。

    Returns:
        pd.DataFrame: 同じ形の平均。

    Examples:
        >>> plateau(pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])).round(2).values.tolist()
        [[2.0, 2.33], [2.67, 3.0]]
    """
    out = table.copy()
    n_r, n_c = table.shape
    for i, j in itertools.product(range(n_r), range(n_c)):
        cells = [(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
        vals = [table.iat[a, b] for a, b in cells if 0 <= a < n_r and 0 <= b < n_c]
        out.iat[i, j] = sum(vals) / len(vals)
    return out


def main() -> None:
    """格子を評価し、台地の中央の組み方を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    score = parent_score()
    weights = {}
    for en, ex in itertools.product(ENTERS, EXITS):
        weights[f"e{en:.2f}_x{ex:.1f}"] = hysteresis_portfolio(
            score, enter=en, exit=ex, rebalance="drift"
        )
    for k in (2, 3):
        weights[f"every{k}m"] = hysteresis_portfolio(
            frozen(score, k), enter=BASE[0], exit=BASE[1], rebalance="drift"
        )
    weights["rank_weight"] = hysteresis_portfolio(
        score, enter=BASE[0], exit=BASE[1], rebalance="drift", weighting="rank"
    )
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / f"compare_{PARENT}.csv")
    grid = pd.DataFrame(
        {
            ex: {
                en: evals[f"e{en:.2f}_x{ex:.1f}"].metrics["dev_at_excess"]
                for en in ENTERS
            }
            for ex in EXITS
        }
    )
    grid.index.name, grid.columns.name = "enter", "exit"
    flat = plateau(grid)
    grid.round(3).to_csv(OUT / "grid_at_excess.csv")
    flat.round(3).to_csv(OUT / "grid_plateau.csv")
    print("税後超過の格子:\n", grid.round(2).to_string())
    print("台地の高さ:\n", flat.round(2).to_string())
    en, ex = flat.stack().idxmax()
    chosen = f"e{en:.2f}_x{ex:.1f}"
    print(f"選んだ組み方: {chosen}")
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + f"（選んだのは入る {en:.2f}・出る {ex:.1f}）",
        weights[chosen],
        OUT,
        variants=evals,
        score=score,
    )


if __name__ == "__main__":
    main()
