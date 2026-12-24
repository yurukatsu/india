"""t019: 目的変数を、順位（パーセンタイル）から大きさの残る形（z スコア）に変える。

これまでの目的変数は、3 か月先リターンのユニバース内パーセンタイルだった。外れ値に強い反面、+100% 上がった銘柄と
+20% の銘柄、−50% の銘柄と −10% の銘柄の違いを捨てている。ロングオンリーの超過は、大きく上がった少数の銘柄と、
大きく下がった銘柄を避けることに左右されるので、大きさの情報が効く可能性がある。

- 本命 ``z``: 3 か月先リターンを各月の構成銘柄の 1%・99% 点で切り詰め、各月で平均 0・標準偏差 1 にする。
  月ごとの散らばりの違いは消し、月の中の大きさの違いは残す。
- 変種 ``raw``: 切り詰めたあと平均だけを引く（散らばりの大きい月ほど学習で重くなる）。

特徴量・学習の手順・組み方は親と同じ。

実行: ``uv run python -m auto_research.t019_target_shape.run``（10 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import forward_returns, full_returns
from auto_research.common import data, ml, signals
from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t019"
NAME = "target_shape"
PARENT = "t014"
SUMMARY = (
    "目的変数を 3 か月先リターンのパーセンタイルから、1%・99% 点で切り詰めた z スコアに変える"
    "（月の中の大きさの違いを学習に残す）。特徴量・組み方は親と同じ"
)
OUT = Path(__file__).resolve().parent / "output"
WINSOR = 0.01


def target_shaped(h: int, scale: bool) -> pd.Series:
    """``h`` か月先リターンを切り詰め、各月で中心化（``scale`` なら標準化も）した目的変数。

    Args:
        h (int): 月数。
        scale (bool): 標準偏差で割るか。

    Returns:
        pd.Series: (月, 銘柄) → 目的変数。先のリターンが無ければ含まない。

    Examples:
        >>> y = target_shaped(3, scale=True)  # doctest: +SKIP
        >>> y.groupby(level=0).std().round(2).unique()  # doctest: +SKIP
        array([1.])
    """
    fwd = forward_returns(full_returns(), h)
    mem = (
        data.members()
        .reindex(index=fwd.index, columns=fwd.columns)
        .fillna(False)
        .astype(bool)
    )
    x = fwd.where(mem)
    lo = x.quantile(WINSOR, axis=1)
    hi = x.quantile(1 - WINSOR, axis=1)
    x = x.clip(lower=lo, upper=hi, axis=0)
    x = x.sub(x.mean(axis=1), axis=0)
    if scale:
        x = x.div(x.std(axis=1), axis=0)
    y = x.stack().dropna()
    y.index.names = ["month", "bid"]
    return y


def parent_signals() -> dict:
    """親の特徴量のもとになるシグナル。

    Returns:
        dict: 名前 → スコア月 × 銘柄。

    Examples:
        >>> len(parent_signals())  # doctest: +SKIP
        195
    """
    return signals.base()


def scores() -> dict:
    """本命（z スコア）と変種（中心化だけ）の学習スコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。``main`` / ``ridge`` / ``lgbm`` と ``raw_*``。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['lgbm', 'main', 'raw_lgbm', 'raw_main', 'raw_ridge', 'ridge']
    """
    cache: dict = {}

    def X() -> pd.DataFrame:
        if "X" not in cache:
            cache["X"] = design_matrix(parent_signals())
        return cache["X"]

    z = ml.blend(f"{PARENT}_z_h3", lambda: (X(), target_shaped(3, scale=True)))
    raw = ml.blend(f"{PARENT}_raw_h3", lambda: (X(), target_shaped(3, scale=False)))
    out = dict(z)
    out.update({f"raw_{k}": v for k, v in raw.items()})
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
