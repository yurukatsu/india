"""t013: 学習の目的変数を、トータルリターンから GEMLT の固有リターン（``srtn``）に替える。

トータルリターンの順位は、市場・業種・スタイル（規模、バリューなど）の動きに大きく左右される。その局面の
揺れは銘柄の特徴量からは予測しにくく、学習にとってはノイズになる。固有リターン（リスクモデルで市場・業種・
スタイルを除いた残り）を目的変数にすれば、銘柄固有の情報の学習に集中できるはず。逆に、スタイルの
プレミアム（例えば小型株）は学べなくなる。

- 目的変数: 3 か月先の固有リターン（月次の ``srtn`` を複利で 3 か月分、除外月は前月ファイルの
  ``fwd_srtn_1m`` で補い、その後は 0）のユニバース内パーセンタイル。
- 特徴量・学習の手順（回帰、毎年末に学び直し、3 乱数種）・組み方は t007 h3 と同じ。

本命（main）は結果を見る前に決めた（固有リターンの 3 か月）。変種: トータルリターンの 3 か月（t010 の
``regression`` と同じ）、両者の等ウェイト合成。

実行: ``uv run python -m auto_research.t013_residual_target.run``（3 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import forward_returns, load_signals
from auto_research.common import data, ml
from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t013"
NAME = "residual_target"
PARENT = "t010"
SUMMARY = (
    "学習の目的変数を 3 か月先の GEMLT 固有リターン（市場・業種・スタイルを除いた残り）のパーセンタイルに替える。"
    "特徴量・学習の手順（回帰）・組み方は t007 h3 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def residual_target(h: int) -> pd.Series:
    """``h`` か月先の固有リターンのユニバース内パーセンタイル（縦持ち）。

    Args:
        h (int): 月数。

    Returns:
        pd.Series: (月, 銘柄) → パーセンタイル。

    Examples:
        >>> residual_target(3).groupby(level=0).mean().round(2).unique()  # doctest: +SKIP
        array([0.5])
    """
    fwd = forward_returns(data.returns("srtn"), h)
    mem = (
        data.members()
        .reindex(index=fwd.index, columns=fwd.columns)
        .fillna(False)
        .astype(bool)
    )
    y = fwd.where(mem).rank(axis=1, pct=True).stack().dropna()
    y.index.names = ["month", "bid"]
    return y


def scores() -> dict:
    """本命と変種のスコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['blend', 'main', 'total_h3']
    """
    state: dict = {}

    def X():
        if "X" not in state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
        return state["X"]

    res = ml.cached(
        "regression_res_h3", lambda: ml.walkforward(X(), residual_target(3), 3)
    )
    tot = ml.cached("regression_h3", lambda: ml.walkforward(X(), target(3), 3))
    return {
        "main": res,
        "total_h3": tot,
        "blend": combine({"res": cs_pct(res), "tot": cs_pct(tot)}),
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
