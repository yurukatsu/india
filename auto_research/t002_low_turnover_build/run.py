"""t002: t001 と同じスコアのまま、組み方だけで回転と税を減らす。

変えるのは 2 つ（スコアは t001 と同じ）:

1. **入りは厳しく、出は緩く**（ヒステリシス）: 上位 ``enter`` に入ったら買い、``exit`` を下回るまで持ち続ける。
2. **バンド付きドリフト**: 継続保有は目標（等ウェイト）から ±``band`` 倍に収まる限り売買しない。

グリッド（開発期間の税後超過で選ぶ）: ``enter`` {0.8, 0.9} × ``exit`` {0.8, 0.7, 0.6, 0.5} ×
リバランス {毎月等ウェイトに戻す, バンド 0.5, ドリフト}。

実行: ``uv run python -m auto_research.t002_low_turnover_build.run``
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many, finish_trial, metrics_frame
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t001_textbook_mf.run import build_score

TRIAL = "t002"
NAME = "low_turnover_build"
PARENT = "t001"
OUT = Path(__file__).resolve().parent / "output"
ENTERS = (0.8, 0.9)
EXITS = (0.8, 0.7, 0.6, 0.5)
REBALANCES = (("full", 0.0), ("band", 0.5), ("drift", 0.0))


def variant_name(enter: float, exit: float, rebalance: str, band: float) -> str:
    """変種の名前を返す。

    Args:
        enter (float): 組入の閾値。
        exit (float): 売却の閾値。
        rebalance (str): リバランス方式。
        band (float): バンド幅。

    Returns:
        str: 例 ``e0.9_x0.6_band0.5``。

    Examples:
        >>> variant_name(0.9, 0.6, "band", 0.5)
        'e0.9_x0.6_band0.5'
    """
    rb = f"band{band}" if rebalance == "band" else rebalance
    return f"e{enter}_x{exit}_{rb}"


def main() -> None:
    """グリッドを評価し、開発期間の税後超過が最大の変種を採用して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    score = build_score()
    weights: dict[str, pd.DataFrame] = {}
    for enter, exit, (rebalance, band) in itertools.product(ENTERS, EXITS, REBALANCES):
        if exit > enter:
            continue
        weights[variant_name(enter, exit, rebalance, band)] = hysteresis_portfolio(
            score, enter=enter, exit=exit, rebalance=rebalance, band=band
        )
    evals = evaluate_many(weights)
    table = metrics_frame(evals).sort_values("dev_at_excess", ascending=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(2).to_string())
    best = table.index[0]
    summary = (
        f"t001 のスコアのまま組み方だけ変更: 上位 {1 - float(best.split('_')[0][1:]):.0%} で買い、"
        f"順位が {float(best.split('_')[1][1:]):.0%} を下回るまで持つ。リバランスは {best.split('_')[2]}"
        "（24 点のグリッドから開発期間の税後超過で選択）"
    )
    finish_trial(TRIAL, NAME, PARENT, summary, weights[best], OUT, variants=evals)


if __name__ == "__main__":
    main()
