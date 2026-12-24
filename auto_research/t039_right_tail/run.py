"""t039: 目的変数を右の裾（3 か月先リターンが上位 10% か）に替えて学ぶ。

仕様・採用の条件・診断は README と ``README.md`` §12.3（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t039_right_tail.run``
（学習に 5〜10 分）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common.round7 import model_scores, run_family_b
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t039"
NAME = "right_tail"
SUMMARY = "目的変数を「3 か月先リターンが上位 10% か（1 / 0）」に替え、t014 と同じ特徴量・手順（リッジ + LightGBM 回帰 = 確率の推定）で学ぶ"
OUT = Path(__file__).resolve().parent / "output"


def xy() -> tuple[pd.DataFrame, pd.Series]:
    """特徴量（t014 の 195 本）と目的変数（3 か月先のパーセンタイルが 0.9 以上なら 1）。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 特徴量の行列と目的変数。
    """
    X = design_matrix({**load_signals(), **extra_signals()})
    return X, (target(3) >= 0.9).astype(float)


def main() -> None:
    """学び、t014 の組み方で組み、族 (b) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    new = model_scores("tail_q90", xy)
    run_family_b(TRIAL, NAME, SUMMARY, new, OUT)


if __name__ == "__main__":
    main()
