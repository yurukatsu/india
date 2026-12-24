"""t038: a11 の新しい観点 8 本を学習の特徴量に足し、t014 と同じ手順で学び直す。

仕様・採用の条件・診断は README と ``README.md`` §12.3（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t038_angle_features.run``
（学習に 5〜10 分）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import angles
from auto_research.common.round7 import model_scores, run_family_b
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t038"
NAME = "angle_features"
SUMMARY = "a11 の新しい観点 8 本（季節性 2、業種モメンタム 2、採用への近さ 2、相関でつながる銘柄 2）を特徴量に足し、t014 と同じ手順で学び直す"
OUT = Path(__file__).resolve().parent / "output"


def xy() -> tuple[pd.DataFrame, pd.Series]:
    """特徴量（t014 の 195 本 + 新しい観点 8 本）と目的変数（3 か月先のパーセンタイル）。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 特徴量の行列と目的変数。
    """
    sig = {**load_signals(), **extra_signals()}
    sig.update({f"ang:{k}": v for k, v in angles.all_signals().items()})
    return design_matrix(sig), target(3)


def main() -> None:
    """学び、t014 の組み方で組み、族 (b) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    new = model_scores("angles", xy, extra_files=(Path(angles.__file__),))
    run_family_b(TRIAL, NAME, SUMMARY, new, OUT)


if __name__ == "__main__":
    main()
