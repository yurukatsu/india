"""t054: リッジと LightGBM の順位の平均ではなく、低い方（両方が高いときだけ高い）で合成する。

2 つのモデルが揃って推す銘柄だけを新規に買う（:func:`auto_research.common.round9.consensus`）。学び直しは無く、
t014 の保存済みのリッジ・LightGBM のスコアを使う。

仕様・採用の条件・診断は README と ``README.md`` §14.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t054_consensus_combine.run``
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_b
from auto_research.common.round9 import consensus

TRIAL = "t054"
NAME = "consensus_combine"
SUMMARY = "t014 のリッジと LightGBM のパーセンタイルの低い方で合成する（両方が推す銘柄だけを上位に）"
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict[str, pd.DataFrame]:
    """t014 のリッジ・LightGBM の min / max 合成。

    Returns:
        dict[str, pd.DataFrame]: ``main``（min）、``max``、``ridge``・``lgbm``（t014 のまま）。
    """
    t014 = importlib.import_module("auto_research.t014_linear_tree_blend.run").scores()
    return {
        "main": consensus(t014["ridge"], t014["lgbm"], "min"),
        "max": consensus(t014["ridge"], t014["lgbm"], "max"),
        "ridge": t014["ridge"],
        "lgbm": t014["lgbm"],
    }


def main() -> None:
    """族 (b) で判定して記録する（診断は max）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    sc = scores()
    run_family_b(TRIAL, NAME, SUMMARY, sc, OUT, diags={"max": sc["max"]})


if __name__ == "__main__":
    main()
