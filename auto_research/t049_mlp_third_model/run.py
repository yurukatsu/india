"""t049: ニューラルネット（3 層の MLP）を第 3 のモデルとして足す。

Gu, Kelly & Xiu（2020）では NN が最良で、個人投資家の多い中国でも同じだった（Leippold, Wang & Zhou 2022）。
t014 のリッジ・LightGBM と、同じ特徴量・目的変数・学び直しの MLP（:func:`auto_research.common.round9.walkforward_mlp`）
の 3 つのパーセンタイルを等ウェイトで合成する。

仕様・採用の条件・診断は README と ``README.md`` §14.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t049_mlp_third_model.run``
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ml, round9
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round7 import _file_tag, run_family_b
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t049"
NAME = "mlp_third_model"
SUMMARY = "t014 のリッジ・LightGBM に 3 層の MLP（32-16-8）を足し、3 つのパーセンタイルを等ウェイトで合成する"
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict[str, pd.DataFrame]:
    """t014 のリッジ・LightGBM と MLP の合成。

    Returns:
        dict[str, pd.DataFrame]: ``main``（3 つの合成）、``ridge``・``lgbm``（t014 のまま）、``mlp``。
    """
    state: dict[str, object] = {}

    def xy() -> tuple[pd.DataFrame, pd.Series]:
        if not state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
            state["y"] = target(3)
        return state["X"], state["y"]  # type: ignore[return-value]

    tag = f"mlp_{_file_tag(Path(round9.__file__))}"
    mlp = ml.cached(tag, lambda: round9.walkforward_mlp(*xy(), 3))
    t014 = importlib.import_module("auto_research.t014_linear_tree_blend.run").scores()
    main = combine(
        {
            "ridge": cs_pct(t014["ridge"]),
            "lgbm": cs_pct(t014["lgbm"]),
            "mlp": cs_pct(mlp),
        }
    )
    return {"main": main, "ridge": t014["ridge"], "lgbm": t014["lgbm"], "mlp": mlp}


def main() -> None:
    """学び、族 (b) で判定して記録する（診断は MLP 単独 = ``diag_mlp``）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    sc = scores()
    run_family_b(TRIAL, NAME, SUMMARY, sc, OUT, diags={"mlp": sc["mlp"]})


if __name__ == "__main__":
    main()
