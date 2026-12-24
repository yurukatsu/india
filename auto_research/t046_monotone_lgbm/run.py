"""t046: LightGBM に、学習期間の IC の符号で単調性の制約を付ける。

t016・t038 で、特徴量を足すと LightGBM が崩れた（リッジは崩れない）。経済的な事前知識（ここでは学習期間の
IC の符号）で木の形を縛れば、過剰適合が減るかもしれない（Bank of England WP 2025、Fisher, Puelz & Carvalho
2020）。毎年の学習データだけで、|t| ≥ 3 の特徴量にその符号の単調性の制約を付ける
（:func:`auto_research.common.round8.monotone_signs`）。リッジは t014 のまま。

仕様・採用の条件・診断は README と ``README.md`` §13.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t046_monotone_lgbm.run``
（学習に 10〜20 分）
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ml, round8
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round7 import _file_tag, run_family_b
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t046"
NAME = "monotone_lgbm"
SUMMARY = "LightGBM に学習期間の IC の符号で単調性の制約（|t| ≥ 3 の特徴量）を付け、t014 のリッジと合成する"
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict[str, pd.DataFrame]:
    """t014 のリッジ × 単調性の制約付き LightGBM の合成。

    Returns:
        dict[str, pd.DataFrame]: ``main``（合成）、``ridge``（t014 のまま）、``lgbm``（制約付き）。
    """
    state: dict[str, object] = {}

    def xy() -> tuple[pd.DataFrame, pd.Series]:
        if not state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
            state["y"] = target(3)
        return state["X"], state["y"]  # type: ignore[return-value]

    tag = f"mono3_{_file_tag(Path(round8.__file__))}"
    lgbm = ml.cached(
        f"lgbm_{tag}", lambda: round8.walkforward_custom(*xy(), 3, "lgbm", mono_t=3.0)
    )
    ridge = importlib.import_module(
        "auto_research.t014_linear_tree_blend.run"
    ).scores()["ridge"]
    main = combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)})
    return {"main": main, "ridge": ridge, "lgbm": lgbm}


def main() -> None:
    """学び、族 (b) で判定して記録する（診断は制約付き LightGBM 単独 = ``diag_lgbm``）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    run_family_b(TRIAL, NAME, SUMMARY, scores(), OUT)


if __name__ == "__main__":
    main()
