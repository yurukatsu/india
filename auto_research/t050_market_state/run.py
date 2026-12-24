"""t050: 相場の状態 6 本を LightGBM に渡し、特徴量の効き方を相場で変えられるようにする。

GKX の銘柄特性 × マクロの交差項に当たるものを、木のモデルに学ばせる。状態は毎月 1 つの値（全銘柄で同じ）で、
目的変数は横断面のパーセンタイルなので、状態は特徴量との組み合わせを通してだけ効く
（:func:`auto_research.common.round9.market_states`）。リッジは t014 のまま。

仕様・採用の条件・診断は README と ``README.md`` §14.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t050_market_state.run``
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

TRIAL = "t050"
NAME = "market_state"
SUMMARY = "相場の状態 6 本（市場の 1・12 か月リターン、ボラ、リターンの散らばり、小型 − 大型、ルピー）を LightGBM に足し、t014 のリッジと合成する"
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict[str, pd.DataFrame]:
    """t014 のリッジ × 相場の状態付き LightGBM の合成。

    Returns:
        dict[str, pd.DataFrame]: ``main``（合成）、``ridge``（t014 のまま）、``lgbm``（状態付き）。
    """

    def build() -> pd.DataFrame:
        X = round9.add_market_states(
            design_matrix({**load_signals(), **extra_signals()})
        )
        print(f"  design matrix with market states: {X.shape}", flush=True)
        return ml.walkforward(X, target(3), 3, objective="regression")

    tag = f"lgbm_mstate_{_file_tag(Path(round9.__file__))}"
    lgbm = ml.cached(tag, build)
    ridge = importlib.import_module(
        "auto_research.t014_linear_tree_blend.run"
    ).scores()["ridge"]
    main = combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)})
    return {"main": main, "ridge": ridge, "lgbm": lgbm}


def main() -> None:
    """学び、族 (b) で判定して記録する（診断は状態付き LightGBM 単独 = ``diag_lgbm``）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    sc = scores()
    run_family_b(TRIAL, NAME, SUMMARY, sc, OUT, diags={"lgbm": sc["lgbm"]})


if __name__ == "__main__":
    main()
