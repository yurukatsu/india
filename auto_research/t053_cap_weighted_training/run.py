"""t053: 学習の行を √ 時価総額で重み付けする（月ごとの重みの合計は変えない）。

ML の超過は極小型に集中しやすい（Avramov, Cheng & Metzker 2023）。大きい銘柄の当たり方を重く学べば、超過の
出どころが大きい側に寄り、容量が増えるかもしれない（:func:`auto_research.common.round9.cap_weight`）。

仕様・採用の条件・診断は README と ``README.md`` §14.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t053_cap_weighted_training.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import ml, round8, round9
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round7 import _file_tag, run_family_b
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

TRIAL = "t053"
NAME = "cap_weighted_training"
SUMMARY = "学習の行を √ 時価総額（月の平均で割る）で重み付けして、リッジと LightGBM を学び直して合成する"
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict[str, pd.DataFrame]:
    """時価総額で重み付けしたリッジ × LightGBM の合成。

    Returns:
        dict[str, pd.DataFrame]: ``main``（合成）、``ridge``、``lgbm``。
    """
    state: dict[str, object] = {}

    def xy() -> tuple[pd.DataFrame, pd.Series]:
        if not state:
            state["X"] = design_matrix({**load_signals(), **extra_signals()})
            state["y"] = target(3)
        return state["X"], state["y"]  # type: ignore[return-value]

    tag = "_".join(
        ["capw", _file_tag(Path(round9.__file__)), _file_tag(Path(round8.__file__))]
    )
    sw = round9.cap_weight()
    ridge = ml.cached(
        f"ridge_{tag}",
        lambda: round8.walkforward_custom(*xy(), 3, "ridge", sample_weight=sw),
    )
    lgbm = ml.cached(
        f"lgbm_{tag}",
        lambda: round8.walkforward_custom(*xy(), 3, "lgbm", sample_weight=sw),
    )
    main = combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)})
    return {"main": main, "ridge": ridge, "lgbm": lgbm}


def main() -> None:
    """学び、族 (b) で判定して記録する（診断はリッジだけ・LightGBM だけ）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    run_family_b(TRIAL, NAME, SUMMARY, scores(), OUT)


if __name__ == "__main__":
    main()
