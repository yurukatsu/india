"""t061: モデルの意見が割れる銘柄の順位を下げる（予測の平均 − 1 × 標準偏差）。

t060 の 30 モデルの予測を月ごとに標準化し、モデルにわたる平均と標準偏差を取る
（:func:`auto_research.common.ensemble.forecast_stats`）。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- uv run python -m auto_research.t061_forecast_disagreement.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import ensemble
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round7 import run_family_b, veto
from auto_research.t060_month_block_bagging.run import predictions
from auto_research.t060_month_block_bagging.run import scores as t060_scores

TRIAL = "t061"
NAME = "forecast_disagreement"
SUMMARY = (
    "t060 の 30 モデルの予測の平均から標準偏差を引いた値で順位を付け、"
    "リッジと合成する（意見の割れる銘柄を避ける）"
)
OUT = Path(__file__).resolve().parent / "output"


def scores() -> dict[str, pd.DataFrame]:
    """本命と診断のスコア。

    Returns:
        dict[str, pd.DataFrame]: ``main``（係数 1）、``k2``（係数 2）、``veto``（不一致の上位 20% を新規に買わない）。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['k2', 'main', 'veto']
    """
    base = t060_scores()
    mean, sd = ensemble.forecast_stats(predictions("block"))
    r = cs_pct(base["ridge"])

    def lcb(k: float) -> pd.DataFrame:
        return combine({"ridge": r, "lgbm": cs_pct(mean - k * sd)})

    return {"main": lcb(1.0), "k2": lcb(2.0), "veto": veto(base["main"], sd, 0.2)}


def main() -> None:
    """族 (b) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    sc = scores()
    diags = {
        "k2": sc["k2"],
        "veto": sc["veto"],
        "t060": t060_scores()["main"],
    }
    run_family_b(TRIAL, NAME, SUMMARY, sc, OUT, diags=diags)


if __name__ == "__main__":
    main()
