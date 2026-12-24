"""t058: 小型株に逆風の局面では、新規の買いを大型・中型の中の上位だけにする。

小型 − 大型・中型の等ウェイトのリターンの直近 12 か月の累積が負なら逆風とみなす
（:func:`auto_research.common.round10.size_headwind` / ``regime_build``）。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t058_size_regime.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research.common.round5 import forbid_training
from auto_research.common.round10 import regime_build, run_child, size_headwind
from auto_research.common.taxbuild import tax_build

TRIAL = "t058"
NAME = "size_regime"
PARENT = "t014"
SUMMARY = (
    "小型 − 大型・中型の 12 か月リターンが負の月は、新規の買いを大型・中型の中の"
    "上位 20% だけにする"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアで t014 の組み方と比べ、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    h12, h6 = size_headwind(12), size_headwind(6)
    always = pd.Series(True, index=data.score_months())
    builders = {
        "main": lambda s: regime_build(s, h12),
        "diag_6m": lambda s: regime_build(s, h6),
        "diag_placebo": lambda s: regime_build(s, ~h12),
        "diag_always_big": lambda s: regime_build(s, always),
    }
    _, _, logs = run_child(TRIAL, NAME, PARENT, SUMMARY, builders, tax_build, OUT)
    logs["t014_main"].to_csv(OUT / "build_log_main.csv", float_format="%.6g")


if __name__ == "__main__":
    main()
