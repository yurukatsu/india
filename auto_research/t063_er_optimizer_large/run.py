"""t063: a15 の期待リターンを、税とインパクト入りの最適化に入れて 2.5 億ドルを組む（TE は t062 にそろえる）。

仕様・採用の条件・診断は README と ``README.md`` §18（走らせる前に書いた）。手順は
:func:`auto_research.common.round11.run_slot`。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t063_er_optimizer_large.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round11 import run_slot

TRIAL = "t063"
NAME = "er_optimizer_large"
PARENT = "t057"
SUMMARY = "a15 の期待リターン（規模別の t014 + 国有企業）を税とインパクト入りの最適化に入れ、推定 TE を t062 にそろえて 2.5 億ドルを組む（国有企業は BM の半分以上を持つ）"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアで組み、t062 と比べ、族 (e) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    run_slot(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        OUT,
        base="t062",
        aum=250e6,
    )


if __name__ == "__main__":
    main()
