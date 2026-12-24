"""t066: t062 の最適化の袖（t057）を、a15 の期待リターンで解いた最適化に差し替える。

仕様・採用の条件・診断は README と ``README.md`` §18（走らせる前に書いた）。手順は
:func:`auto_research.common.round11.run_slot`。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t066_er_optimizer_sleeve.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round11 import run_slot

TRIAL = "t066"
NAME = "er_optimizer_sleeve"
PARENT = "t062"
SUMMARY = "t062 の 3 つの袖のうち最適化の袖を、a15 の期待リターンと国有企業の下限を入れた版（λ = 4）に差し替える"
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
        as_sleeve=True,
    )


if __name__ == "__main__":
    main()
