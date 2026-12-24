"""t065: t063 と同じ期待リターンの最適化を、インパクトなしで解く（TE は t014 にそろえる）。

仕様・採用の条件・診断は README と ``README.md`` §18（走らせる前に書いた）。手順は
:func:`auto_research.common.round11.run_slot`。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t065_er_optimizer_gross.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round11 import run_slot

TRIAL = "t065"
NAME = "er_optimizer_gross"
PARENT = "t063"
SUMMARY = "t063 と同じ最適化をインパクトなしで解き、推定 TE を t014 にそろえる"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアで組み、t014 と比べ、族 (e) で判定して記録する。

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
        base="t014",
        aum=None,
    )


if __name__ == "__main__":
    main()
