"""t064: t063 と同じ期待リターンの最適化で 2,500 万ドルを組む（TE は t032 にそろえる）。

仕様・採用の条件・診断は README と ``README.md`` §18（走らせる前に書いた）。手順は
:func:`auto_research.common.round11.run_slot`。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t064_er_optimizer_mid.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round11 import run_slot

TRIAL = "t064"
NAME = "er_optimizer_mid"
PARENT = "t063"
SUMMARY = "t063 と同じ最適化を 2,500 万ドルで解き、推定 TE を t032 にそろえる"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアで組み、t032 と比べ、族 (e) で判定して記録する。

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
        base="t032",
        aum=25e6,
    )


if __name__ == "__main__":
    main()
