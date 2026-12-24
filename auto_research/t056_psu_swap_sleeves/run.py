"""t056: 国有企業の置き換えを、t032 の 3 つの袖に重ねる（大きい運用額の側の統合）。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t056_psu_swap_sleeves.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.round5 import forbid_training
from auto_research.common.round10 import panel_net, psu_swap, run_child
from auto_research.common.taxbuild import sleeve_build

TRIAL = "t056"
NAME = "psu_swap_sleeves"
PARENT = "t032"
SUMMARY = (
    "t032（3 つの袖を 1 か月ずつずらして組み直す）に、新規に買う国有企業を同じ GICS 産業の"
    "民間企業へ置き換える規則を重ねる"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアで t032 と比べ、族 (a′) で判定して記録する（2.5 億ドルのインパクト控除後の差も書く）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    swap, skip = psu_swap(), psu_swap(replace=False)
    builders = {
        "main": lambda s: sleeve_build(s, 3, swap=swap),
        "diag_no_buy": lambda s: sleeve_build(s, 3, swap=skip),
    }
    _, evals, _ = run_child(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        builders,
        lambda s: sleeve_build(s, 3),
        OUT,
    )
    me, rob = panel_net(evals)
    table = pd.concat([pd.DataFrame({"t014": me}).T, rob])
    table.to_csv(OUT / "panel_net250.csv", float_format="%.4f")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
