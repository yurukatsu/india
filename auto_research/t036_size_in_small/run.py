"""t036: MSCI India 非採用銘柄の中での大きさ（採用への近さ）を t014 のスコアに重み 0.2 で上乗せする。

仕様・採用の条件・診断は README と ``README.md`` §12.3（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t036_size_in_small.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import angles
from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import overlay, run_family_a
from auto_research.common.taxbuild import tax_build

TRIAL = "t036"
NAME = "size_in_small"
SUMMARY = "t014 のスコアに、MSCI India 非採用銘柄の中での浮動株時価総額の順位を重み 0.2 で上乗せ（採用銘柄はスコアのまま）"
OUT = Path(__file__).resolve().parent / "output"
SIGNAL = "incl_nonmember"


def main() -> None:
    """10 スコアに上乗せを当てて組み、評価し、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    sig = angles.all_signals()[SIGNAL]
    builders = {
        "main": lambda s: tax_build(overlay(s, sig, 0.2)),
        "diag_l10": lambda s: tax_build(overlay(s, sig, 0.1)),
        "diag_l35": lambda s: tax_build(overlay(s, sig, 0.35)),
    }
    run_family_a(
        TRIAL, NAME, SUMMARY, builders, OUT, score_fn=lambda s: overlay(s, sig, 0.2)
    )


if __name__ == "__main__":
    main()
