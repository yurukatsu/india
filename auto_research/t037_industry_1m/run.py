"""t037: 業種の 1 か月モメンタムを t014 のスコアに重み 0.2 で上乗せする。

仕様・採用の条件・診断は README と ``README.md`` §12.3（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t037_industry_1m.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import angles
from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import overlay, run_family_a
from auto_research.common.taxbuild import tax_build

TRIAL = "t037"
NAME = "industry_1m"
SUMMARY = "t014 のスコアに、業種（GICS 産業グループ）の当月の時価総額加重リターンの順位を重み 0.2 で上乗せ（業種モメンタム）"
OUT = Path(__file__).resolve().parent / "output"
SIGNAL = "im_1m"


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
