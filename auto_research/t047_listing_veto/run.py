"""t047: 上場から 24 か月未満の銘柄を新規に買わない。

インドの IPO の長期の低迷（結果は割れている）を、t014 の組み方の拒否として試す。上場からの月数は、日次の
終値が初めて付いた日から数える（:func:`auto_research.common.round8.listing_age`）。

仕様・採用の条件・診断は README と ``README.md`` §13.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t047_listing_veto.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.round8 import listing_veto
from auto_research.common.taxbuild import tax_build

TRIAL = "t047"
NAME = "listing_veto"
SUMMARY = "上場から 24 か月未満の銘柄を新規に買わない（スコアを 0.85 以下に抑える。保有中なら 0.70 を割るまで持つ）"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアに拒否を当てて組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    builders = {
        "main": lambda s: tax_build(listing_veto(s, 24)),
        "diag_12m": lambda s: tax_build(listing_veto(s, 12)),
        "diag_36m": lambda s: tax_build(listing_veto(s, 36)),
    }
    run_family_a(
        TRIAL, NAME, SUMMARY, builders, OUT, score_fn=lambda s: listing_veto(s, 24)
    )


if __name__ == "__main__":
    main()
