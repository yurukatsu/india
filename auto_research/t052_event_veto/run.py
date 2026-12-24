"""t052: 直近 20 営業日に値幅制限の上限に張り付いた銘柄・無償増資 / 株式分割の権利落ちがあった銘柄を、新規に買わない。

インドの個人の売買が作る行き過ぎ（上限の張り付き、名目株価の引き下げへの選好）の後の下落を、t014 の組み方の
拒否として試す（:func:`auto_research.common.round9.event_veto`）。

仕様・採用の条件・診断は README と ``README.md`` §14.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t052_event_veto.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.round9 import event_veto
from auto_research.common.taxbuild import tax_build

TRIAL = "t052"
NAME = "event_veto"
SUMMARY = "直近 20 営業日に上限の張り付き・無償 / 分割の権利落ちがあった銘柄を新規に買わない（0.85 以下に抑える）"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアに拒否を当てて組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    builders = {
        "main": lambda s: tax_build(event_veto(s)),
        "diag_lock": lambda s: tax_build(event_veto(s, ("lock",))),
        "diag_bonus": lambda s: tax_build(event_veto(s, ("bonus",))),
    }
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT, score_fn=event_veto)


if __name__ == "__main__":
    main()
