"""t051: 損切り。買ってからの下落が 15% 以上の保有を順位に関係なく売り、3 か月は買い戻さない。

t014 の出口は順位（0.70 未満）だけで、買ってからの値動きを見ない。Han, Zhou & Zhu（2016）の損切りの月次版を、
組み方の規則（:class:`auto_research.common.taxbuild.StopRule`）として 10 スコアに当てる。

仕様・採用の条件・診断は README と ``README.md`` §14.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t051_stop_loss.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.taxbuild import StopRule, tax_build

TRIAL = "t051"
NAME = "stop_loss"
SUMMARY = "損切り: 保有期間の始めから −15% 以下に下げた保有を順位に関係なく売り、3 か月は新規に買わない"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアに損切りを当てて組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    builders = {
        "main": lambda s: tax_build(s, stop=StopRule(0.15, 3)),
        "diag_10pct": lambda s: tax_build(s, stop=StopRule(0.10, 3)),
        "diag_25pct": lambda s: tax_build(s, stop=StopRule(0.25, 3)),
        "diag_nocool": lambda s: tax_build(s, stop=StopRule(0.15, 0)),
    }
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT)


if __name__ == "__main__":
    main()
