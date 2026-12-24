"""t048: TE を t014 にそろえた最適化（t043 の第 2 波）。

t043 は事前の TE が平均 4.6% で、t014（実現 9.9%）の半分以下のリスクしか取っていなかった。主指標の差が
「リスクを取っていない」だけなのかを分けるため、λ の罰則の代わりに「事前の TE ≤ 10%」の制約で、期待超過 −
コスト − 税を最大にする（:class:`auto_research.common.round8.OptSpec` の ``te_max``）。

仕様・採用の条件・診断は README と ``README.md`` §13.4（t043 の結果を見た後、走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t048_te_matched_optimizer.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.round8 import OptSpec, optimize_build

TRIAL = "t048"
NAME = "te_matched_optimizer"
SUMMARY = (
    "t043 の最適化で、λ の罰則の代わりに事前の TE ≤ 10%（t014 の実現 TE に合わせる）の制約を付け、"
    "期待超過 − コスト − 税を最大にする"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアを TE 制約付きの最適化で組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    builders = {
        "main": lambda s: optimize_build(s, OptSpec(te_max=0.10)),
        "diag_te7": lambda s: optimize_build(s, OptSpec(te_max=0.07)),
        "diag_te13": lambda s: optimize_build(s, OptSpec(te_max=0.13)),
    }
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT)


if __name__ == "__main__":
    main()
