"""t041: 1 か月だけ効く季節性を、何を持つかではなく、売買の時期だけに使う。

第 1 波（t035・t037）で、1 か月のシグナルをスコアに混ぜると、t014 の遅い組み方と期間が合わずに悪くなった。
何を持つかは t014 のスコアで決め、季節性は「今月売るか・買うか」だけに使う（:class:`TimingRule`）。

- 売るはずの保有（順位 0.70 未満、0.50 以上）のうち、季節性のパーセンタイルが上位 20% なら今月は売らない。
- 新規に買うはずの銘柄（順位 0.90 以上）のうち、季節性が下位 20% なら今月は買わない。
- どちらも翌月に改めて判断する（季節性は暦月ごとに変わるので、ふつうは 1 か月ずれるだけ）。

仕様・採用の条件・診断は README と ``README.md`` §12.4（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t041_trade_timing.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import angles
from auto_research.common.portfolio import cs_pct
from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.taxbuild import TimingRule, tax_build

TRIAL = "t041"
NAME = "trade_timing"
SUMMARY = (
    "t014 で、売るはずの保有は季節性（同じ暦月の過去リターン）が上位 20% なら 1 か月待ち、"
    "新規に買うはずの銘柄は季節性が下位 20% なら 1 か月待つ（何を持つかは t014 のまま）"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアに時期の規則を当てて組み、評価し、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    sig = angles.all_signals()
    seas = cs_pct(sig["seas_same"])
    ind = cs_pct(sig["im_1m"])
    builders = {
        "main": lambda s: tax_build(s, timing=TimingRule(seas)),
        "diag_sell_only": lambda s: tax_build(s, timing=TimingRule(seas, buy_q=0.0)),
        "diag_buy_only": lambda s: tax_build(s, timing=TimingRule(seas, sell_q=0.0)),
        "diag_industry": lambda s: tax_build(s, timing=TimingRule(ind)),
    }
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT)


if __name__ == "__main__":
    main()
