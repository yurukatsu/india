"""t042: t041 の診断「買いを遅らせるだけ」を、ほかの 9 スコアで確かめる。

新規に買うはずの銘柄（順位 0.90 以上）のうち、季節性（同じ暦月の過去リターン）のパーセンタイルが下位 20% なら
今月は買わない（翌月に改めて判断する）。売りは t014 のまま。t041 の 4 つの変種から一番を拾ったものなので、
族 (a) の 4 条件（特にほかの 9 スコアで 7 つ以上で正）で確かめる。

仕様・採用の条件は README と ``README.md`` §12.5（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t042_buy_timing.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import angles
from auto_research.common.portfolio import cs_pct
from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.taxbuild import TimingRule, tax_build

TRIAL = "t042"
NAME = "buy_timing"
SUMMARY = (
    "t014 で、新規に買うはずの銘柄は季節性（同じ暦月の過去リターン）が下位 20% なら 1 か月待つ"
    "（t041 の診断を 9 スコアで確認）"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアに買いの時期の規則を当てて組み、評価し、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    seas = cs_pct(angles.all_signals()["seas_same"])
    builders = {"main": lambda s: tax_build(s, timing=TimingRule(seas, sell_q=0.0))}
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT)


if __name__ == "__main__":
    main()
