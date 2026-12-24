"""t043: GEMLT のリスクと税・コストを入れた平均分散の最適化で組む。

これまでの組み方はすべてルール型（上位 10% で買い 30% 未満で売る）で、リスクモデルは評価にしか使っていない。
Moehle, Kochenderfer, Boyd & Ang (JOTA 2021) の税を考えた組み方にならい、毎月、期待超過（Grinold の式）−
能動分散 − 売買コスト − 売りで実現する税を最大にする（:func:`auto_research.common.round8.optimize_build`）。

仕様・採用の条件・診断は README と ``README.md`` §13.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t043_risk_optimizer.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.round8 import OptSpec, optimize_build

TRIAL = "t043"
NAME = "risk_optimizer"
SUMMARY = (
    "GEMLT のリスク（BM との能動分散、λ = 8）と、売買コスト・売りで実現する税（先頭ロット）を入れた"
    "平均分散の最適化で組む（期待超過は IC 0.08 の Grinold の式、1 銘柄 3% 以下）"
)
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアを最適化で組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    builders = {
        "main": lambda s: optimize_build(s, OptSpec()),
        "diag_lam4": lambda s: optimize_build(s, OptSpec(lam=4.0)),
        "diag_lam16": lambda s: optimize_build(s, OptSpec(lam=16.0)),
        "diag_notax": lambda s: optimize_build(s, OptSpec(tax=False)),
    }
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT)


if __name__ == "__main__":
    main()
