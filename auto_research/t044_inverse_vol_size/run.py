"""t044: 新規組入の目標ウェイトをボラティリティの逆数に比例させる。

t014 の組み方（上位 10% で買い 30% 未満で売る、継続保有はドリフト）のまま、新規に買う銘柄の大きさの比だけを
``1 / σ``（月次トータルリターンの直近 36 か月の標準偏差）にする。t008（時価総額）・t023（順位）とは別の軸。

仕様・採用の条件・診断は README と ``README.md`` §13.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t044_inverse_vol_size.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.round5 import forbid_training
from auto_research.common.round7 import run_family_a
from auto_research.common.round8 import inverse_vol_sizer
from auto_research.common.taxbuild import tax_build

TRIAL = "t044"
NAME = "inverse_vol_size"
SUMMARY = "t014 の組み方のまま、新規組入の目標ウェイトを 1/σ（月次リターンの直近 36 か月）に比例させる"
OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """10 スコアで組み、族 (a) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    builders = {
        "main": lambda s: tax_build(s, sizer=inverse_vol_sizer(1.0)),
        "diag_pow2": lambda s: tax_build(s, sizer=inverse_vol_sizer(2.0)),
        "diag_pow05": lambda s: tax_build(s, sizer=inverse_vol_sizer(0.5)),
    }
    run_family_a(TRIAL, NAME, SUMMARY, builders, OUT)


if __name__ == "__main__":
    main()
