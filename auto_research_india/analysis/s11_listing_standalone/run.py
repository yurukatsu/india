"""s11: 上場のライフサイクル（SEBI のロックイン・IPO）のシグナルの単独の強さ（第 3 ラウンド）。

計画（[PLAN_round3.md](../../PLAN_round3.md) の s11）のシグナルを :mod:`auto_research_india.common.sig_listing` で作り、
:func:`auto_research_india.common.standalone.scan` で 1 本ずつ、それだけで組んだロングオンリーとして評価する。

出力（``output/``）: ``standalone.csv`` / ``standalone_monthly.pkl``（評価の表と月次系列）

実行: ``uv run python -m auto_research_india.analysis.s11_listing_standalone.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research_india.common import sig_listing as sig
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """シグナルを単独で評価して ``output/standalone.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    table, monthly = sa.scan(sig.specs(), n_jobs=2)
    sa.save_scan(table, monthly, OUT)
    cols = [c for c in sa.MAIN_COLS if c in table.columns]
    print(table[cols].round(2).to_string())


if __name__ == "__main__":
    main()
