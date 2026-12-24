"""s09: 季節のシグナルの単独の強さ（第 2 ラウンド）。

計画（[PLAN_round2.md](../../PLAN_round2.md) の s09）の 2 本を :mod:`auto_research_india.common.sig_season` で作り、
:func:`auto_research_india.common.standalone.scan` で、それだけで組んだロングオンリーとして評価する（年に 1 か月だけ
有効。判定は有効な月 10 以上・サブ期間 3 か月以上）。

判定とは別に、季節の対照（結果を見る前に決めた）を書く: シグナルの元（12 か月の負け組・PSU のフラグ）を
すべての月で同じ部品にかけ、対象の月（3 月 / 1 月のスコア月）の Q5 − EW がほかの月と違うかを見る。

出力（``output/``）:

- ``standalone.csv`` / ``standalone_monthly.pkl``: 評価の表と月次系列
- ``season_contrast.csv``: 暦の月ごとの Q5 − EW（%/月）と、対象の月・ほかの月の比較

実行: ``uv run python -m auto_research_india.analysis.s09_season_standalone.run``（キャッシュがあれば 1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research_india.common import sig_season as ss
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"


def main() -> None:
    """季節のシグナルを単独で評価して ``output/standalone.csv`` に、季節の対照を ``season_contrast.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    table, monthly = sa.scan(ss.specs(), n_jobs=2)
    sa.save_scan(table, monthly, OUT)
    cols = [c for c in sa.MAIN_COLS if c in table.columns]
    print(table[cols].round(2).to_string())
    contrast = ss.season_contrast()
    contrast.round(4).to_csv(OUT / "season_contrast.csv")
    print(contrast.round(2).to_string())


if __name__ == "__main__":
    main()
