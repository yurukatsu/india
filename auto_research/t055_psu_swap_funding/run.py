"""t055: 国有企業（PSU）の新規の買いを同業の民間企業に置き換え、t031 の税の資金で組む（部品の統合）。

並行プロジェクトの i003（PSU の置き換え）を、類似度のデータを使わない「GICS だけ」の形で作り直し
（:func:`auto_research.common.taxbuild.swap_entries`）、第 5 ラウンドで採用した t031 と重ねる。

仕様・採用の条件・診断は README と ``README.md`` §15.2（走らせる前に書いた）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.t055_psu_swap_funding.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common.round5 import forbid_training
from auto_research.common.round10 import psu_swap, run_child
from auto_research.common.taxbuild import tax_build

TRIAL = "t055"
NAME = "psu_swap_funding"
PARENT = "t031"
SUMMARY = (
    "t031（税の小さい順に資金を作る）に、新規に買う国有企業を同じ GICS 産業の民間企業"
    "（パーセンタイル 0.5 以上で最上位）へ置き換える規則を重ねる"
)
OUT = Path(__file__).resolve().parent / "output"
#: 並行プロジェクトの「GICS だけ」の版の結果（読むだけ。作り直しが正しいかの答え合わせ）
I003 = config.ROOT / "auto_research_india/i003_psu_substitute/output/variants.csv"


def main() -> None:
    """10 スコアで t031 と比べ、族 (a′) で判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    swap, skip = psu_swap(), psu_swap(replace=False)
    builders = {
        "main": lambda s: tax_build(s, funding="tax", swap=swap),
        "diag_t014_swap": lambda s: tax_build(s, swap=swap),
        "diag_no_buy": lambda s: tax_build(s, funding="tax", swap=skip),
    }
    _, evals, logs = run_child(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        builders,
        lambda s: tax_build(s, funding="tax"),
        OUT,
    )
    ref = float(pd.read_csv(I003, index_col=0).loc["gics_only", "dev_at_excess"])
    mine = evals["t014_diag_t014_swap"].metrics["dev_at_excess"]
    d = logs["t014_main"].loc[config.EVAL_START : config.DEV_END]
    text = (
        f"i003 の GICS だけの版（従来の台帳の税後超過）: {ref:.4f}\n"
        f"作り直した版（t014 の組み方 × 置き換え）: {mine:.4f}\n"
        f"差: {mine - ref:+.6f}\n"
        f"開発期間に置き換えた回数: {d['swapped'].sum():.0f}\n"
    )
    (OUT / "check_i003.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
