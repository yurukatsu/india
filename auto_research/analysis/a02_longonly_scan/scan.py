"""シグナル単独のロングオンリー税後成績（開発期間）。

a01 の IC は横断面全体の相関で、効き目の大半が下位（避けるべき銘柄）から来るシグナルでも大きく出る。
ロングオンリーで MSCI India に勝てるかは、上位を実際に組んだときの税後超過で見ないと分からない
（t003 で、12 か月 IC が最強の低リスクのテーマが、上位を組むとむしろ足を引っ張った）。

そこで a01 で IC が目立ったシグナル（|IC12| ≥ 0.05 または |IC1| ≥ 0.035、IC の符号の向き）と t003 の
5 テーマを、それぞれ単独のスコアとして t002 の組み方（上位 10% で買い 30% 未満で売る、ドリフト）で組み、
``common.evaluate`` の指標を並べる。参考に、毎月上位 20% を組み直す版の税引前超過も出す。

実行: ``uv run python -m auto_research.analysis.a02_longonly_scan.scan``（2〜3 分）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common.evaluate import evaluate_many, metrics_frame
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t003_slow_themes.run import theme_scores

OUT = Path(__file__).resolve().parent / "output"
SCAN = (
    Path(__file__).resolve().parents[1]
    / "a01_signal_scan"
    / "output"
    / "signal_scan.csv"
)
DUPLICATES = {
    "core:gpa_act_fy",
    "core:tmv_usd",
    "core:mv_usd",
    "core:ta_grw_fy",
    "core:sgi",
    "core:rev3p",
    "core:rev1p",
}


def candidates() -> dict[str, tuple[pd.DataFrame, int]]:
    """評価するシグナルと向きを返す。

    Returns:
        dict[str, tuple[pd.DataFrame, int]]: 名前 → (スコア, 向き)。向きは a01 の IC12（無ければ IC1）の符号。

    Examples:
        >>> len(candidates()) > 30  # doctest: +SKIP
        True
    """
    scan = pd.read_csv(SCAN, index_col=0)
    pick = scan[(scan["ic12"].abs() >= 0.05) | (scan["ic1"].abs() >= 0.035)]
    pick = pick[~pick.index.isin(DUPLICATES) & (pick["coverage"] >= 0.8)]
    sig = load_signals()
    out = {}
    for name, row in pick.iterrows():
        sign = (
            1 if (row["ic12"] if abs(row["ic12"]) >= 0.05 else row["ic1"]) > 0 else -1
        )
        out[name] = (sig[name], sign)
    for theme, panel in theme_scores().items():
        out[f"theme:{theme}"] = (panel, 1)
    return out


def main() -> None:
    """全候補を組んで評価し、``output/longonly_scan.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    cands = candidates()
    weights = {}
    for name, (panel, sign) in cands.items():
        score = panel * sign
        weights[name] = hysteresis_portfolio(
            score, enter=0.9, exit=0.7, rebalance="drift"
        )
        weights[f"{name}|full20"] = hysteresis_portfolio(
            score, enter=0.8, exit=0.8, rebalance="full"
        )
    evals = evaluate_many(weights)
    table = metrics_frame(evals)
    main_rows = table.loc[[n for n in table.index if "|full20" not in n]].copy()
    full = table.loc[[n for n in table.index if "|full20" in n]].copy()
    full.index = [n.replace("|full20", "") for n in full.index]
    main_rows["full20_pretax"] = full["dev_pretax_excess"]
    main_rows["full20_at"] = full["dev_at_excess"]
    main_rows["full20_turnover"] = full["dev_turnover"]
    main_rows["sign"] = [cands[n][1] for n in main_rows.index]
    main_rows = main_rows.sort_values("dev_at_excess", ascending=False)
    main_rows.round(3).to_csv(OUT / "longonly_scan.csv")
    cols = [
        "sign",
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_pretax_excess",
        "dev_tax_drag",
        "dev_te",
        "dev_turnover",
        "dev_ex_vs_ew",
        "dev_at_excess_2009_13",
        "dev_at_excess_2014_17",
        "dev_at_excess_2018_21",
        "full20_pretax",
        "full20_at",
        "dev_impact",
    ]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(main_rows[cols].round(2).to_string())


if __name__ == "__main__":
    main()
