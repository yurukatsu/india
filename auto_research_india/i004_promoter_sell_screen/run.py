"""i004: プロモーター（支配株主）が持分を減らした銘柄を新規に買わない。

仮説（インド市場の構造の歪み）: インドの上場企業の多くは創業家・企業グループ・政府が過半を握る。支配株主の売りは
(1) 内部者が割高とみている情報、(2) 売り出し（OFS・ブロック取引）が続く供給の重し、(3) 質入れの処分の兆し、の
どれでもありうる。どれも先のリターンには負。s02 では、12 か月で 1%pt 以上減らした銘柄は GICS 産業内で −1.9%/年
（t −1.5）、3 つのサブ期間すべて負。ただし t014 の上位 30% の中では −1.6%/年（t −0.5）と弱い。

- 本命（結果を見る前に決めた）: ``entry``。プロモーター（政府 + 事業会社 + 個人）の持分が 12 か月で 1%pt 以上
  減った銘柄（``own:prom_sell``、1 か月ラグ）は新規に買わない。保有中は通常の売りの規則に従う。
- 変種: ``entry3``（3%pt 以上減った銘柄だけ）、``with_i003``（i003 の PSU の置き換えと併用）。
- スコア・組み方は t014 と同じ。親は t014。

実行: ``uv run python -m auto_research_india.i004_promoter_sell_screen.run``（2 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import ownership_signals, shareholdings
from auto_research_india.i003_psu_substitute.run import substitute_portfolio

TRIAL = "i004"
NAME = "promoter_sell_screen"
PARENT = "t014"
SUMMARY = (
    "t014 のスコアと組み方のまま、プロモーターの持分が 12 か月で 1%pt 以上減った銘柄を新規に買わない"
    "（支配株主の売り = 内部者の情報と売り出しの供給）"
)
OUT = Path(__file__).resolve().parent / "output"
KW = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    base = t014_scores()["main"]
    o = ownership_signals()
    sell1 = (o["own:prom_sell"] == 1).reindex_like(base).fillna(False)
    prom = shareholdings()["promoter_pct"]
    sell3 = ((prom - prom.shift(12)) <= -3).reindex_like(base).fillna(False)
    psu = (o["own:psu"] == 1).reindex_like(base).fillna(False)
    weights = {
        "entry": hysteresis_portfolio(base, entry_mask=~sell1, **KW),
        "entry3": hysteresis_portfolio(base, entry_mask=~sell3, **KW),
        "with_i003": substitute_portfolio(base, psu, entry_mask=~sell1)[0],
    }
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / "compare_t014.csv")
    finish(
        TRIAL, NAME, PARENT, SUMMARY, weights["entry"], OUT, variants=evals, score=base
    )


if __name__ == "__main__":
    main()
