"""i001: t014 の組み方に「国営企業（PSU）を新規に買わない」を足す。

仮説（インド市場の構造の歪み）: 政府が過半を持つ企業は、政策目的の経営（価格統制・社会的な投資）、配当の吸い上げ、
政府の売り出し（OFS・ディスインベストメント）による供給の重しで、少数株主の取り分が構造的に削られる。
s02 では、PSU は GICS 産業内で −11.5%/年（t −4.0）、事業構成（hierarchy）の似た同業比で −15.0%/年（t −3.5）、
t014 の上位 30% の中でも −8.0%/年（t −3.5）で、3 つのサブ期間すべて負だった。ファンダメンタルズ（t014）で
選んでも消えない「構造の割引」なので、スコアに混ぜるより、買いの段階で外すのが素直。

- 本命（結果を見る前に決めた）: ``entry``。PSU（政府の戦略保有 ≥ 50%、1 か月ラグ）は新規に買わない。保有中の銘柄は
  通常の売りの規則（順位 30% 未満）に従う（強制売却しない。回転と税を増やさないため）。
- 変種: ``exclude``（PSU は保有中でも売る）、``penalty``（PSU のパーセンタイルから 0.2 引く）、``entry_mps``（PSU に
  加えて戦略保有 > 75% の MPS 超過も新規に買わない）。
- スコア・組み方（上位 10% で買い 30% 未満で売る、ドリフト）は t014 と同じ。親は t014。

実行: ``uv run python -m auto_research_india.i001_psu_screen.run``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import cs_pct, hysteresis_portfolio
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import ownership_signals

TRIAL = "i001"
NAME = "psu_screen"
PARENT = "t014"
SUMMARY = (
    "t014 のスコアと組み方のまま、国営企業（政府の戦略保有 ≥ 50%）を新規に買わない。"
    "保有中の PSU は通常の売りの規則に従う（構造の割引を買いの段階で避ける）"
)
OUT = Path(__file__).resolve().parent / "output"


def build() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """本命と変種のウェイトを作る。

    Returns:
        tuple[dict[str, pd.DataFrame], pd.DataFrame]: 版の名前 → ウェイト、と t014 のスコア。

    Examples:
        >>> w, s = build()  # doctest: +SKIP
        >>> sorted(w)  # doctest: +SKIP
        ['entry', 'entry_mps', 'exclude', 'penalty', 't014']
    """
    base = t014_scores()["main"]
    o = ownership_signals()
    psu = (o["own:psu"] == 1).reindex_like(base).fillna(False)
    mps = (o["own:mps_over"] > 0).reindex_like(base).fillna(False)
    kw = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}
    pct = cs_pct(base)
    w = {
        "t014": hysteresis_portfolio(base, **kw),
        "entry": hysteresis_portfolio(base, entry_mask=~psu, **kw),
        "exclude": hysteresis_portfolio(base.mask(psu, -1.0), entry_mask=~psu, **kw),
        "penalty": hysteresis_portfolio(pct - 0.2 * psu.astype(float), **kw),
        "entry_mps": hysteresis_portfolio(base, entry_mask=~(psu | mps), **kw),
    }
    return w, base


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    weights, base = build()
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / "compare_t014.csv")
    finish(
        TRIAL, NAME, PARENT, SUMMARY, weights["entry"], OUT, variants=evals, score=base
    )


if __name__ == "__main__":
    main()
