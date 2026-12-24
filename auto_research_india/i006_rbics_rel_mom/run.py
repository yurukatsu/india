"""i006: 事業の近い同業（hierarchy）に対する相対モメンタムを、t014 のスコアに 2 割混ぜる。

s01 で ``hier:lag_gap12``（事業構成の類似度で重み付けした同業の 12-1 か月モメンタム − 自社の 12-1 か月モメンタム）が
t014 で制御しても t −2.66 だった。符号を逆にした「同業に対する自社の相対モメンタム」``rel_mom12`` は、
2013-07〜2021-12 の 3 か月先の回帰で、

- GICS 産業（6 桁）に対する相対モメンタムで制御しても t 2.09（逆は t 0.45）
- GEMLT の固有リターン・モメンタム（``resmom``。t014 の特徴量にある）で制御しても t 2.86（逆は t 0.55）

と、業種の勢いを除いた個社の勢いを、GICS や GEMLT の業種ファクターより正確に測れていた。複数の事業を持つ企業や、
GICS の分類が実際の事業と合わない企業で、同業の定義が細かくなるためと考えられる。

注意: 23 本を見た後で見つけた信号（事後の発見）なので、選択の偏りがある。混ぜ方は結果を見る前に次のとおり固定した。

- 本命（``main``）: t014 のパーセンタイル 0.8 + ``rel_mom12`` のパーセンタイル 0.2 の加重平均。事業構成の無い月・銘柄は
  t014 だけ（:func:`combine` が欠損を残りで正規化する）。組み方は t014 と同じ。親は t014。
- 変種: ``w10``（0.9 : 0.1）、``gics_rel``（同業を GICS 産業にした相対モメンタムを同じ 0.2 で。hierarchy の寄与を測る）、
  ``with_i003``（本命のスコアに i003 の PSU の置き換えを足す）。

実行: ``uv run python -m auto_research_india.i006_rbics_rel_mom.run``（2 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research.common.evaluate import evaluate_many
from auto_research.common.features import price_features
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.structure import hierarchy_signals, ownership_signals
from auto_research_india.i003_psu_substitute.run import substitute_portfolio

TRIAL = "i006"
NAME = "rbics_rel_mom"
PARENT = "t014"
SUMMARY = (
    "t014 のパーセンタイル 0.8 に、事業構成（hierarchy の RBICS L4）の類似度で決めた同業に対する自社の"
    "12-1 か月の相対モメンタムのパーセンタイル 0.2 を混ぜる（事業構成の無い 2013-06 以前は t014 だけ）"
)
OUT = Path(__file__).resolve().parent / "output"
KW = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}


def relative_momentum() -> dict[str, pd.DataFrame]:
    """同業に対する相対モメンタム（RBICS の類似度の同業と、GICS 産業の同業）。

    Returns:
        dict[str, pd.DataFrame]: ``rbics`` / ``gics`` → スコア月 × 銘柄（自社 − 同業、対数でない 12-1 か月リターン）。

    Examples:
        >>> rm = relative_momentum()  # doctest: +SKIP
    """
    h = hierarchy_signals()
    mem = data.members()
    own = (
        price_features()["mom_12_1"]
        .reindex(index=mem.index, columns=mem.columns)
        .where(mem)
    )
    return {"rbics": -h["hier:lag_gap12"], "gics": own - h["hier:gics_mom12"]}


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    base = t014_scores()["main"]
    rm = relative_momentum()
    bp = cs_pct(base)
    sc = {
        "main": combine(
            {"t014": bp, "rel": cs_pct(rm["rbics"])}, {"t014": 0.8, "rel": 0.2}
        ),
        "w10": combine(
            {"t014": bp, "rel": cs_pct(rm["rbics"])}, {"t014": 0.9, "rel": 0.1}
        ),
        "gics_rel": combine(
            {"t014": bp, "rel": cs_pct(rm["gics"])}, {"t014": 0.8, "rel": 0.2}
        ),
    }
    weights = {k: hysteresis_portfolio(s, **KW) for k, s in sc.items()}
    psu = (ownership_signals()["own:psu"] == 1).reindex_like(sc["main"]).fillna(False)
    weights["with_i003"] = substitute_portfolio(sc["main"], psu)[0]
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / "compare_t014.csv")
    finish(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        weights["main"],
        OUT,
        variants=evals,
        score=sc["main"],
    )


if __name__ == "__main__":
    main()
