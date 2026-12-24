"""t017: 同業（GICS 産業グループ）の中での順位を特徴量に加える。

これまでの特徴量は、すべてユニバース全体の中での順位だった。この比べ方では、業種の性質（銀行は PBR が低く、
IT は ROE が高い）と、同業より優れているかが混ざる。同じ数字を同業の中で順位づけし直すと、後者だけを
取り出せる。データは同じで、使い方だけを変える。

- 同業のグループ: GICS 産業グループ（4 桁）。その月の構成銘柄が 8 未満ならセクター（2 桁）、それでも足りなければ
  ユニバース全体（:func:`auto_research.common.signals.peer_groups`）。
- 本命: 親の特徴量すべてに、その同業内の順位版を加える（どれを同業内で見るかを人が選ばない）。
- 変種 ``peer_fund``: 同業内の順位版を企業データ（core の財務・予想系と Healthy Compounder、121 本）だけにする。

学習の手順・目的変数・組み方は t014 と同じ。

実行: ``uv run python -m auto_research.t017_peer_relative.run``（20 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

from auto_research.common import ml, signals
from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, target
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t017"
NAME = "peer_relative"
PARENT = "t014"
SUMMARY = (
    "t014 の 195 本の特徴量に、同じ数字の同業（GICS 産業グループ）内の順位版 195 本を加えた 390 本で、"
    "リッジ × LightGBM を学習する。組み方は t014 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"


def parent_signals() -> dict:
    """親（t014）の特徴量のもとになるシグナル。

    Returns:
        dict: 名前 → スコア月 × 銘柄。

    Examples:
        >>> len(parent_signals())  # doctest: +SKIP
        195
    """
    return signals.base()


def scores() -> dict:
    """本命と変種の学習スコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。``main`` / ``ridge`` / ``lgbm`` と ``fund_*``。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['fund_lgbm', 'fund_main', 'fund_ridge', 'lgbm', 'main', 'ridge']
    """
    cache: dict = {}

    def par() -> dict:
        if "par" not in cache:
            cache["par"] = parent_signals()
        return cache["par"]

    every = ml.blend(
        "peer_all_h3",
        lambda: (design_matrix({**par(), **signals.peer(par())}), target(3)),
    )
    fund = ml.blend(
        "peer_fund_h3",
        lambda: (
            design_matrix({**par(), **signals.peer(signals.fundamentals(par()))}),
            target(3),
        ),
    )
    out = dict(every)
    out.update({f"fund_{k}": v for k, v in fund.items()})
    return out


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scores()
    weights = {
        k: hysteresis_portfolio(s, enter=0.9, exit=0.7, rebalance="drift")
        for k, s in sc.items()
    }
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / f"compare_{PARENT}.csv")
    finish_trial(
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
