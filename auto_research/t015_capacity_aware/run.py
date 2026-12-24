"""t015: 売買代金（ADV）が足りない銘柄を新規の買いから外す（運用額 2.5 億ドルでの実行可能性）。

これまでの戦略は、主指標（インパクトを引かない）では良くても、運用額 2.5 億ドルの想定ではインパクトが
年 8〜12% に達する。上位 10% を等ウェイトで買うと、売買代金の小さい銘柄にも 2% 前後を入れるため。そこで、
新規に組み入れる銘柄に「1 銘柄の目標額（運用額 ÷ 50 銘柄 = 500 万ドル）が売買代金の k 日分以下」を求める。
保有中の銘柄の売りの判断はこれまでどおり（流動性が落ちても、それだけでは売らない）。

- スコア: t014 の本命（リッジ × LightGBM の学習スコア）。組み方は t004 と同じ。
- ADV: 直近 60 営業日の売買代金の中央値（INR）を、その月末の為替でドルにしたもの（インパクトの計算と同じ）。
- 本命（main）は k = 1（ADV 500 万ドル以上）。結果を見る前に決めた。変種: k = 0.5（1,000 万ドル以上）、
  k = 2（250 万ドル以上）、絞らない版（= t014）。

主指標（インパクトを引かない税後超過）は下がるはずで、見るのはインパクト控除後の超過（``dev_at_excess_net_impact``）
との交換条件。

実行: ``uv run python -m auto_research.t015_capacity_aware.run``（1 分ほど。t014 の学習スコアのキャッシュを使う）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import (
    evaluate_many,
    finish_trial,
    liquidity,
    metrics_frame,
)
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t014_linear_tree_blend.run import scores

TRIAL = "t015"
NAME = "capacity_aware"
PARENT = "t014"
SUMMARY = (
    "t014 のスコアで、新規組入に「1 銘柄の目標額（2.5 億ドル ÷ 50 = 500 万ドル）≦ 売買代金 1 日分」を求める"
    "（保有中の売りの判断は変えない）。インパクトを下げ、運用額 2.5 億ドルでの実行可能性を上げる"
)
OUT = Path(__file__).resolve().parent / "output"
N_TARGET = 50
COLS = [
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_pretax_excess",
    "dev_tax_drag",
    "dev_turnover",
    "dev_impact",
    "dev_at_excess_net_impact",
    "dev_liq_days",
    "dev_te",
    "dev_ir_at",
    "dev_n_hold",
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
]


def adv_usd() -> pd.DataFrame:
    """月末ごとの ADV（ドル）。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> adv_usd().loc["2015-06-30"].median() > 0  # doctest: +SKIP
    """
    adv = liquidity()["adv"]
    fx = data.fx()
    fx = fx.reindex(fx.index.union(adv.index)).ffill().reindex(adv.index)
    return adv.div(fx, axis=0)


def main() -> None:
    """流動性の条件ごとに評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    score = scores()["main"]
    adv = adv_usd()
    position = config.AUM_USD / N_TARGET
    weights = {}
    for name, k in (("main", 1.0), ("k0.5", 0.5), ("k2", 2.0)):
        mask = adv >= position / k
        weights[name] = hysteresis_portfolio(
            score, enter=0.9, exit=0.7, rebalance="drift", entry_mask=mask
        )
        share = mask.where(
            data.members().reindex_like(mask).fillna(False).astype(bool)
        ).mean(axis=1)
        print(
            f"{name}: ADV ≥ {position / k / 1e6:.1f}M USD の構成銘柄の割合 2009={share.loc['2009'].mean():.2f} 2021={share.loc['2021'].mean():.2f}"
        )
    weights["no_filter"] = hysteresis_portfolio(
        score, enter=0.9, exit=0.7, rebalance="drift"
    )
    evals = evaluate_many(weights)
    print(metrics_frame(evals, COLS).round(2).to_string())
    finish_trial(
        TRIAL, NAME, PARENT, SUMMARY, weights["main"], OUT, variants=evals, score=score
    )


if __name__ == "__main__":
    main()
