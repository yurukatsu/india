"""第 2 ラウンド（t010〜t015）の最終候補を封印期間で評価する（封印期間を見るのは 2 回目）。

最終候補は封印を解く前に、開発期間の結果だけで決めた: **t014**（リッジ × LightGBM の学習スコアの合成。
開発期間の税後超過 7.74、t 3.18 で、選択の偏りが入りにくい手法の中で最良）。

封印期間は第 1 ラウンドで一度見ている（t002・t004・t009・t007 h3・ユニバース等ウェイト）。その知識
（walk-forward の学習が持ちこたえたこと）は第 2 ラウンドの方向づけに影響しているので、この評価は
第 1 ラウンドほど独立ではない。比べやすいように、既に見た t009 とユニバース等ウェイトも並べる
（新たに見るのは t014 だけ）。

手順は ``holdout.py`` と同じ（全期間で作り直し、開発期間の学習スコアと指標が封印中と一致することを確かめてから記録）。

実行: ``uv run python -m auto_research.final.holdout_round2``（5 分ほど）
"""

from __future__ import annotations

import os

os.environ["AUTO_RESEARCH_UNSEAL"] = "1"

import glob
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import (
    evaluate_many,
    ls_reference,
    metrics_frame,
    record,
)
from auto_research.common.portfolio import (
    combine,
    cs_pct,
    hysteresis_portfolio,
    run_builder,
)
from auto_research.final.holdout import KEYS, h3_score, yearly_excess
from auto_research.t001_textbook_mf.run import build_score as score_t002
from auto_research.t014_linear_tree_blend.run import scores as scores_t014

OUT = Path(__file__).resolve().parent / "output_round2"


def sealed_ml_diff() -> float:
    """t014 の学習スコア（リッジ・LightGBM）の開発期間について、封印中と解除後の差の最大値。

    Returns:
        float: 最大絶対差。

    Examples:
        >>> sealed_ml_diff()  # doctest: +SKIP
        0.0
    """
    worst = 0.0
    for key in ("ridge_h3", "regression_h3"):
        sealed = sorted(
            glob.glob(str(config.CACHE_DIR / "ml" / f"{key}_sealed_*.pkl")),
            key=os.path.getmtime,
        )
        unsealed = sorted(
            glob.glob(str(config.CACHE_DIR / "ml" / f"{key}_unsealed_*.pkl")),
            key=os.path.getmtime,
        )
        a, b = pd.read_pickle(sealed[-1]), pd.read_pickle(unsealed[-1])
        d = (b.loc[: config.DEV_END].reindex_like(a) - a).abs().max().max()
        worst = max(worst, float(d))
    return worst


def main() -> None:
    """t014 を封印期間で評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    assert config.unsealed()
    OUT.mkdir(parents=True, exist_ok=True)
    s14 = scores_t014()["main"]
    s9 = combine({"t002": cs_pct(score_t002()), "h3": cs_pct(h3_score())})
    build = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}
    weights = {
        "t014": hysteresis_portfolio(s14, **build),
        "t009": hysteresis_portfolio(s9, **build),
        "universe_ew": run_builder(lambda s: pd.Series(1.0, index=s.members)),
    }
    evals = evaluate_many(weights)
    diff = sealed_ml_diff()
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    gap = {
        k: evals[k].metrics["dev_at_excess"] - res.loc[k, "dev_at_excess"]
        for k in ("t014", "t009")
    }
    print(f"学習スコアの開発期間の差: {diff:.2e}、開発期間の税後超過の差: {gap}")
    if diff > 1e-9 or any(abs(v) > 1e-4 for v in gap.values()):
        raise RuntimeError("開発期間が封印中と一致しない（リークの疑い）。記録しない。")
    keys = [f"dev_{k}" for k in KEYS] + [f"h_{k}" for k in KEYS]
    table = metrics_frame(evals, keys)
    table.round(4).to_csv(OUT / "holdout.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table[[f"h_{k}" for k in KEYS]].round(2).to_string())
    yearly = yearly_excess(evals).round(2)
    yearly.to_csv(OUT / "yearly_at_excess.csv")
    print(yearly.loc[yearly.index >= 2020].to_string())
    ev = evals["t014"]
    ev.metrics.update(ls_reference(s14))
    r = res.loc["t014"]
    record("t014", r["name"], r["parent"], r["summary"], ev)
    print("results.csv の t014 に h_* 列を記録")


if __name__ == "__main__":
    main()
