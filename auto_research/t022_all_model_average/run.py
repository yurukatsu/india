"""t022: 第 3 ラウンドで作った学習スコアの本命を、成績で選ばずに全部平均する。

トライを重ねるほど、開発期間で一番良いものを選ぶ偏りが大きくなる（t004 → 封印期間で崩れた）。そこで、
第 3 ラウンドで作った学習スコアの本命すべてを、良し悪しを見ずに等ウェイトで平均する。どれを入れるかは
t017 以降の結果を見る前に決めた（t016 の結果だけは既に見ていた）。

- 平均するもの: t014（親）、t016（データ追加）、t017（同業内の順位）、t018（順位の変化）、t019（目的変数の形）、
  t021（テーマごとの重みを揃えたリッジ）の本命。どれも 3 か月先を当てる walk-forward の学習スコア。
- 平均のしかた: 各スコアの月ごとのパーセンタイルの等ウェイト平均（:func:`combine`）。
- 組み方は t014 と同じ。

実行: ``uv run python -m auto_research.t022_all_model_average.run``（キャッシュがあれば数分）
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t022"
NAME = "all_model_average"
PARENT = "t014"
SUMMARY = (
    "第 3 ラウンドで作った学習スコアの本命 6 つ（t014・t016〜t019・t021）を、成績で選ばずに等ウェイトで平均する。"
    "組み方は t014 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"
MEMBERS: dict[str, str] = {
    "t014": "t014_linear_tree_blend",
    "t016": "t016_more_data",
    "t017": "t017_peer_relative",
    "t018": "t018_feature_changes",
    "t019": "t019_target_shape",
    "t021": "t021_group_balance",
}


def member_scores() -> dict[str, pd.DataFrame]:
    """平均する各トライの本命スコア（各トライのキャッシュを使う）。

    Returns:
        dict[str, pd.DataFrame]: トライ ID → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(member_scores())  # doctest: +SKIP
        ['t014', 't016', 't017', 't018', 't019', 't021']
    """
    out = {}
    for trial, folder in MEMBERS.items():
        mod = importlib.import_module(f"auto_research.{folder}.run")
        out[trial] = mod.scores()["main"]
    return out


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {k: cs_pct(v) for k, v in member_scores().items()}
    avg = combine(parts)
    loo = {
        f"without_{k}": combine({j: p for j, p in parts.items() if j != k})
        for k in parts
    }
    sc = {"main": avg, **loo}
    weights = {
        k: hysteresis_portfolio(s, enter=0.9, exit=0.7, rebalance="drift")
        for k, s in sc.items()
    }
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / f"compare_{PARENT}.csv")
    months = avg.index
    corr = pd.DataFrame(
        {
            a: {
                b: parts[a]
                .reindex(months)
                .corrwith(parts[b].reindex(months), axis=1)
                .mean()
                for b in parts
            }
            for a in parts
        }
    )
    corr.round(3).to_csv(OUT / "score_corr.csv")
    print(corr.round(3).to_string())
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        weights["main"],
        OUT,
        variants=evals,
        score=avg,
    )


if __name__ == "__main__":
    main()
