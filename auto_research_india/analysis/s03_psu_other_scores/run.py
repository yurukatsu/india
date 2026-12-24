"""s03: PSU を避ける効果を、t014 以外の 9 つのスコアで確かめる（t014 だけの偶然でないか）。

i001（PSU を新規に買わない）と i003（事業の近い民間企業に置き換える）は t014 のスコアで測った。PSU の割引が
スコアに依らない構造の歪みなら、作り方の違うほかのスコアでも同じ向きに効くはず。t023 と同じ 9 つのスコア
（t002、t004、t009、t016〜t019、t021、t022 の本命。どれも上位 10% で買い 30% 未満で売る、ドリフト）に、
2 つの規則をそのまま当てはめ、保存済みの本命の月次系列との差を取る。

**判定の基準（結果を見る前に決めた。t023 と同じ）**: 9 つのうち 7 つ以上で差が正、かつ 9 つの差の平均が正。

実行: ``uv run python -m auto_research_india.analysis.s03_psu_other_scores.run``（キャッシュがあれば 5 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import compare_monthly, evaluate_many
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t023_rank_weight.run import check_scores
from auto_research_india.common.record import trial_monthly
from auto_research_india.common.structure import ownership_signals
from auto_research_india.i003_psu_substitute.run import substitute_portfolio

OUT = Path(__file__).resolve().parent / "output"
BUILD = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}
MIN_WINS = 7


def main() -> None:
    """9 つのスコアで 2 つの規則の効果を測り、``output/robustness.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = check_scores()
    psu_raw = ownership_signals()["own:psu"] == 1
    weights = {}
    for k, s in scores.items():
        psu = psu_raw.reindex_like(s).fillna(False)
        weights[f"{k}_entry"] = hysteresis_portfolio(s, entry_mask=~psu, **BUILD)
        weights[f"{k}_subst"] = substitute_portfolio(s, psu)[0]
    evals = evaluate_many(weights)
    rows = {}
    for k in scores:
        base = trial_monthly(k)
        row = {
            "base": float(
                base["at_excess"].loc["2009-01-31":"2021-12-31"].mean() * 1200
            )
        }
        for rule in ("entry", "subst"):
            ev = evals[f"{k}_{rule}"]
            d = compare_monthly(ev.monthly, base)
            row[f"{rule}"] = ev.metrics["dev_at_excess"]
            row[f"{rule}_diff"] = d["dev_diff_parent"]
            row[f"{rule}_diff_t"] = d["dev_diff_parent_t"]
            row[f"{rule}_wins"] = d["dev_sub_wins"]
        rows[k] = row
    check = pd.DataFrame(rows).T
    check.round(4).to_csv(OUT / "robustness.csv")
    print(check.round(2).to_string())
    lines = []
    for rule in ("entry", "subst"):
        wins = int((check[f"{rule}_diff"] > 0).sum())
        mean = float(check[f"{rule}_diff"].mean())
        ok = wins >= MIN_WINS and mean > 0
        lines.append(f"{rule}: wins={wins}/{len(check)} mean_diff={mean:.4f} pass={ok}")
    print("\n".join(lines))
    (OUT / "decision.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
