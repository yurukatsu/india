"""t023: 新規組入を順位に比例した大きさで買う（t020 で見つけた組み方を、別のスコアで確かめてから採用する）。

t020 の格子の変種のうち、順位比例のウェイト（``weighting="rank"``）だけが採用の条件を満たした
（t014 との差 +0.86、t 1.62、3 期間とも勝ち）。ただし 18 通りの変種の中の 1 つなので、偶然の当たりかもしれない。
そこで、見つけた t014 以外のスコアでも効くかを、結果を見る前に決めた基準で確かめる。

- 順位比例のウェイト: 目標ウェイト ∝ (パーセンタイル − 出る閾値) + 0.02。ドリフトの組み方では継続保有は
  動かさないので、効くのは新規組入の大きさ。継続保有は順位が下がって出る閾値に近いものが多く、新規組入
  （上位 10%）の取り分が等ウェイトより大きくなる。新しく上位に来た、鮮度の高い銘柄を厚く買うことになる。
- 確かめるスコア（9 つ）: t002（理論の 4 ファクター）、t004（テーマ）、t009（合成）、t016〜t019、t021、t022
  （第 3 ラウンドの学習スコア）。どれも本命の組み方は等ウェイト（上位 10% で買い、30% 未満で売る、ドリフト）なので、
  保存済みの本命の月次系列と、順位比例にした版の差を取る。
- **採用の基準（結果を見る前に決めた）**: 9 つのうち 7 つ以上で差が正、かつ 9 つの差の平均が正。
- 前提: t014 のスコアで、採用の条件（t014 との差が正、t ≥ 1、3 期間中 2 つ以上で正）を満たすこと。t020 の時点では
  満たしていたので、最初の版は上の基準だけを判定していた。入力データの訂正（README §16）の後は満たさなくなったので、
  前提も一緒に判定するようにした。
- 採用なら、本命は t014 のスコア × 順位比例（t020 の ``rank_weight`` と同じ）。

実行: ``uv run python -m auto_research.t023_rank_weight.run``（キャッシュがあれば 5 分ほど）
"""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path

import pandas as pd

from auto_research.common.evaluate import (
    compare_monthly,
    evaluate_many,
    finish_trial,
    metrics_frame,
    trial_monthly,
)
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t023"
NAME = "rank_weight"
PARENT = "t014"
SUMMARY = (
    "t014 のスコアのまま、新規組入を順位に比例した大きさで買う（目標 ∝ パーセンタイル − 0.7 + 0.02、継続保有はドリフト）。"
    "t020 で見つけたので、ほかの 9 つのスコアでも効くかを確かめてから採用"
)
OUT = Path(__file__).resolve().parent / "output"
BUILD = {"enter": 0.9, "exit": 0.7, "rebalance": "drift"}
MIN_WINS = 7


def check_scores() -> dict[str, pd.DataFrame]:
    """確かめに使うスコア（t014 以外の 9 つ。各トライの本命）。

    Returns:
        dict[str, pd.DataFrame]: トライ ID → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(check_scores())  # doctest: +SKIP
        ['t002', 't004', 't009', 't016', 't017', 't018', 't019', 't021', 't022']
    """
    from auto_research.common.portfolio import combine, cs_pct
    from auto_research.t001_textbook_mf.run import build_score as t001_score
    from auto_research.t004_longonly_themes.run import build_score as t004_score
    from auto_research.t009_blend_approaches.run import blend_scores
    from auto_research.t022_all_model_average.run import member_scores

    out = {
        "t002": t001_score(),
        "t004": t004_score(),
        "t009": blend_scores()["main"],
    }
    for trial, folder in (
        ("t016", "t016_more_data"),
        ("t017", "t017_peer_relative"),
        ("t018", "t018_feature_changes"),
        ("t019", "t019_target_shape"),
        ("t021", "t021_group_balance"),
    ):
        out[trial] = importlib.import_module(f"auto_research.{folder}.run").scores()[
            "main"
        ]
    out["t022"] = combine({k: cs_pct(v) for k, v in member_scores().items()})
    return out


def main() -> None:
    """9 つのスコアで順位比例の効果を確かめ、基準を満たせば t014 × 順位比例を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    scores = check_scores()
    weights = {
        f"{k}_rank": hysteresis_portfolio(s, weighting="rank", **BUILD)
        for k, s in scores.items()
    }
    t014 = importlib.import_module("auto_research.t014_linear_tree_blend.run").scores()[
        "main"
    ]
    w_main = hysteresis_portfolio(t014, weighting="rank", **BUILD)
    evals = evaluate_many({**weights, "t014_rank": w_main})
    own = compare_monthly(evals.pop("t014_rank").monthly, trial_monthly("t014"))
    rows = {}
    for k in scores:
        ev = evals[f"{k}_rank"]
        base = trial_monthly(k)
        diff = compare_monthly(ev.monthly, base)
        rows[k] = {
            "equal": float(
                base["at_excess"].loc["2009-01-31":"2021-12-31"].mean() * 1200
            ),
            "rank": ev.metrics["dev_at_excess"],
            "diff": diff["dev_diff_parent"],
            "diff_t": diff["dev_diff_parent_t"],
            "sub_wins": diff["dev_sub_wins"],
            "tax_equal": float(
                base["tax_drag"].loc["2009-01-31":"2021-12-31"].mean() * 1200
            ),
            "tax_rank": ev.metrics["dev_tax_drag"],
            "te_rank": ev.metrics["dev_te"],
        }
    check = pd.DataFrame(rows).T
    check.round(4).to_csv(OUT / "robustness.csv")
    print(check.round(2).to_string())
    wins = int((check["diff"] > 0).sum())
    mean_diff = float(check["diff"].mean())
    own_ok = (
        own["dev_diff_parent"] > 0
        and own["dev_diff_parent_t"] >= 1
        and own["dev_sub_wins"] >= 2
    )
    panel_ok = wins >= MIN_WINS and mean_diff > 0
    adopted = own_ok and panel_ok
    text = (
        f"(1) t014: diff={own['dev_diff_parent']:+.4f} t={own['dev_diff_parent_t']:.3f} "
        f"wins={own['dev_sub_wins']:.0f}/3 ok={own_ok}\n"
        f"(2) panel: wins={wins}/{len(check)} mean_diff={mean_diff:+.4f} ok={panel_ok}\n"
        f"adopted={adopted}\n"
    )
    print(text)
    (OUT / "decision.txt").write_text(text)
    print(metrics_frame(evals, COLS).round(2).to_string())
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + ("（採用）" if adopted else "（不採用）"),
        w_main,
        OUT,
        variants=evals,
        score=t014,
    )


if __name__ == "__main__":
    main()
