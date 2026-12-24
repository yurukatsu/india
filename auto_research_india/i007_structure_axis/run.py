"""i007: インド市場の構造の歪みの軸（単独）。第 2 ラウンドの走査で pass / strong のシグナルを、事前の規則で合成し、それだけで組む。

第 2 ラウンド（[PLAN_round2.md](../PLAN_round2.md)）は、構造のシグナルを t014 への上乗せではなく単独の強さで評価する。
s04〜s09 の走査（117 本）で、事前の基準を満たした（pass / strong）シグナルを、事前に決めた規則
（:mod:`auto_research_india.common.axis`）で 1 本の「構造の軸」に合成する。

- 部品: 判定が pass / strong で、**事前に登録したもの**（仮説が「（探索的）」のものは本命から外し、変種に入れる。
  外すのは結果を見る前に付けたラベルによる）。相関 0.7 超の組は t の高い方だけを残す。
- 合成: 向きをそろえたパーセンタイルの等ウェイト平均（フラグは、向き +1 のフラグ銘柄 = 1、向き −1 = 0、フラグなし = 0.5）。
- 組み方（本命、事前に決めた）: 上位 20% で買い、上位 40% から落ちたら売る、等ウェイト、毎月組み直す
  （:func:`auto_research_india.common.standalone.topq_weights`、``exit=0.6``）。
- 変種: ``q5_monthly``（毎月 Q5 に入れ替える）、``with_exploratory``（探索的な pass も入れる）、``rank_only``
  （連続値の部品だけ = フラグを使わない）。
- 親は i000（ユニバース等ウェイト）。``dev_diff_parent`` は税後の「この戦略 − ユニバース等ウェイト」。
  t014 との差は参考（``output/compare_t014.csv``）。

出力（``output/``）: ``components.csv``（部品と相関）、``variants_vs_ew.csv`` / ``compare_t014.csv``（版の比較）、
``standalone.csv``（合成と既存の軸を同じ物差しで単独評価した表）、``corr_scores.csv``（スコアどうしの順位相関）。

実行: ``uv run python -m auto_research_india.i007_structure_axis.run``（10 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research.common.evaluate import evaluate_many
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import COLS, compare_table, finish

TRIAL = "i007"
NAME = "structure_axis"
PARENT = "i000"
SUMMARY = (
    "第 2 ラウンドの単独評価で pass / strong の構造のシグナル（事前に登録したもの）を、事前の規則"
    "（向きをそろえたパーセンタイルの等ウェイト平均）で合成し、それだけで組む（上位 20% で買い、上位 40% から"
    "落ちたら売る、等ウェイト）。親はユニバース等ウェイト"
)
OUT = Path(__file__).resolve().parent / "output"


def is_exploratory(table: pd.DataFrame) -> pd.Series:
    """仮説の文に「探索的」を含むシグナル（事前の登録に無い、または計画で探索的としたもの）。

    Args:
        table (pd.DataFrame): :func:`auto_research_india.common.axis.load_scans` の表。

    Returns:
        pd.Series: 名前 → 探索的なら True。

    Examples:
        >>> t = pd.DataFrame({"hypothesis": ["a", "（探索的）b", None]}, index=["x", "y", "z"])
        >>> is_exploratory(t).tolist()
        [False, True, False]
    """
    return table["hypothesis"].fillna("").astype(str).str.contains("探索的")


def components(table: pd.DataFrame) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """版ごとの部品を選ぶ。

    Args:
        table (pd.DataFrame): 走査の表。

    Returns:
        tuple[dict[str, list[str]], pd.DataFrame]: 版 → 部品の名前、と全候補（探索的を含む）の相関の表。

    Examples:
        >>> comps, corr = components(axis.load_scans())  # doctest: +SKIP
    """
    pre = table[~is_exploratory(table)]
    main, _ = axis.select(pre)
    explore, corr = axis.select(table)
    rank_only = [n for n in main if table.loc[n, "kind"] == "rank"]
    return {"main": main, "with_exploratory": explore, "rank_only": rank_only}, corr


def build() -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, list[str]],
    pd.DataFrame,
    pd.DataFrame,
]:
    """合成スコアとウェイトを作る。

    Returns:
        tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, list[str]], pd.DataFrame, pd.DataFrame]:
            版 → ウェイト（スコア月 × 銘柄）、版 → 合成スコア（スコア月 × 銘柄）、版 → 部品の名前、
            候補どうしの相関の表、走査の表（:func:`auto_research_india.common.axis.load_scans`）。

    Examples:
        >>> w, s, comps, corr, table = build()  # doctest: +SKIP
        >>> sorted(w)  # doctest: +SKIP
        ['main', 'q5_monthly', 'rank_only', 'with_exploratory']
    """
    table = axis.load_scans()
    comps, corr = components(table)
    scores = {k: axis.composite(v, table) for k, v in comps.items() if v}
    w = {
        "main": sa.topq_weights(scores["main"], exit=sa.HY_EXIT),
        "q5_monthly": sa.topq_weights(scores["main"]),
        "with_exploratory": sa.topq_weights(
            scores["with_exploratory"], exit=sa.HY_EXIT
        ),
    }
    if "rank_only" in scores:
        w["rank_only"] = sa.topq_weights(scores["rank_only"], exit=sa.HY_EXIT)
    return w, scores, comps, corr, table


def component_table(
    comps: dict[str, list[str]], corr: pd.DataFrame, table: pd.DataFrame
) -> pd.DataFrame:
    """部品の一覧（走査の主な指標、どの版に入ったか、ほかの候補との最大の相関）。

    Args:
        comps (dict[str, list[str]]): 版 → 部品。
        corr (pd.DataFrame): 候補どうしの相関。
        table (pd.DataFrame): 走査の表。

    Returns:
        pd.DataFrame: 行 = 候補（pass / strong）。
    """
    cand = list(corr.index)
    cols = [
        "scan",
        "kind",
        "sign",
        "verdict",
        "dev_q5_ew",
        "dev_q5_ew_t",
        "dev_lo_vs_ew",
        "dev_alpha_ref_t",
        "dev_corr_b",
    ]
    out = table.loc[cand, cols].copy()
    out["exploratory"] = is_exploratory(table).reindex(cand)
    for k, names in comps.items():
        out[f"in_{k}"] = [n in names for n in cand]
    c = corr.copy()
    for n in cand:
        c.loc[n, n] = float("nan")
    out["max_corr"] = c.abs().max(axis=1)
    out["max_corr_with"] = c.abs().idxmax(axis=1)
    return out


def score_correlations(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """合成スコアと既存のスコア（t014、comp_ew とそのスリーブ）の横断面の順位相関（開発期間の平均）。

    Args:
        scores (dict[str, pd.DataFrame]): 版 → 合成スコア。

    Returns:
        pd.DataFrame: 行 = 合成の版、列 = 既存のスコア。
    """
    refs = {
        "t014": t014_scores()["main"],
        "comp_ew": data.alpha("composite/comp_ew"),
        "sleeve_a": data.alpha("composite/sleeve_a"),
        "sleeve_b": data.alpha("composite/sleeve_b"),
        "sleeve_d": data.alpha("composite/sleeve_d"),
    }
    mem = data.members()
    rows = {}
    for k, s in scores.items():
        rows[k] = {
            r: axis.mean_corr(
                s, v.reindex_like(s).where(mem.reindex_like(s).fillna(False))
            )
            for r, v in refs.items()
        }
    return pd.DataFrame(rows).T


def reference_specs(scores: dict[str, pd.DataFrame]) -> list[sa.Spec]:
    """同じ物差しで単独評価する一覧（合成の各版と、既存の軸・t014）。

    Args:
        scores (dict[str, pd.DataFrame]): 版 → 合成スコア。

    Returns:
        list[sa.Spec]: 評価するシグナル。
    """
    specs = [
        sa.Spec(f"axis:{k}", "axis", s, 1, "rank", f"構造の軸の合成（{k}）")
        for k, s in scores.items()
    ]
    specs += [
        sa.Spec("ref:t014", "ref", t014_scores()["main"], 1, "rank", "t014（参考）"),
        sa.Spec(
            "ref:comp_ew",
            "ref",
            data.alpha("composite/comp_ew"),
            1,
            "rank",
            "comp_ew（参考）",
        ),
        sa.Spec(
            "ref:sleeve_a",
            "ref",
            data.alpha("composite/sleeve_a"),
            1,
            "rank",
            "予想改訂（参考）",
        ),
        sa.Spec(
            "ref:sleeve_b",
            "ref",
            data.alpha("composite/sleeve_b"),
            1,
            "rank",
            "モメンタム + CGO（参考）",
        ),
        sa.Spec(
            "ref:sleeve_d",
            "ref",
            data.alpha("composite/sleeve_d"),
            1,
            "rank",
            "財務規律（参考）",
        ),
    ]
    return specs


def main() -> None:
    """評価・保存・記録。

    Returns:
        None
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    w, scores, comps, corr, table = build()
    component_table(comps, corr, table).round(4).to_csv(OUT / "components.csv")
    corr.round(4).to_csv(OUT / "candidate_corr.csv")
    for k, names in comps.items():
        print(k, len(names), names)
    evals = evaluate_many({k: v for k, v in w.items() if k != "main"}, n_jobs=3)
    ev = finish(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        w["main"],
        OUT,
        variants=evals,
        score=scores["main"],
    )
    allv = {**evals, "main": ev}
    vs_ew = compare_table(allv, COLS, PARENT)
    vs_ew.round(4).to_csv(OUT / "variants_vs_ew.csv")
    vs_t014 = compare_table(allv, ["dev_at_excess", "dev_at_excess_t"], "t014")
    vs_t014.round(4).to_csv(OUT / "compare_t014.csv")
    print(vs_ew.round(2).to_string())
    print(vs_t014.round(2).to_string())
    sc = score_correlations(scores)
    sc.round(4).to_csv(OUT / "corr_scores.csv")
    print(sc.round(2).to_string())
    tab, monthly = sa.scan(reference_specs(scores), n_jobs=3)
    sa.save_scan(tab, monthly, OUT, stem="standalone")
    cols = [c for c in sa.MAIN_COLS if c in tab.columns]
    print(tab[cols].round(2).T.to_string())


if __name__ == "__main__":
    main()
