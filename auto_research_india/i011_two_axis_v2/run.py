"""i011（参考）: 二軸の合成（``comp_ew``）の歪みの側を、構造の軸で強化した版を単独で組む。

``comp_ew`` は ``sleeve_a``（予想改訂）・``sleeve_b``（モメンタム + CGO）・``sleeve_d``（財務規律）の等ウェイト。
二軸の枠組み（``experiments/two_axis``）では F = ``sleeve_d``、D = ``sleeve_b``、交点 = ``sleeve_a``。i010 で
歪みの軸 D に構造の軸 S（i007 の本命の合成）を足した。ここでは、D の重み 1/3 を D と S で半分ずつに分けた
二軸の合成が、元の合成より単独で強いかを参考として見る（第 2 ラウンドの主眼は歪みの軸の単独の強さ = i007・i010）。

- 本命（``main``）: パーセンタイルの加重平均 a : b : S : d = 1 : 0.5 : 0.5 : 1。
- 変種: ``comp3``（a : b : d = 1 : 1 : 1。同じ作り方の ``comp_ew``。比べる相手）、``comp_ew``（元の Blom 版）、
  ``comp_s4``（a : b : d : S = 1 : 1 : 1 : 1。S を 4 本目のスリーブとして足す）。
- 組み方は i007・i010 と同じ（上位 20% で買い、上位 40% から落ちたら売る、等ウェイト、毎月組み直す）。
- 親は i000（ユニバース等ウェイト）。強化できたかは ``comp3`` との同じ月どうしの差で見る
  （``output/compare_comp3.csv``）。元の ``comp_ew`` との差も参考に出す（``output/compare_comp_ew.csv``）。
- 診断: ``comp3`` の Q5 を本命の Q5 に変えたとき、入れ替わった銘柄の翌月の対 EW（``output/swap_decomposition.csv``）。

実行: ``uv run python -m auto_research_india.i011_two_axis_v2.run``（10 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import evaluate_many
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.i008_structure_screen.run import CIRCUIT, HOLDER, red_flags
from auto_research_india.i010_distortion_axis_v2.run import (
    blend,
    diff_table,
    score_correlations,
    structure_score,
)

TRIAL = "i011"
NAME = "two_axis_v2"
PARENT = "i000"
SUMMARY = (
    "（参考）二軸の合成 comp_ew（予想改訂・モメンタム + CGO・財務規律の等ウェイト）の歪みの側の重みを、"
    "sleeve_b と構造の軸 S（i007）で半分ずつに分けた合成（a : b : S : d = 1 : 0.5 : 0.5 : 1）を単独で組む"
    "（上位 20% で買い、上位 40% から落ちたら売る）。親はユニバース等ウェイト。同じ作り方の comp_ew との差を見る"
)
OUT = Path(__file__).resolve().parent / "output"


def build() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """スコアとウェイトを作る。

    Returns:
        tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]: 版 → ウェイト、版 → スコア。

    Examples:
        >>> w, s = build()  # doctest: +SKIP
        >>> sorted(w)  # doctest: +SKIP
        ['comp3', 'comp_ew', 'comp_s4', 'main']
    """
    a = data.alpha("composite/sleeve_a")
    b = data.alpha("composite/sleeve_b")
    d = data.alpha("composite/sleeve_d")
    s = structure_score()
    scores = {
        "main": blend(
            {"a": a, "b": b, "S": s, "d": d}, {"a": 1.0, "b": 0.5, "S": 0.5, "d": 1.0}
        ),
        "comp3": blend({"a": a, "b": b, "d": d}),
        "comp_ew": data.alpha("composite/comp_ew"),
        "comp_s4": blend({"a": a, "b": b, "d": d, "S": s}),
    }
    w = {k: sa.topq_weights(v, exit=sa.HY_EXIT) for k, v in scores.items()}
    return w, scores


def swap_decomposition(
    base: pd.DataFrame,
    alt: pd.DataFrame,
    flags: pd.DataFrame,
    members: pd.DataFrame,
    nxt: pd.DataFrame,
    start: pd.Timestamp = config.EVAL_START,
    end: pd.Timestamp = config.DEV_END,
) -> pd.DataFrame:
    """``base`` の Q5（上位 20%）を ``alt`` の Q5 に変えたとき、入れ替わった銘柄の翌月の対 EW を分ける。

    毎月の Q5（ヒステリシスなし）で比べる診断。グループは「入った銘柄」「出た銘柄のうち赤信号の印あり /
    なし」「残った銘柄」。対 EW は、翌月のリターン − 構成銘柄の等ウェイトの翌月のリターン（税・コスト控除前、
    欠損のリターンは 0 とみなす）。

    Args:
        base (pd.DataFrame): 元のスコア（スコア月 × 銘柄、高いほど良い）。
        alt (pd.DataFrame): 変えたスコア。
        flags (pd.DataFrame): スコア月 × 銘柄の赤信号の印（真偽）。
        members (pd.DataFrame): スコア月 × 銘柄の構成銘柄の真偽。
        nxt (pd.DataFrame): スコア月 × 銘柄の翌月のリターン（小数）。
        start (pd.Timestamp): 最初のスコア月。
        end (pd.Timestamp): 最後のスコア月。

    Returns:
        pd.DataFrame: 行 = グループ、列 = ``n_per_month``（1 か月平均の銘柄数）・``excess_vs_ew``（その銘柄の
        翌月の対 EW の平均、%/年）・``contribution``（``alt`` の Q5 − ``base`` の Q5 の差への寄与、%/年。
        出た銘柄は符号を反転）。``total`` の行は ``alt`` の Q5 − ``base`` の Q5（寄与の合計とほぼ一致）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> cols = list("abcdefghij")
        >>> mem = pd.DataFrame(True, index=idx, columns=cols)
        >>> b = pd.DataFrame([np.arange(10.0)], index=idx, columns=cols)
        >>> a = pd.DataFrame([[9.0, 1, 2, 3, 4, 5, 6, 7, 0, 8]], index=idx, columns=cols)
        >>> f = pd.DataFrame(False, index=idx, columns=cols)
        >>> f.loc[idx[0], "i"] = True
        >>> r = pd.DataFrame([[0.10] + [0.0] * 9], index=idx, columns=cols)
        >>> out = swap_decomposition(b, a, f, mem, r, idx[0], idx[0])
        >>> out.loc["entered", "n_per_month"], out.loc["left_flagged", "n_per_month"]
        (1.0, 1.0)
        >>> round(out.loc["entered", "excess_vs_ew"], 1)  # (0.10 − 0.01) × 1200
        108.0
    """
    win = members.loc[start:end].index
    mem = members.loc[win].astype(bool)
    r = nxt.reindex(index=win, columns=mem.columns).fillna(0.0)
    ew = r.where(mem).mean(axis=1)
    ex = r.sub(ew, axis=0)
    top = 1.0 - sa.TOP_SHARE
    q_b = sa._pct(base.reindex(index=win, columns=mem.columns).where(mem)) >= top
    q_a = sa._pct(alt.reindex(index=win, columns=mem.columns).where(mem)) >= top
    f = flags.reindex(index=win, columns=mem.columns).fillna(False).astype(bool)
    n_b, n_a = q_b.sum(axis=1), q_a.sum(axis=1)
    groups = {
        "entered": (q_a & ~q_b, n_a, 1.0),
        "left_flagged": (q_b & ~q_a & f, n_b, -1.0),
        "left_unflagged": (q_b & ~q_a & ~f, n_b, -1.0),
        "stayed": (q_a & q_b, None, 0.0),
    }
    rows = {}
    for g, (mask, n_q5, sign) in groups.items():
        cnt = mask.sum(axis=1)
        pooled = ex.where(mask).stack()
        contrib = np.nan
        if n_q5 is not None:
            contrib = float(
                (ex.where(mask).sum(axis=1) / n_q5.replace(0, np.nan)).mean()
            )
            contrib *= sign * 1200
        rows[g] = {
            "n_per_month": float(cnt.mean()),
            "excess_vs_ew": float(pooled.mean() * 1200) if len(pooled) else np.nan,
            "contribution": contrib,
        }
    q5a = ex.where(q_a).sum(axis=1) / n_a.replace(0, np.nan)
    q5b = ex.where(q_b).sum(axis=1) / n_b.replace(0, np.nan)
    rows["total"] = {
        "n_per_month": float(n_a.mean()),
        "excess_vs_ew": np.nan,
        "contribution": float((q5a - q5b).mean() * 1200),
    }
    return pd.DataFrame(rows).T


def main() -> None:
    """評価・保存・記録。

    Returns:
        None
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    w, scores = build()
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
    vs_c = diff_table(allv, "comp3")
    vs_c.round(4).to_csv(OUT / "compare_comp3.csv")
    vs_ce = diff_table(allv, "comp_ew")
    vs_ce.round(4).to_csv(OUT / "compare_comp_ew.csv")
    print(vs_ce.round(2).to_string())
    mem, nxt = sa._base()
    flags = red_flags(CIRCUIT + HOLDER, axis.load_scans())
    swaps = swap_decomposition(scores["comp3"], scores["main"], flags, mem, nxt)
    swaps.round(4).to_csv(OUT / "swap_decomposition.csv")
    print(swaps.round(2).to_string())
    vs_t014 = compare_table(allv, ["dev_at_excess", "dev_at_excess_t"], "t014")
    vs_t014.round(4).to_csv(OUT / "compare_t014.csv")
    print(vs_ew.round(2).to_string())
    print(vs_c.round(2).to_string())
    print(vs_t014.round(2).to_string())
    sc = score_correlations(scores)
    sc.round(4).to_csv(OUT / "corr_scores.csv")
    print(sc.round(2).to_string())
    specs = [
        sa.Spec("axis:two_v2", "axis", scores["main"], 1, "rank", "二軸（D を D + S）"),
        sa.Spec(
            "ref:comp3", "ref", scores["comp3"], 1, "rank", "comp_ew（同じ作り方）"
        ),
        sa.Spec("axis:comp_s4", "axis", scores["comp_s4"], 1, "rank", "S を 4 本目に"),
        sa.Spec(
            "ref:comp_ew",
            "ref",
            scores["comp_ew"],
            1,
            "rank",
            "comp_ew（元の Blom 版）",
        ),
    ]
    tab, monthly = sa.scan(specs, n_jobs=3)
    sa.save_scan(tab, monthly, OUT, stem="standalone")
    cols = [c for c in sa.MAIN_COLS if c in tab.columns]
    print(tab[cols].round(2).T.to_string())


if __name__ == "__main__":
    main()
