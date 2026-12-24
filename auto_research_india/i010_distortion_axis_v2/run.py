"""i010: 歪みの軸の強化（単独）。既存の歪みの軸 D に、構造の軸 S を等ウェイトで足した D2 だけで組む。

投資哲学の二軸（``experiments/two_axis``）では、歪み（D）は ``sleeve_b``（モメンタム + CGO）。第 2 ラウンドで作った
インド市場の構造の軸 S（i007 の本命の合成: 値幅制限の張り付き・プロモーターの売り・MPS 超過・STCG の含み益・
同業の予想改訂など 10 本）は、単独の強さが D と同じくらいで（税後の対 EW +3.37 / +3.43）、D との順位相関は 0.24
と低い。両者を足せば、歪みの軸を単独で強くできるかを見る。

- 本命（``main``）: D2 = （D のパーセンタイル + S のパーセンタイル）/ 2（構成銘柄の中のパーセンタイル。片方しか
  無い銘柄はある方だけ）。組み方は i007 と同じ（上位 20% で買い、上位 40% から落ちたら売る、等ウェイト、
  毎月組み直す）。
- 変種: ``sleeve_b``（D だけ、同じ組み方。強化できたかを比べる相手）、``structure``（S だけ = i007 の本命の再現）。
- 親は i000（ユニバース等ウェイト）。強化できたかは、同じ月どうしの「D2 − D」の税後超過の差で判断する
  （``output/compare_sleeve_b.csv``）。

出力（``output/``）: ``variants_vs_ew.csv``（版の比較、対 EW）、``compare_sleeve_b.csv``（対 D）、
``compare_t014.csv``（参考）、``standalone.csv``（D2・D・S を同じ物差しで単独評価した表）、``corr_scores.csv``。

実行: ``uv run python -m auto_research_india.i010_distortion_axis_v2.run``（10 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import data
from auto_research.common import evaluate as ev_mod
from auto_research.common.evaluate import evaluate_many
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.i007_structure_axis.run import components

TRIAL = "i010"
NAME = "distortion_axis_v2"
PARENT = "i000"
SUMMARY = (
    "歪みの軸の強化（単独）: 既存の歪みの軸 D（sleeve_b = モメンタム + CGO）と構造の軸 S（i007 の本命の合成）の"
    "パーセンタイルの等ウェイト平均 D2 だけで組む（上位 20% で買い、上位 40% から落ちたら売る、等ウェイト）。"
    "親はユニバース等ウェイト。D だけの版との差で強化できたかを見る"
)
OUT = Path(__file__).resolve().parent / "output"


def structure_score() -> pd.DataFrame:
    """構造の軸 S（i007 の本命の合成スコア）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の 0〜1（高いほど良い、構成銘柄のみ）。

    Examples:
        >>> s = structure_score()  # doctest: +SKIP
    """
    table = axis.load_scans()
    comps, _ = components(table)
    return axis.composite(comps["main"], table)


def blend(
    parts: dict[str, pd.DataFrame], weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """スコアを構成銘柄の中のパーセンタイルにし、ある部品だけで加重平均する。

    Args:
        parts (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄（高いほど良い）。
        weights (dict[str, float] | None): 名前 → 重み（既定は等ウェイト）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の 0〜1（どの部品も無い銘柄・構成銘柄でない銘柄は NaN）。
            行と列は、全部品の行と列の和集合。

    Examples:
        >>> d2 = blend({"D": sleeve_b, "S": structure})  # doctest: +SKIP
        >>> d2_21 = blend({"D": sleeve_b, "S": structure}, {"D": 2.0, "S": 1.0})  # doctest: +SKIP
    """
    return _blend(parts, weights, data.members())


def _blend(
    parts: dict[str, pd.DataFrame],
    weights: dict[str, float] | None,
    members: pd.DataFrame,
) -> pd.DataFrame:
    """:func:`blend` の本体（構成銘柄を引数で受け取る。テスト用）。

    Args:
        parts (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄（高いほど良い）。
        weights (dict[str, float] | None): 名前 → 重み（既定は等ウェイト）。
        members (pd.DataFrame): スコア月 × 銘柄の構成銘柄の真偽。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の 0〜1。行と列は全部品の和集合（最初の部品に無い銘柄も、ほかの部品が
            あれば残す）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> a = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=idx, columns=list("wxyz"))
        >>> b = pd.DataFrame([[4.0, 3.0, np.nan, 1.0]], index=idx, columns=list("wxyz"))
        >>> mem = pd.DataFrame(True, index=idx, columns=list("wxyz"))
        >>> _blend({"a": a, "b": b}, None, mem).round(4).iloc[0].tolist()
        [0.4792, 0.4375, 0.625, 0.5208]

        最初の部品に列の無い銘柄（z）も、ほかの部品だけで並べる:

        >>> out = _blend({"a": a[["w", "x", "y"]], "b": b}, None, mem)
        >>> out.columns.tolist(), out.round(4).iloc[0].tolist()
        (['w', 'x', 'y', 'z'], [0.5, 0.5, 0.8333, 0.1667])
    """
    names = list(parts)
    weights = weights or {n: 1.0 for n in names}
    index, columns = parts[names[0]].index, parts[names[0]].columns
    for n in names[1:]:
        index = index.union(parts[n].index)
        columns = columns.union(parts[n].columns)
    mem = members.reindex(index=index, columns=columns).fillna(False).astype(bool)
    num = np.zeros(mem.shape)
    den = np.zeros(mem.shape)
    for n in names:
        part = parts[n].reindex(index=index, columns=columns)
        p = sa._pct(part.where(mem)).to_numpy(dtype=float)
        ok = np.isfinite(p)
        num += np.where(ok, p * weights[n], 0.0)
        den += np.where(ok, weights[n], 0.0)
    out = pd.DataFrame(
        np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan),
        index=index,
        columns=columns,
    )
    return out.where(mem)


def build() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """スコアとウェイトを作る。

    Returns:
        tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]: 版 → ウェイト、版 → スコア。

    Examples:
        >>> w, s = build()  # doctest: +SKIP
        >>> sorted(w)  # doctest: +SKIP
        ['main', 'sleeve_b', 'structure']
    """
    d = data.alpha("composite/sleeve_b")
    s = structure_score()
    scores = {
        "main": blend({"D": d, "S": s}),
        "sleeve_b": d,
        "structure": s,
    }
    w = {k: sa.topq_weights(v, exit=sa.HY_EXIT) for k, v in scores.items()}
    return w, scores


def diff_table(evals: dict[str, ev_mod.Evaluation], base: str) -> pd.DataFrame:
    """版ごとの、比べる相手（同じトライの中の版）との同じ月どうしの税後超過の差。

    Args:
        evals (dict[str, ev_mod.Evaluation]): 版 → 評価。
        base (str): 比べる相手の版の名前。

    Returns:
        pd.DataFrame: 行 = 版、列 = ``dev_at_excess``・``dev_at_excess_t``・``dev_diff_parent``・
            ``dev_diff_parent_t``・``dev_sub_wins``（``parent`` は ``base`` の版を指す）と、切り捨てた台帳での
            同じ差（``_rs`` 付きの列）。

    Examples:
        >>> diff_table(evals, "sleeve_b")  # doctest: +SKIP
    """
    b = evals[base].monthly
    diffs = {
        n: {
            **ev_mod.compare_monthly(e.monthly, b),
            **ev_mod.compare_monthly(e.monthly, b, col="at_excess_rs"),
        }
        for n, e in evals.items()
    }
    keys = [
        "dev_at_excess",
        "dev_at_excess_t",
        "dev_at_excess_rs",
        "dev_turnover",
        "dev_tax_drag",
    ]
    return ev_mod.metrics_frame(evals, keys).join(pd.DataFrame(diffs).T)


def score_correlations(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """スコアどうしの横断面の順位相関（開発期間の平均）。

    Args:
        scores (dict[str, pd.DataFrame]): 名前 → スコア。

    Returns:
        pd.DataFrame: 名前 × 名前の相関。
    """
    names = list(scores)
    out = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    mem = data.members()
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            x = scores[a].where(mem.reindex_like(scores[a]).fillna(False))
            out.loc[a, b] = out.loc[b, a] = axis.mean_corr(x, scores[b])
    return out


def main() -> None:
    """評価・保存・記録。

    Returns:
        None
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    w, scores = build()
    evals = evaluate_many({k: v for k, v in w.items() if k != "main"}, n_jobs=2)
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
    vs_d = diff_table(allv, "sleeve_b")
    vs_d.round(4).to_csv(OUT / "compare_sleeve_b.csv")
    vs_t014 = compare_table(allv, ["dev_at_excess", "dev_at_excess_t"], "t014")
    vs_t014.round(4).to_csv(OUT / "compare_t014.csv")
    print(vs_ew.round(2).to_string())
    print(vs_d.round(2).to_string())
    print(vs_t014.round(2).to_string())
    refs = {
        **scores,
        "sleeve_a": data.alpha("composite/sleeve_a"),
        "sleeve_d": data.alpha("composite/sleeve_d"),
        "comp_ew": data.alpha("composite/comp_ew"),
    }
    sc = score_correlations(refs)
    sc.round(4).to_csv(OUT / "corr_scores.csv")
    print(sc.round(2).to_string())
    specs = [
        sa.Spec("axis:d2", "axis", scores["main"], 1, "rank", "D2 = D + S（本命）"),
        sa.Spec("ref:sleeve_b", "ref", scores["sleeve_b"], 1, "rank", "D（sleeve_b）"),
        sa.Spec("axis:structure", "axis", scores["structure"], 1, "rank", "S（i007）"),
    ]
    tab, monthly = sa.scan(specs, n_jobs=3)
    sa.save_scan(tab, monthly, OUT, stem="standalone")
    cols = [c for c in sa.MAIN_COLS if c in tab.columns]
    print(tab[cols].round(2).T.to_string())


if __name__ == "__main__":
    main()
