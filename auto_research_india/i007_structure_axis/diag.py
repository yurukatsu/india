"""i007 の事後の確認: 合成の中で、フラグの部品が上位 20% をどれだけ入れ替えているか。

本命（10 本）と、連続値の部品だけの版（``rank_only``: ``tax:st_gain``・``hier:peer_rev``）を比べる。
README の考察（連続値の部品が順位の土台で、フラグは上位 20% の一部を入れ替える）の根拠を、保存できる形で出す。

出力（``output/``）: ``flag_role.csv``（開発期間の月平均）。

実行: ``uv run python -m auto_research_india.i007_structure_axis.diag``（2 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.i007_structure_axis.run import components
from auto_research_india.i008_structure_screen.run import CIRCUIT, HOLDER, red_flags

OUT = Path(__file__).resolve().parent / "output"


def q5_mask(score: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """各月の構成銘柄の中で、スコアの上位 20% に入るか（毎月の Q5、ヒステリシスなし）。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄（高いほど良い）。
        members (pd.DataFrame): スコア月 × 銘柄の構成銘柄の真偽。

    Returns:
        pd.DataFrame: ``members`` と同じ形の真偽。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> s = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]], index=idx, columns=list("abcde"))
        >>> m = pd.DataFrame(True, index=idx, columns=list("abcde"))
        >>> q5_mask(s, m).iloc[0].tolist()
        [False, False, False, False, True]
    """
    s = score.reindex(index=members.index, columns=members.columns).where(members)
    return sa._pct(s) >= 1.0 - sa.TOP_SHARE


def flag_role(
    main: pd.DataFrame,
    rank_only: pd.DataFrame,
    avoid: pd.DataFrame,
    hold: pd.DataFrame,
    members: pd.DataFrame,
    w_main: pd.DataFrame | None = None,
    w_rank: pd.DataFrame | None = None,
) -> pd.Series:
    """本命と連続値だけの版の、上位 20% の違い（月平均）。

    Args:
        main (pd.DataFrame): 本命の合成スコア。
        rank_only (pd.DataFrame): 連続値の部品だけの合成スコア。
        avoid (pd.DataFrame): 避ける印（向き −1 のフラグ）のどれかが立っているか。
        hold (pd.DataFrame): 持つ印（向き +1 のフラグ、``ev:news_up``）が立っているか。
        members (pd.DataFrame): 構成銘柄（開発期間に切ったもの）。
        w_main (pd.DataFrame | None): 本命のウェイト（与えると保有の重なりも出す）。
        w_rank (pd.DataFrame | None): 連続値だけの版のウェイト。

    Returns:
        pd.Series: ``rank_corr``（横断面の順位相関）・``q5_n``・``q5_overlap``（本命の Q5 のうち連続値だけの版の
        Q5 にも入る割合）・``q5_swapped``（入れ替わる銘柄数）・``avoid_share_rank`` / ``avoid_share_main``
        （各 Q5 のうち避ける印の立つ割合）・``hold_share_rank`` / ``hold_share_main``・``hold_entered``（本命の
        Q5 にだけ入った、持つ印の立つ銘柄数）・``avoid_union``（避ける印の立つ銘柄数）・``held_overlap``（保有の
        重なり）。

    Examples:
        >>> r = flag_role(s_main, s_rank, avoid, hold, mem)  # doctest: +SKIP
    """
    mem = members.astype(bool)
    q_m, q_r = q5_mask(main, mem), q5_mask(rank_only, mem)
    av = avoid.reindex_like(mem).fillna(False).astype(bool) & mem
    ho = hold.reindex_like(mem).fillna(False).astype(bool) & mem
    n_m, n_r = q_m.sum(axis=1), q_r.sum(axis=1)
    out = {
        "rank_corr": axis.mean_corr(main.where(mem), rank_only.where(mem)),
        "q5_n": float(n_m.mean()),
        "q5_overlap": float(((q_m & q_r).sum(axis=1) / n_m).mean()),
        "q5_swapped": float((q_m & ~q_r).sum(axis=1).mean()),
        "avoid_share_rank": float(((q_r & av).sum(axis=1) / n_r).mean()),
        "avoid_share_main": float(((q_m & av).sum(axis=1) / n_m).mean()),
        "hold_share_rank": float(((q_r & ho).sum(axis=1) / n_r).mean()),
        "hold_share_main": float(((q_m & ho).sum(axis=1) / n_m).mean()),
        "hold_entered": float((q_m & ~q_r & ho).sum(axis=1).mean()),
        "avoid_union": float(av.sum(axis=1).mean()),
    }
    if w_main is not None and w_rank is not None:
        hm = (w_main.reindex_like(mem).fillna(0.0) > 0) & mem
        hr = (w_rank.reindex_like(mem).fillna(0.0) > 0) & mem
        out["held_overlap"] = float(((hm & hr).sum(axis=1) / hm.sum(axis=1)).mean())
    return pd.Series(out)


def main() -> None:
    """集計して保存する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    table = axis.load_scans()
    comps, _ = components(table)
    s_main = axis.composite(comps["main"], table)
    s_rank = axis.composite(comps["rank_only"], table)
    dev = slice(config.EVAL_START, config.DEV_END)
    mem, _ = sa._base()
    avoid = red_flags(CIRCUIT + HOLDER, table)
    hold = sa._signed_panel(
        axis.spec_of("ev:news_up", table)
    )  # 向き +1 のフラグ（真偽）
    w_main = pd.read_pickle(OUT / "weights.pkl")
    w_rank = sa.topq_weights(s_rank, exit=sa.HY_EXIT)
    res = flag_role(
        s_main.loc[dev],
        s_rank.loc[dev],
        avoid.loc[dev],
        hold.loc[dev],
        mem.loc[dev],
        w_main.loc[dev],
        w_rank.loc[dev],
    )
    res.round(4).to_csv(OUT / "flag_role.csv", header=["value"])
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
