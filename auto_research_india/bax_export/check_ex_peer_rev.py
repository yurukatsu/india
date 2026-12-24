"""「二軸 + S」から ``hier:peer_rev``（``data/revision`` を使う唯一の部品）を除いたら、開発期間でどう変わるか。

``data/revision``（``revision_ntm``）を消した場合の影響を見る（2026-12-24 のユーザーの問い）。封印したまま
（開発期間 2009-01〜2021-12）で、単独の物差し（:func:`auto_research_india.common.standalone.evaluate_signal`）にかけ、
本命と除いた版を比べる。S 単独の 2 版も並べる。

出力: ``output/ex_peer_rev.csv``（版ごとの主な指標）、``output/ex_peer_rev_corr.csv``（本命との順位相関・上位 20% の重なり）

実行: ``uv run python -m auto_research_india.bax_export.check_ex_peer_rev``（15 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config, data
from auto_research_india.bax_export.run import S_COMPONENTS, WEIGHTS
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.i010_distortion_axis_v2.run import blend

OUT = Path(__file__).resolve().parent / "output"
#: 表に出す指標
COLS: list[str] = [
    "dev_q5_ew",
    "dev_q5_ew_t",
    "dev_q5_ew_2009_13",
    "dev_q5_ew_2014_17",
    "dev_q5_ew_2018_21",
    "dev_hy_vs_ew",
    "dev_hy_vs_ew_t",
    "dev_hy_turnover",
    "dev_lo_vs_ew",
    "dev_ls",
    "dev_ls_t",
    "dev_ic1",
    "dev_alpha_ref",
    "dev_alpha_ref_t",
]


def scores() -> dict[str, pd.DataFrame]:
    """本命・除いた版と、S 単独の 2 版を作る。

    Returns:
        dict[str, pd.DataFrame]: 版の名前 → スコア月 × 銘柄（0〜1）。

    Examples:
        >>> s = scores()  # doctest: +SKIP
    """
    table = axis.load_scans()
    s_all = axis.composite(sorted(S_COMPONENTS), table)
    s_ex = axis.composite(sorted(S_COMPONENTS - {"hier:peer_rev"}), table)
    a = data.alpha("composite/sleeve_a")
    b = data.alpha("composite/sleeve_b")
    d = data.alpha("composite/sleeve_d")
    return {
        "two_axis_s": blend({"a": a, "b": b, "S": s_all, "d": d}, WEIGHTS),
        "two_axis_s_ex_peer_rev": blend({"a": a, "b": b, "S": s_ex, "d": d}, WEIGHTS),
        "S": s_all,
        "S_ex_peer_rev": s_ex,
    }


def overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """開発期間の順位相関の平均と、上位 20% の重なり（a の上位のうち b の上位にも入る割合）の平均。

    Args:
        a (pd.DataFrame): スコア月 × 銘柄。
        b (pd.DataFrame): 同上。

    Returns:
        dict[str, float]: ``rank_corr``・``top20_overlap``。

    Examples:
        >>> overlap(x, x)["top20_overlap"]  # doctest: +SKIP
        1.0
    """
    mem, _ = sa._base()
    win = mem.loc[config.EVAL_START : config.DEV_END].index
    pa = sa._pct(a.reindex(index=win, columns=mem.columns).where(mem.loc[win]))
    pb = sa._pct(b.reindex(index=win, columns=mem.columns).where(mem.loc[win]))
    top = 1.0 - sa.TOP_SHARE
    qa, qb = pa >= top, pb >= top
    ov = (qa & qb).sum(axis=1) / qa.sum(axis=1)
    return {
        "rank_corr": axis.mean_corr(a, b),
        "top20_overlap": float(ov.mean()),
    }


def main() -> None:
    """比べて ``output/`` に書く。"""
    warnings.simplefilter("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    sc = scores()
    rows = {}
    for k, v in sc.items():
        r = sa.evaluate_signal(sa.Spec(k, "bax", v, sign=1, kind="rank"), refs=True)
        rows[k] = {c: r.metrics.get(c) for c in COLS}
        print(k, "done", flush=True)
    t = pd.DataFrame(rows).T
    t.to_csv(OUT / "ex_peer_rev.csv")
    corr = pd.DataFrame(
        {
            "two_axis_s": overlap(sc["two_axis_s"], sc["two_axis_s_ex_peer_rev"]),
            "S": overlap(sc["S"], sc["S_ex_peer_rev"]),
        }
    ).T
    corr.to_csv(OUT / "ex_peer_rev_corr.csv")
    print(t.round(2).T.to_string())
    print(corr.round(3).to_string())


if __name__ == "__main__":
    main()
