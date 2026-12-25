"""``hier:peer_rev`` を、コアの予想改訂 ``rev3r`` から作り直す（``revision_ntm`` の欠けを避ける）。

``hier:peer_rev`` は、事業構成（hierarchy の L4）の類似度で重み付けした他社の予想改訂の平均。元の版は
``revision/revision_ntm``（``data/revision``、2025-10 まで）を使うので、2025-12 以降は値が無い。ここでは
同じ作り方で、値を ``core/rev3r``（名前から 3 か月の予想改訂の比率とみられるが、
定義の記述は手元に無い。``revision_ntm`` と順位相関 0.5〜0.7、2026-07 まで）に替える。

確かめること（開発期間、封印したまま）:

1. 元の版との順位相関
2. 単独の物差しでの比較（``hier:peer_rev`` と ``hier:peer_rev3r``）
3. 「二軸 + S」の S の部品を差し替えた版と、元の版の比較

出力: ``output/peer_rev3r.csv``（単独の指標）、``output/peer_rev3r_corr.csv``（相関・上位の重なり）

実行: ``uv run python -m auto_research_india.bax_export.peer_rev_core``（20 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import data
from auto_research_india.bax_export.check_ex_peer_rev import COLS, overlap
from auto_research_india.bax_export.run import S_COMPONENTS, WEIGHTS
from auto_research_india.common import axis, structure
from auto_research_india.common import standalone as sa
from auto_research_india.i010_distortion_axis_v2.run import blend

OUT = Path(__file__).resolve().parent / "output"
NEW_NAME: str = "hier:peer_rev3r"


def peer_signal(x: pd.DataFrame) -> pd.DataFrame:
    """任意の値の、事業構成の類似度で重み付けした他社の平均（``hier:peer_rev`` と同じ作り方）。

    事業構成のある月（:func:`structure.composition` の月）だけ値を持つ。他社の類似度の合計が
    :data:`structure.MIN_SIM` 未満の銘柄は NaN。

    Args:
        x (pd.DataFrame): スコア月 × 銘柄の値（例 ``data.core("rev3r")``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄（構成銘柄のみ）。

    Examples:
        >>> p = peer_signal(data.core("rev3r"))  # doctest: +SKIP
    """
    mem = data.members()
    xv = x.reindex(index=mem.index, columns=mem.columns)
    comp_months = set(structure.composition()["month"].unique())
    res: dict[pd.Timestamp, pd.Series] = {}
    for t in mem.index:
        if t not in comp_months:
            continue
        members = mem.columns[mem.loc[t].to_numpy()]
        res[t] = structure._peer_average(
            structure.similarity(t, members), xv.loc[t, members]
        )
    p = pd.DataFrame(res).T.reindex(index=mem.index, columns=mem.columns)
    return p.astype(float).where(mem)


def peer_rev3r_spec() -> sa.Spec:
    """``hier:peer_rev3r`` の Spec（向き +1、連続値）。

    Returns:
        sa.Spec: シグナル。

    Examples:
        >>> peer_rev3r_spec().name  # doctest: +SKIP
        'hier:peer_rev3r'
    """
    return sa.Spec(
        NEW_NAME,
        "hierarchy",
        peer_signal(data.core("rev3r")),
        sign=1,
        kind="rank",
        hypothesis="事業構成の似た同業の予想改訂（core/rev3r）が個社に波及する",
    )


def s_specs(table: pd.DataFrame, new: sa.Spec) -> list[sa.Spec]:
    """S の部品のうち ``hier:peer_rev`` を ``new`` に差し替えた一覧。

    Args:
        table (pd.DataFrame): :func:`axis.load_scans` の表。
        new (sa.Spec): 差し替える Spec。

    Returns:
        list[sa.Spec]: 10 本の部品。

    Examples:
        >>> sp = s_specs(axis.load_scans(), peer_rev3r_spec())  # doctest: +SKIP
    """
    names = sorted(S_COMPONENTS - {"hier:peer_rev"})
    return [axis.spec_of(n, table) for n in names] + [new]


def two_axis(s: pd.DataFrame) -> pd.DataFrame:
    """S から「二軸 + S」のスコア（0〜1）を作る。

    Args:
        s (pd.DataFrame): 構造の軸 S。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> z = two_axis(s)  # doctest: +SKIP
    """
    parts = {
        "a": data.alpha("composite/sleeve_a"),
        "b": data.alpha("composite/sleeve_b"),
        "S": s,
        "d": data.alpha("composite/sleeve_d"),
    }
    return blend(parts, WEIGHTS)


def main() -> None:
    """比べて ``output/`` に書く。"""
    warnings.simplefilter("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    table = axis.load_scans()
    old = axis.spec_of("hier:peer_rev", table)
    new = peer_rev3r_spec()
    s_old = axis.composite(sorted(S_COMPONENTS), table)
    s_new = axis.composite_specs(s_specs(table, new))
    cands = {
        "hier:peer_rev": old,
        NEW_NAME: new,
        "two_axis_s": sa.Spec("two_axis_s", "bax", two_axis(s_old)),
        "two_axis_s_r3": sa.Spec("two_axis_s_r3", "bax", two_axis(s_new)),
    }
    rows = {}
    for k, sp in cands.items():
        r = sa.evaluate_signal(sp, refs=True)
        rows[k] = {c: r.metrics.get(c) for c in COLS}
        print(k, "done", flush=True)
    t = pd.DataFrame(rows).T
    t.to_csv(OUT / "peer_rev3r.csv")
    corr = pd.DataFrame(
        {
            "peer_rev vs peer_rev3r": overlap(old.panel, new.panel),
            "S vs S_r3": overlap(s_old, s_new),
            "two_axis_s vs two_axis_s_r3": overlap(
                cands["two_axis_s"].panel, cands["two_axis_s_r3"].panel
            ),
        }
    ).T
    corr.to_csv(OUT / "peer_rev3r_corr.csv")
    print(t.round(2).T.to_string())
    print(corr.round(3).to_string())


if __name__ == "__main__":
    main()
