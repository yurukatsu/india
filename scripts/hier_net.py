"""FactSet の hierarchy データ（事業セグメント別売上）から、事業内容の近さのネットワークと業種を作る小道具。

``experiments/hier_net/01_network_newsy.ipynb`` から使う。読み込みと末端の集計は ``build_segment`` の部品を使う。

作るもの:

- **銘柄の事業構成のパネル**（:func:`bid_compositions`）: 月末 ``t`` × 銘柄（BID）× 階層 L のノードの売上構成比 ``w``。
  ``t`` 時点で見えている最新の年次レポート（ポイント・イン・タイム）を使い、会計期末から 24 か月を超えたものは使わない。
- **事業の近さ**（:func:`similarity`）: 階層 L ごとの構成比ベクトルのコサイン類似度を、指定の階層で平均したもの。
  末端が違っても共通の祖先があれば部分点が入る（L2 だけ同じなら 1/5、L2〜L6 まで同じなら 1）。
- **hierarchy の業種**（:func:`dominant_labels`）: 最大ノード。細かい階層で銘柄が ``min_size`` 未満なら親の階層にまとめる。
- **集計**: 類似度の上位 ``k`` 社の加重平均（:func:`peer_average`）、売上構成比で按分した事業ノードの値
  （:func:`node_values` と :func:`mix_values`）。

日付の規約は ``alphaeval`` と同じ（月末の ``DatetimeIndex``）。

Examples:
    ノートブックから::

        import sys; sys.path.insert(0, "../../scripts")
        from hier_net import bid_compositions, similarity, peer_average
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from build_segment import (
    MAX_AGE_MONTHS,
    ancestor_table,
    composition,
    leaf_rows,
    load_raw,
    report_panel,
)
from scipy import sparse

#: 類似度で平均する階層（事前に決めた）
SIM_LEVELS: tuple[int, ...] = (2, 3, 4, 5, 6)
#: 単一事業とみなす最大ノードの構成比（``build_segment.PURE_SHARE`` と同じ）
PURE_SHARE = 0.8


def bid_compositions(
    raw_dir: Path,
    universe: pd.DataFrame,
    levels: Sequence[int] = SIM_LEVELS,
    max_age_months: int = MAX_AGE_MONTHS,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    """月末 × 銘柄 × ノードの売上構成比（長い形）を階層ごとに作る。

    Args:
        raw_dir (Path): ``data/factset_hier``（``parquet/`` が要る）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバース（非構成銘柄は NaN）。構成銘柄だけに付ける。
        levels (Sequence[int]): 作る階層。
        max_age_months (int): 会計期末からの最大の経過月数。

    Returns:
        tuple[dict[int, pd.DataFrame], pd.DataFrame]: 階層 → 列 ``date``・``bid``・``node``・``w`` の表
        （各 ``date`` × ``bid`` で ``w`` の和は 1）と、``ancestor_table`` の出力（ノードの祖先）。

    Examples:
        >>> comps, anc = bid_compositions(Path("data/factset_hier"), univ)  # doctest: +SKIP
    """
    sec, rep, sd, idm = load_raw(raw_dir)
    anc = ancestor_table(sd, range(1, 12))
    leaves = leaf_rows(sec, anc)
    panel = report_panel(rep)
    cur = panel.drop_duplicates(["yyyymm", "entity"], keep="last")[
        ["yyyymm", "entity", "report_id", "period_end"]
    ]
    st = universe.stack().rename("u").reset_index()
    st.columns = ["date", "bid", "u"]
    st["yyyymm"] = st["date"].dt.year * 100 + st["date"].dt.month
    keys = st.merge(
        idm.rename(columns={"fsym_id_e": "entity"}), on=["bid", "yyyymm"], how="inner"
    ).merge(cur, on=["yyyymm", "entity"], how="inner")
    age = (keys["date"] - pd.to_datetime(keys["period_end"])).dt.days / 30.4375
    keys = keys[(age >= 0) & (age <= max_age_months)]
    keys = keys.drop_duplicates(["date", "bid"], keep="last")
    keys = keys[["date", "bid", "report_id", "yyyymm"]].astype(
        {"report_id": "int64", "yyyymm": "int64"}
    )
    out = {}
    for L in levels:
        comp = composition(leaves, anc, L)
        m = keys.merge(comp, on=["report_id", "yyyymm"], how="inner")
        out[L] = m[["date", "bid", "node", "w"]].reset_index(drop=True)
    return out, anc


def _matrix(comp: pd.DataFrame, bids: pd.Index) -> tuple[sparse.csr_matrix, np.ndarray]:
    """1 か月分の構成比（長い形）を、銘柄 × ノードの疎行列（行を L2 正規化）にする。"""
    c = comp[comp["bid"].isin(bids)]
    rows = bids.get_indexer(c["bid"])
    nodes, cols = np.unique(c["node"].to_numpy(), return_inverse=True)
    mat = sparse.csr_matrix(
        (c["w"].to_numpy(float), (rows, cols)), shape=(len(bids), len(nodes))
    )
    norm = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    has = norm > 0
    inv = np.where(has, 1.0 / np.where(has, norm, 1.0), 0.0)
    return sparse.diags(inv) @ mat, has


def similarity(
    comps: Mapping[int, pd.DataFrame],
    date: pd.Timestamp,
    bids: pd.Index,
    levels: Sequence[int] = SIM_LEVELS,
) -> pd.DataFrame:
    """月末 ``date`` の銘柄どうしの事業の近さ（階層ごとのコサイン類似度の平均、0〜1）。

    Args:
        comps (Mapping[int, pd.DataFrame]): :func:`bid_compositions` の出力。
        date (pd.Timestamp): 月末。
        bids (pd.Index): 対象の銘柄。
        levels (Sequence[int]): 平均する階層。

    Returns:
        pd.DataFrame: 銘柄 × 銘柄（対角は 1、構成の無い銘柄の行と列は NaN）。

    Examples:
        >>> c = {L: pd.DataFrame({"date": pd.Timestamp("2020-01-31"), "bid": ["a", "a", "b", "c"],
        ...        "node": ["x", "y", "x", f"z{L}"], "w": [0.5, 0.5, 1.0, 1.0]}) for L in (2, 3)}
        >>> s = similarity(c, pd.Timestamp("2020-01-31"), pd.Index(["a", "b", "c", "d"]), (2, 3))
        >>> round(s.loc["a", "b"], 3), s.loc["a", "c"], bool(np.isnan(s.loc["a", "d"]))
        (0.707, 0.0, True)
    """
    total = np.zeros((len(bids), len(bids)))
    has_all = np.ones(len(bids), bool)
    for L in levels:
        c = comps[L]
        mat, has = _matrix(c[c["date"] == date], bids)
        total += (mat @ mat.T).toarray()
        has_all &= has
    sim = total / len(levels)
    sim[~has_all, :] = np.nan
    sim[:, ~has_all] = np.nan
    return pd.DataFrame(sim, index=bids, columns=bids)


def peer_average(
    values: pd.Series,
    sim: pd.DataFrame,
    k: int = 10,
    min_sim: float = 0.0,
) -> pd.Series:
    """各銘柄について、自分を除く類似度の上位 ``k`` 社の値を、類似度で加重平均する。

    値が欠損の銘柄と、類似度が ``min_sim`` 以下の銘柄は同業に入れない。

    Args:
        values (pd.Series): 銘柄 → 値。
        sim (pd.DataFrame): :func:`similarity` の出力。
        k (int): 同業の数。
        min_sim (float): 同業に入れる類似度の下限（これより大きいこと）。

    Returns:
        pd.Series: 銘柄 → 同業の加重平均（同業がいなければ NaN）。

    Examples:
        >>> s = pd.DataFrame([[1, .9, .1], [.9, 1, .5], [.1, .5, 1]], index=list("abc"), columns=list("abc"))
        >>> peer_average(pd.Series([1.0, 2.0, 3.0], index=list("abc")), s, k=1).tolist()
        [2.0, 1.0, 2.0]
    """
    v = values.reindex(sim.columns).to_numpy(float)
    s = sim.to_numpy(float).copy()
    np.fill_diagonal(s, np.nan)
    s[:, ~np.isfinite(v)] = np.nan
    s[~(s > min_sim)] = np.nan
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        row = s[i]
        ok = np.where(np.isfinite(row))[0]
        if len(ok) == 0:
            continue
        top = ok[np.argsort(-row[ok], kind="stable")[:k]]
        w = row[top]
        out[i] = float((w * v[top]).sum() / w.sum())
    return pd.Series(out, index=sim.index)


def dominant_labels(
    comps: Mapping[int, pd.DataFrame],
    universe: pd.DataFrame,
    levels: Sequence[int] = (5, 4, 3, 2),
    min_size: int = 5,
) -> pd.DataFrame:
    """最大ノードによる業種ラベル。細かい階層から順に、まだ業種の無い銘柄の中で ``min_size`` 社以上の業種を確定する。

    最後の（最も粗い）階層では、銘柄数によらず残りの銘柄すべてにラベルを付ける。ラベルは ``"L{階層}:{ノード}"``。

    Args:
        comps (Mapping[int, pd.DataFrame]): :func:`bid_compositions` の出力。
        universe (pd.DataFrame): 月末 × 銘柄のユニバース。
        levels (Sequence[int]): 細かい順の階層。
        min_size (int): 業種の最小銘柄数。

    Returns:
        pd.DataFrame: 月末 × 銘柄のラベル（object、構成の無い銘柄は NaN）。

    Examples:
        >>> d = pd.Timestamp("2020-01-31")
        >>> c = {5: pd.DataFrame({"date": d, "bid": list("abc"), "node": ["p", "p", "q"], "w": 1.0}),
        ...      2: pd.DataFrame({"date": d, "bid": list("abc"), "node": ["X", "X", "X"], "w": 1.0})}
        >>> u = pd.DataFrame(1.0, index=[d], columns=list("abc"))
        >>> dominant_labels(c, u, (5, 2), min_size=2).iloc[0].tolist()
        ['L5:p', 'L5:p', 'L2:X']
    """
    tops = {}
    for L in levels:
        c = comps[L].sort_values("w", ascending=False).drop_duplicates(["date", "bid"])
        tops[L] = c.set_index(["date", "bid"])["node"]
    out = pd.DataFrame(index=universe.index, columns=universe.columns, dtype=object)
    for date in universe.index:
        assigned = pd.Series(dtype=object)
        for j, L in enumerate(levels):
            if date not in tops[L].index.get_level_values(0):
                continue
            lab = tops[L].loc[date]
            lab = lab[~lab.index.isin(assigned.index)]
            if lab.empty:
                continue
            last = j == len(levels) - 1
            size = lab.map(lab.value_counts())
            keep = lab if last else lab[size >= min_size]
            assigned = pd.concat([assigned, f"L{L}:" + keep.astype(str)])
        out.loc[date, assigned.index.intersection(out.columns)] = assigned
    return out.where(universe.notna())


def node_values(
    comp: pd.DataFrame,
    values: pd.DataFrame,
    weights: pd.DataFrame,
    pure_share: float = PURE_SHARE,
    min_firms: int = 5,
) -> pd.DataFrame:
    """事業ノードの値を、そのノードの単一事業の銘柄（最大ノードの構成比 ≥ ``pure_share``）の時価加重で作る。

    Args:
        comp (pd.DataFrame): 1 つの階層の :func:`bid_compositions` の出力。
        values (pd.DataFrame): 月末 × 銘柄の値（同じ月末の構成で集計する）。
        weights (pd.DataFrame): 月末 × 銘柄の時価ウェイト。
        pure_share (float): 単一事業とみなす構成比。
        min_firms (int): ノードの値に要る単一事業の銘柄数。

    Returns:
        pd.DataFrame: 月末 × ノードの値（銘柄が足りなければ NaN）。

    Examples:
        >>> d = pd.Timestamp("2020-01-31")
        >>> c = pd.DataFrame({"date": d, "bid": list("abc"), "node": ["x", "x", "y"], "w": [1.0, 0.9, 1.0]})
        >>> v = pd.DataFrame({"a": [1.0], "b": [3.0], "c": [5.0]}, index=[d])
        >>> w = pd.DataFrame({"a": [1.0], "b": [3.0], "c": [1.0]}, index=[d])
        >>> node_values(c, v, w, min_firms=2).round(2).iloc[0].to_dict()
        {'x': 2.5}
    """
    top = comp.sort_values("w", ascending=False).drop_duplicates(["date", "bid"])
    top = top[top["w"] >= pure_share]
    vs = values.stack().rename("v")
    ws = weights.stack().rename("cap")
    df = top.join(vs, on=["date", "bid"]).join(ws, on=["date", "bid"]).dropna()
    df["vc"] = df["v"] * df["cap"]
    g = df.groupby(["date", "node"])
    out = (g["vc"].sum() / g["cap"].sum()).where(g.size() >= min_firms)
    return out.dropna().unstack().reindex(values.index)


def mix_values(
    comp: pd.DataFrame,
    node_vals: pd.DataFrame,
    fallback: pd.DataFrame | None = None,
    parent: pd.Series | None = None,
    min_cover: float = 0.7,
) -> pd.DataFrame:
    """銘柄の値を、売上構成比で按分したノードの値の和 Σ_k w_ik · v_k として作る。

    値の無いノードは ``fallback``（親の階層のノードの値、``parent`` でノード → 親を引く）で埋める。
    それでも値のあるノードの構成比の合計が ``min_cover`` 未満の銘柄は NaN。値のあるノードだけで正規化する。

    Args:
        comp (pd.DataFrame): 1 つの階層の :func:`bid_compositions` の出力。
        node_vals (pd.DataFrame): 月末 × ノードの値（:func:`node_values`）。
        fallback (pd.DataFrame | None): 月末 × 親ノードの値。
        parent (pd.Series | None): ノード → 親ノード。
        min_cover (float): 値のあるノードの構成比の合計の下限。

    Returns:
        pd.DataFrame: 月末 × 銘柄の値。

    Examples:
        >>> d = pd.Timestamp("2020-01-31")
        >>> c = pd.DataFrame({"date": d, "bid": ["a", "a", "b"], "node": ["x", "y", "y"], "w": [0.6, 0.4, 1.0]})
        >>> nv = pd.DataFrame({"x": [1.0], "y": [np.nan]}, index=[d])
        >>> fb = pd.DataFrame({"P": [3.0]}, index=[d])
        >>> mix_values(c, nv, fb, pd.Series({"x": "P", "y": "P"})).round(2).iloc[0].to_dict()
        {'a': 1.8, 'b': 3.0}
    """
    nv = node_vals.stack().rename("v")
    df = comp.join(nv, on=["date", "node"])
    if fallback is not None and parent is not None:
        df["par"] = df["node"].map(parent)
        fv = fallback.stack().rename("fv")
        df = df.join(fv, on=["date", "par"])
        df["v"] = df["v"].fillna(df["fv"])
    df = df.dropna(subset=["v"])
    df["wv"] = df["w"] * df["v"]
    g = df.groupby(["date", "bid"])
    cover = g["w"].sum()
    out = (g["wv"].sum() / cover).where(cover >= min_cover)
    return out.dropna().unstack().reindex(node_vals.index)
