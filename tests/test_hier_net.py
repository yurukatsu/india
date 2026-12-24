"""``scripts/hier_net.py`` のテスト（生データを使わない部分）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from hier_net import (
    dominant_labels,
    mix_values,
    node_values,
    peer_average,
    similarity,
)

D = pd.Timestamp("2020-01-31")


def _comps() -> dict[int, pd.DataFrame]:
    """2 階層の小さな構成比を作る。a と b は L2 も L3 も同じ、c は L2 だけ a と同じ、d は別。

    Returns:
        dict[int, pd.DataFrame]: 階層 → 構成比（長い形）。
    """
    l2 = pd.DataFrame(
        {"date": D, "bid": list("abcd"), "node": ["X", "X", "X", "Y"], "w": 1.0}
    )
    l3 = pd.DataFrame(
        {"date": D, "bid": list("abcd"), "node": ["x1", "x1", "x2", "y1"], "w": 1.0}
    )
    return {2: l2, 3: l3}


def test_similarity_gives_partial_credit_for_common_ancestor() -> None:
    """L2 だけ同じなら 1/2、両方同じなら 1、どちらも違えば 0（2 階層の平均）。"""
    s = similarity(_comps(), D, pd.Index(list("abcde")), (2, 3))
    assert s.loc["a", "b"] == pytest.approx(1.0)
    assert s.loc["a", "c"] == pytest.approx(0.5)
    assert s.loc["a", "d"] == pytest.approx(0.0)
    assert np.isnan(s.loc["a", "e"])  # 構成の無い銘柄
    np.testing.assert_allclose(
        s.loc[list("abcd"), list("abcd")], s.loc[list("abcd"), list("abcd")].T
    )


def test_peer_average_excludes_self_missing_and_zero_similarity() -> None:
    """自分・値の欠損・類似度 0 の銘柄は同業に入らない。"""
    s = similarity(_comps(), D, pd.Index(list("abcd")), (2, 3))
    v = pd.Series({"a": 1.0, "b": np.nan, "c": 3.0, "d": 100.0})
    out = peer_average(v, s, k=10)
    assert out["a"] == pytest.approx(3.0)  # b は欠損、d は類似度 0
    assert out["b"] == pytest.approx((1.0 * 1.0 + 0.5 * 3.0) / 1.5)
    assert np.isnan(out["d"])  # 同業がいない
    assert peer_average(v, s, k=1)["b"] == pytest.approx(1.0)


def test_dominant_labels_fall_back_to_parent_level() -> None:
    """細かい階層で銘柄が足りない業種は、親の階層のラベルになる。"""
    u = pd.DataFrame(1.0, index=[D], columns=list("abcde"))
    lab = dominant_labels(_comps(), u, (3, 2), min_size=2).iloc[0]
    assert lab["a"] == "L3:x1" and lab["b"] == "L3:x1"
    assert lab["c"] == "L2:X"
    assert lab["d"] == "L2:Y"  # 最後の階層は銘柄数によらず付ける
    assert pd.isna(lab["e"])


def test_node_values_use_only_pure_plays_and_min_firms() -> None:
    """ノードの値は単一事業の銘柄の時価加重で、銘柄が足りないノードは NaN。"""
    comp = pd.DataFrame(
        {
            "date": D,
            "bid": ["a", "b", "c", "c", "d"],
            "node": ["x", "x", "x", "y", "y"],
            "w": [1.0, 0.9, 0.5, 0.5, 1.0],
        }
    )
    vals = pd.DataFrame({"a": [1.0], "b": [3.0], "c": [100.0], "d": [7.0]}, index=[D])
    cap = pd.DataFrame({"a": [1.0], "b": [1.0], "c": [1.0], "d": [1.0]}, index=[D])
    nv = node_values(comp, vals, cap, min_firms=2)
    assert nv.loc[D, "x"] == pytest.approx(2.0)  # c は単一事業でないので入らない
    assert "y" not in nv.columns or np.isnan(nv.loc[D, "y"])
    nv1 = node_values(comp, vals, cap, min_firms=1)
    assert nv1.loc[D, "y"] == pytest.approx(7.0)


def test_mix_values_coverage_threshold() -> None:
    """値のあるノードの構成比が ``min_cover`` 未満なら NaN、以上なら値のあるノードで正規化する。"""
    comp = pd.DataFrame(
        {
            "date": D,
            "bid": ["a", "a", "b", "b"],
            "node": ["x", "y", "x", "z"],
            "w": [0.8, 0.2, 0.5, 0.5],
        }
    )
    nv = pd.DataFrame({"x": [1.0], "y": [np.nan], "z": [np.nan]}, index=[D])
    out = mix_values(comp, nv, min_cover=0.7)
    assert out.loc[D, "a"] == pytest.approx(1.0)
    assert "b" not in out.columns or np.isnan(out.loc[D, "b"])
