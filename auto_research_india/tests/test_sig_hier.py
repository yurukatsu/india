"""s05 事業階層・セグメントのシグナル（:mod:`auto_research_india.common.sig_hier`）のテスト。

小さな合成データだけを使う（実データは読まない）。時点の扱い（同じ月の値だけを使う、月末にそろえる、封印の後の行を
落とす）、同順位の多い値のフラグ化、同業の当月リターンの計算を確かめる。

実行: ``uv run pytest -q auto_research_india/tests/test_sig_hier.py``
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research_india.common import sig_hier
from auto_research_india.common import standalone as sa

#: 計画書（PLAN_round2.md の s05）の名前と向き
PLAN_S05: dict[str, int] = {
    "hier:peer_mom12": 1,
    "hier:peer_mom6": 1,
    "hier:gics_mom12": 1,
    "hier:class_gap12": 1,
    "hier:lag_gap12": 1,
    "hier:peer_rev": 1,
    "hier:gics_rev": 1,
    "hier:rev_gap": 1,
    "x:psu_rival_rbics": 1,
    "x:psu_rival_gics": 1,
    "seg:core_share": 1,
    "seg:seg_hhi": 1,
    "seg:focus_chg": 1,
    "seg:new_share": -1,
    "seg:nc_contrib": 1,
    "seg:nc_contrib_p": 1,
    "seg:mix_tailwind": 1,
    "seg:mix_shift": 1,
    "seg:excess_growth": 1,
    "seg:mix_profit": 1,
    "seg:excess_profit": 1,
    "seg:core_margin_rel": 1,
    "seg:core_margin_rel_p": 1,
    "seg:core_share_p": 1,
    "seg:pc_ret": 1,
    "seg:pc_ret_v": 1,
    "seg:pc_gap": 1,
    "seg:pc_gap_v": 1,
    "seg:sotp_gap": 1,
}


def _months(n: int, start: str = "2020-01-31") -> pd.DatetimeIndex:
    """月末の日付を ``n`` 個返す。

    Args:
        n (int): 月数。
        start (str): 最初の月末。

    Returns:
        pd.DatetimeIndex: 月末の日付。
    """
    t0 = pd.Timestamp(start)
    return pd.DatetimeIndex([t0 + pd.offsets.MonthEnd(k) for k in range(n)])


def test_signals_match_plan() -> None:
    """計画書の 29 本をすべて同じ名前・向きで持ち、追加は探索的と明記した 3 本以内。"""
    defs = {d.name: d for d in sig_hier.SIGNALS}
    assert len(defs) == len(sig_hier.SIGNALS)  # 名前の重複なし
    for name, sign in PLAN_S05.items():
        assert name in defs, name
        assert defs[name].sign == sign, name
        assert not defs[name].exploratory, name
    extra = [d for n, d in defs.items() if n not in PLAN_S05]
    assert len(extra) <= 3
    assert all(d.exploratory for d in extra)
    for d in sig_hier.SIGNALS:
        assert d.kind in ("rank", "flag")
        assert (d.kind == "flag") == (d.flag_rule in ("max", "pos"))
    # 同順位が有利な側の端に固まる 4 本だけがフラグ
    flags = {d.name for d in sig_hier.SIGNALS if d.kind == "flag"}
    assert flags == {
        "seg:core_share",
        "seg:seg_hhi",
        "seg:core_share_p",
        "seg:new_share",
    }


def test_to_score_panel_aligns_without_shift_and_drops_later_rows() -> None:
    """月の途中の日付は同じ月の月末に寄せ（ずらさない）、構成外は NaN、スコア月より後の行は落ちる。"""
    idx = _months(2)
    mem = pd.DataFrame({"a": [True, True], "b": [False, True]}, index=idx)
    p = pd.DataFrame(
        {"a": [1.0, 2.0, 99.0], "b": [3.0, 4.0, 99.0], "z": [5.0, 6.0, 7.0]},
        index=pd.to_datetime(["2020-01-10", "2020-02-29", "2020-03-31"]),
    )
    out = sig_hier.to_score_panel(p, mem)
    assert list(out.index) == list(idx)
    assert list(out.columns) == ["a", "b"]
    assert out.loc[idx[0], "a"] == 1.0  # 2020-01-10 → 2020-01-31（同じ月）
    assert np.isnan(out.loc[idx[0], "b"])  # 構成外
    assert out.loc[idx[1], "b"] == 4.0
    assert 99.0 not in out.to_numpy()  # スコア月より後（2020-03）は使わない


def test_tie_flag_rules_and_min_valid() -> None:
    """``max`` は値が 1、``pos`` は値 > 0。欠損・構成外は False、有効な銘柄が少ない月は全部 False。"""
    idx = _months(2)
    cols = list("abcde")
    mem = pd.DataFrame(True, index=idx, columns=cols)
    mem.loc[idx[0], "e"] = False
    p = pd.DataFrame(
        [
            [1.0, 1.0 - 1e-12, 0.7, np.nan, 1.0],  # e は構成外
            [1.0, np.nan, np.nan, np.nan, 0.0],  # 有効な銘柄 2
        ],
        index=idx,
        columns=cols,
    )
    f = sig_hier.tie_flag(p, mem, "max", min_valid=3)
    assert f.dtypes.eq(bool).all()
    assert f.loc[idx[0]].tolist() == [True, True, False, False, False]
    assert not f.loc[idx[1]].any()  # 有効な銘柄 2 < 3 → シグナルなし
    g = sig_hier.tie_flag(p, mem, "pos", min_valid=2)
    assert g.loc[idx[0]].tolist() == [True, True, True, False, False]
    assert g.loc[idx[1]].tolist() == [True, False, False, False, False]
    with pytest.raises(ValueError):
        sig_hier.tie_flag(p, mem, "median")


def test_tie_flag_uses_same_month_only() -> None:
    """月 t のフラグは月 t の値だけで決まる（翌月の値を変えても変わらない）。"""
    idx = _months(3)
    mem = pd.DataFrame(True, index=idx, columns=list("abc"))
    p = pd.DataFrame(
        [[1.0, 0.5, 0.2], [0.5, 1.0, 0.2], [0.5, 0.5, 1.0]],
        index=idx,
        columns=mem.columns,
    )
    f1 = sig_hier.tie_flag(p, mem, "max", min_valid=1)
    p2 = p.copy()
    p2.iloc[1:] = 1.0
    f2 = sig_hier.tie_flag(p2, mem, "max", min_valid=1)
    assert f1.iloc[0].equals(f2.iloc[0])
    assert f1.iloc[0].tolist() == [True, False, False]


def test_tie_heavy_rank_has_no_top_quintile() -> None:
    """上端の同順位が 4 割を超えると、ハーネスの順位では Q5 が空になる（フラグにする理由）。"""
    idx = _months(1)
    cols = [f"s{i}" for i in range(10)]
    mem = pd.DataFrame(True, index=idx, columns=cols)
    vals = [1.0] * 5 + [0.9, 0.8, 0.7, 0.6, 0.5]  # 5 割が 1 で同順位
    p = pd.DataFrame([vals], index=idx, columns=cols)
    q = np.floor(sa._pct(p).to_numpy() * sa.N_Q).clip(max=sa.N_Q - 1) + 1
    assert (q == sa.N_Q).sum() == 0
    share = sig_hier.favorable_tie_share(p, mem, sign=1, min_valid=5)
    assert share.iloc[0] == pytest.approx(0.5)
    assert share.iloc[0] >= sa.TOP_SHARE
    # 向き −1 の大半が 0 の値（new_share 型）も、向きをそろえると上端の同順位になる
    p0 = pd.DataFrame([[0.0] * 8 + [0.3, 0.1]], index=idx, columns=cols)
    assert sig_hier.favorable_tie_share(p0, mem, sign=-1, min_valid=5).iloc[0] == 0.8
    # 有効な銘柄が少ない月は NaN
    assert np.isnan(sig_hier.favorable_tie_share(p, mem, sign=1, min_valid=11).iloc[0])


def test_peer_return_uses_month_t_returns_and_excludes_self() -> None:
    """同業の当月リターンは月 t のリターンだけを使い、自社を除き、事業構成の無い月は NaN。"""
    idx = _months(3)
    cols = list("abc")
    mem = pd.DataFrame(True, index=idx, columns=cols)
    mem.loc[idx[1], "c"] = False
    S_full = pd.DataFrame(
        [[0.0, 1.0, 0.5], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0]], index=cols, columns=cols
    )

    def sim(t: pd.Timestamp, names: pd.Index) -> pd.DataFrame:
        """合成の類似度（構成銘柄に絞る）。"""
        return S_full.loc[names, names]

    ret = pd.DataFrame(
        [[0.10, 0.20, 0.40], [0.05, -0.10, 0.30], [9.0, 9.0, 9.0]],
        index=idx,
        columns=cols,
    )
    months = idx[:2]  # 3 か月目は事業構成が無い
    out = sig_hier.peer_return(ret, mem, sim, months, min_sim=0.5)
    # 月 0: a の同業 = (1·0.20 + 0.5·0.40) / 1.5、b の同業 = a、c の同業 = a
    assert out.loc[idx[0], "a"] == pytest.approx((0.20 + 0.5 * 0.40) / 1.5)
    assert out.loc[idx[0], "b"] == pytest.approx(0.10)
    assert out.loc[idx[0], "c"] == pytest.approx(0.10)
    # 月 1: c は構成外（類似度にも入らない）
    assert out.loc[idx[1], "a"] == pytest.approx(-0.10)
    assert np.isnan(out.loc[idx[1], "c"])
    # 月 2: 事業構成が無いので NaN（月 2 のリターンは使わない）
    assert out.loc[idx[2]].isna().all()
    # 翌月のリターンを変えても月 t の値は変わらない
    ret2 = ret.copy()
    ret2.iloc[1:] = -0.5
    out2 = sig_hier.peer_return(ret2, mem, sim, months[:1], min_sim=0.5)
    pd.testing.assert_series_equal(out.loc[idx[0]], out2.loc[idx[0]])
    # 類似度の合計が min_sim 未満なら NaN
    out3 = sig_hier.peer_return(ret, mem, sim, months[:1], min_sim=1.2)
    assert np.isnan(out3.loc[idx[0], "b"]) and not np.isnan(out3.loc[idx[0], "a"])


def test_peer_return_missing_month_returns_nan() -> None:
    """リターンの行が無い月は NaN（他の月の値で埋めない）。"""
    idx = _months(2)
    mem = pd.DataFrame(True, index=idx, columns=list("ab"))
    S = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=list("ab"), columns=list("ab"))
    ret = pd.DataFrame([[0.1, 0.2]], index=idx[:1], columns=list("ab"))
    out = sig_hier.peer_return(ret, mem, lambda t, m: S.loc[m, m], idx)
    assert out.loc[idx[0]].tolist() == [0.2, 0.1]
    assert out.loc[idx[1]].isna().all()
    empty = sig_hier.peer_return(ret, mem, lambda t, m: pd.DataFrame(), idx)
    assert empty.isna().all().all() and empty.shape == mem.shape
