"""企業グループのシグナル（:mod:`auto_research_india.common.sig_groups`）のテスト（小さな合成データだけ）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_research_india.common import sig_groups as sg

T0 = pd.Timestamp("2015-06-30")


def _memb(rows: list[tuple[str, str, str | float, str]]) -> pd.DataFrame:
    """(月, 銘柄, グループ, 発行体) の行から所属の表を作る。"""
    return pd.DataFrame(rows, columns=["month", "bid", "group", "issuer"]).assign(
        month=lambda d: pd.to_datetime(d["month"])
    )


def test_mapping_is_consistent() -> None:
    """一覧の整合: 明示した名前は別のグループのトークンに当たらない、期間・別名・除外の参照先が正しい。"""
    for g, d in sg.GROUPS.items():
        for n in d.names:
            assert set(sg.token_groups(n)) <= {g}, n
    for name, ws in sg.WINDOWS.items():
        for w in ws:
            assert w.group in sg.GROUPS, name
    for name in sg.EXCLUDE:
        assert name not in sg._NAME_TO_GROUP
        assert name not in sg.WINDOWS
    # 別名と代表は同じグループ
    for alias, canon in sg.ISSUER_ALIAS.items():
        assert sg.match_group(alias, T0) == sg.match_group(canon, T0)


@pytest.mark.parametrize(
    ("name", "group"),
    [
        ("TATA_MOTORS", "TATA"),
        ("TITAN_COMPANY", "TATA"),
        ("KOTAK_MAHINDRA_BANK", "KOTAK"),  # MAHINDRA_ は先頭一致なので当たらない
        ("TECH_MAHINDRA", "MAHINDRA"),
        ("MAHINDRA_CIE_AUTOMOTIVE", None),  # CIE が支配
        ("CUMMINS_INDIA_KIRLOSKAR", None),
        ("DCM_SHRIRAM", None),
        ("SHRIRAM_TRANSPORT_FIN", "SHRIRAM"),
        ("APOLLO_HOSPITALS", None),
        ("APOLLO_TYRES", None),
        ("BIRLA_CORP", None),
        ("BIRLASOFT", "CK_BIRLA"),
        ("HINDALCO_INDUSTRIES", "ADITYA_BIRLA"),
        ("RELIANCE_INDUSTRIES", "RIL"),
        ("RELIANCE_POWER", "ADAG"),
        ("JINDAL_SOUTH_WEST", "JSW"),
        ("JINDAL_POLY_FILMS", None),
        ("JINDAL_STEEL_&_POWER", None),
        ("BAJAJ_AUTO", "BAJAJ"),
        ("BAJAJ_HINDUSTHAN", "BAJAJ_SHISHIR"),
        ("HIMACHAL_FUTURE_COMMU", None),
        ("FUTURE_RETAIL_(NEW)", "FUTURE"),
        ("SUN_TV_NETWORK", None),
        ("SUN_PHARMA_ADVANCED_RSCH", "SUN_PHARMA"),
        ("STERLING_BIOTECH", None),
        ("STERLITE_TECHNOLOGIES", "VEDANTA"),
        ("MAX_HEALTHCARE_INSTITUTE", None),
        ("INFOSYS", None),
    ],
)
def test_token_traps(name: str, group: str | None) -> None:
    """同じ単語を持つ別の家族・別の会社をグループに入れない。"""
    assert sg.match_group(name, T0) == group


def test_windows_are_point_in_time() -> None:
    """支配株主の交代は完了の月から / 前の月までだけ所属にする。"""
    m = pd.Timestamp
    assert sg.match_group("JSW_ISPAT_STEEL", m("2010-12-31")) is None
    assert sg.match_group("JSW_ISPAT_STEEL", m("2011-01-31")) == "JSW"
    assert sg.match_group("TV18_BROADCAST", m("2014-06-30")) == "NETWORK18"
    assert sg.match_group("TV18_BROADCAST", m("2014-07-31")) == "RIL"
    assert sg.match_group("MINDTREE", m("2019-06-30")) is None
    assert sg.match_group("MINDTREE", m("2019-07-31")) == "LT"
    assert sg.match_group("UNITED_SPIRITS", m("2014-06-30")) == "UB"
    assert sg.match_group("UNITED_SPIRITS", m("2014-07-31")) is None
    assert sg.match_group("FIRSTSOURCE_SOLUTIONS", m("2012-09-30")) == "ICICI"
    assert sg.match_group("FIRSTSOURCE_SOLUTIONS", m("2013-01-31")) is None
    assert sg.match_group("FIRSTSOURCE_SOLUTIONS", m("2013-06-30")) == "RPSG"
    # RPG の兄弟の分割（2010-08 に公表）の前は CESC と KEC が同じグループ、後は別
    assert sg.match_group("CESC", m("2010-07-31")) == "RPG"
    assert sg.match_group("KEC_INTERNATIONAL", m("2010-07-31")) == "RPG"
    assert sg.match_group("CESC", m("2010-08-31")) == "RPSG"
    assert sg.match_group("KEC_INTERNATIONAL", m("2010-08-31")) == "RPG"


def test_assign_and_qualify_count_issuers() -> None:
    """同じ発行体の 2 銘柄（DVR）は 1 社と数え、2 社に満たないグループは落とす。"""
    names = pd.DataFrame(
        {
            "month": [T0] * 5,
            "bid": ["m", "ma", "s", "d", "o"],
            "name": [
                "TATA_MOTORS",
                "TATA_MOTORS_A",
                "TATA_STEEL",
                "DALMIA_BHARAT",
                "ODCL",
            ],
        }
    )
    memb = sg.assign_groups(names)
    assert memb.set_index("bid")["issuer"].to_dict()["ma"] == "TATA_MOTORS"
    q = sg.qualify(memb)
    # Tata は 2 社（Motors と Steel）、Dalmia は別名で 1 社だけ
    assert sorted(q["bid"]) == ["m", "ma", "s"]


def test_peer_mean_excludes_self_and_same_issuer() -> None:
    """他社の平均: 自社と同じ発行体を除き、発行体ごとに平均してから等ウェイト、欠損は除く。"""
    memb = _memb(
        [
            ("2015-06-30", "a1", "G", "A"),
            ("2015-06-30", "a2", "G", "A"),
            ("2015-06-30", "b", "G", "B"),
            ("2015-06-30", "c", "G", "C"),
        ]
    )
    vals = pd.DataFrame(
        {"a1": [0.1], "a2": [0.3], "b": [0.5], "c": [np.nan]}, index=[T0]
    )
    out = sg.peer_mean(memb, vals).iloc[0]
    assert out["a1"] == pytest.approx(0.5)  # B だけ（A は自社、C は欠損）
    assert out["a2"] == pytest.approx(0.5)
    assert out["b"] == pytest.approx(0.2)  # A の 2 銘柄の平均
    assert out["c"] == pytest.approx(0.35)  # (0.2 + 0.5) / 2


def test_peer_mean_uses_same_month_only() -> None:
    """月 t の値は月 t の値だけで決まる（翌月の値を変えても変わらない）。"""
    t1 = pd.Timestamp("2015-07-31")
    memb = _memb([("2015-06-30", "a", "G", "A"), ("2015-06-30", "b", "G", "B")])
    v1 = pd.DataFrame({"a": [0.1, 0.9], "b": [0.2, -0.9]}, index=[T0, t1])
    v2 = v1.copy()
    v2.loc[t1] = [5.0, 5.0]
    o1, o2 = sg.peer_mean(memb, v1), sg.peer_mean(memb, v2)
    pd.testing.assert_frame_equal(o1, o2)
    assert o1.loc[T0, "a"] == pytest.approx(0.2)


def test_peer_mean_other_sectors_only() -> None:
    """セクターを渡すと、自社と同じセクターの他社も除く。"""
    memb = _memb([("2015-06-30", x, "G", x.upper()) for x in "abcd"])
    vals = pd.DataFrame({"a": [0.1], "b": [0.2], "c": [0.3], "d": [0.5]}, index=[T0])
    sec = pd.DataFrame(
        {"a": [10.0], "b": [10.0], "c": [20.0], "d": [np.nan]}, index=[T0]
    )
    out = sg.peer_mean(memb, vals, sector=sec).iloc[0]
    assert out["a"] == pytest.approx(
        0.3
    )  # c だけ（b は同じセクター、d はセクターが欠損）
    assert out["c"] == pytest.approx(0.15)  # a と b
    assert np.isnan(out["d"])


def test_govt_membership_moves_psu_out_of_named_group() -> None:
    """PSU は GOVT だけに入り、名前のグループは残りで数え直す。"""
    memb = _memb(
        [
            ("2015-06-30", "p1", "TATA", "P1"),
            ("2015-06-30", "t2", "TATA", "T2"),
            ("2015-06-30", "p2", np.nan, "P2"),
            ("2015-06-30", "x", np.nan, "X"),
        ]
    )
    psu = pd.DataFrame(
        {"p1": [1.0], "t2": [0.0], "p2": [1.0], "x": [np.nan]}, index=[T0]
    )
    grp = sg.govt_membership(memb, psu).set_index("bid")["group"]
    assert (grp["p1"], grp["p2"], grp["t2"]) == ("GOVT", "GOVT", "TATA")
    assert pd.isna(grp["x"])  # 保有者構成の欠損は PSU でない
    q = sg.qualify(sg.govt_membership(memb, psu))
    assert sorted(q["bid"]) == ["p1", "p2"]  # TATA は 1 社になって落ちる


def test_flag_panel_marks_rows() -> None:
    """所属の表の行だけが真。"""
    memb = _memb([("2015-06-30", "a", "G", "A"), ("2015-07-31", "b", "G", "B")])
    f = sg.flag_panel(memb)
    assert f.loc[T0].tolist() == [True, False]
    assert f.dtypes.unique().tolist() == [np.dtype(bool)]


def test_universe_names_ignores_sealed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """最終スコア月（封印中は 2021-12）より後のファイルは読まない。"""
    monkeypatch.delenv("AUTO_RESEARCH_UNSEAL", raising=False)
    for ym, name in ((202112, "TATA_STEEL"), (202201, "TATA_MOTORS")):
        pd.DataFrame({"yyyymm": [ym], "bid": ["x"], "name": [f" {name} "]}).to_pickle(
            tmp_path / f"{ym}.pkl"
        )
    monkeypatch.setattr(sg, "UNIVERSE_DIR", tmp_path)
    sg.universe_names.cache_clear()
    try:
        out = sg.universe_names()
    finally:
        sg.universe_names.cache_clear()
    assert out["month"].tolist() == [pd.Timestamp("2021-12-31")]
    assert out["name"].tolist() == ["TATA_STEEL"]
