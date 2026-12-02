"""``scripts/build_events_ownership_capital.py`` のテスト（検出ロジック）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_module(name: str) -> ModuleType:
    """スクリプトをモジュールとして読み込む（``scripts/`` を import パスに足す）。

    Args:
        name (str): スクリプト名（拡張子なし）。

    Returns:
        ModuleType: 読み込んだモジュール。
    """
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ev = _load_module("build_events_ownership_capital")

MAPPING = pd.DataFrame(
    {
        "sedol": ["S1", "S2"],
        "bid": ["A", "B"],
        "first": [200001] * 2,
        "last": [203012] * 2,
    }
)
NO_ADJ = pd.DataFrame(
    {
        "bid": pd.Series(dtype=str),
        "date": pd.Series(dtype="datetime64[ns]"),
        "kind": pd.Series(dtype=str),
    }
)


def _changes(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """変化点の表を作る。

    Args:
        rows (list[tuple[str, str, float, float]]): (sedol, 日付, 変化前の株数, 変化後の株数)。

    Returns:
        pd.DataFrame: :func:`change_points` と同じ列の表。
    """
    df = pd.DataFrame(rows, columns=["sedol", "date", "prev", "shares"])
    df["date"] = pd.to_datetime(df["date"])
    df["event_date"] = df["date"]
    df["chg"] = df["shares"] / df["prev"] - 1.0
    return df


# ---------------------------------------------------------------------------
# 調整係数の分類
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("factor", "kind"),
    [
        (0.1, "split"),
        (0.2, "split"),
        (0.2 * 2 / 3, "split"),  # 分割 + 無償
        (0.5, "split_or_bonus"),
        (0.25, "split_or_bonus"),
        (2 / 3, "bonus"),  # 1:2 の無償増資
        (1 / 3, "bonus"),  # 2:1 の無償増資
        (10 / 11, "bonus"),  # 1:10 の無償増資
        (0.990610, "rights_like"),  # Reliance 2020-05 のライツ
        (0.907850, "rights_like"),
        (0.363110, "demerger_like"),  # Thomas Cook → Quess 2019-12
        (10.0, "consolidation"),
        (1.0, "none"),
        (float("nan"), "none"),
    ],
)
def test_classify_adjustment(factor: float, kind: str) -> None:
    """係数の形から分割・無償・ライツ・会社分割を分ける。"""
    assert ev.classify_adjustment(factor) == kind


# ---------------------------------------------------------------------------
# 株数
# ---------------------------------------------------------------------------
def test_change_points_keeps_only_changes_per_sedol() -> None:
    """同じ SEDOL の中で値が変わった行だけを残し、SEDOL をまたいで比べない。"""
    s = pd.DataFrame(
        {
            "sedol": ["S1", "S1", "S1", "S2", "S2"],
            "date": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-01", "2020-01-02"]
            ),
            "unadj_num_shares": [100.0, 100.0, 95.0, 50.0, 50.0],
            "num_shares_event_date": [
                "2019-12-31",
                "2019-12-31",
                "2020-01-03",
                "2019-12-31",
                "2019-12-31",
            ],
        }
    )
    out = ev.change_points(s)
    assert out["sedol"].tolist() == ["S1"]
    assert out["chg"].round(4).tolist() == [-0.05]
    assert out["event_date"].iloc[0] == pd.Timestamp("2020-01-03")


def test_share_count_events_classifies_and_filters_ranges() -> None:
    """発行・自社株買いの範囲で分類し、範囲外（小さな ESOP・大きすぎる変化）は落とす。"""
    ch = _changes(
        [
            ("S1", "2020-01-10", 100.0, 100.1),  # ESOP（0.1%）→ 落とす
            ("S1", "2020-06-10", 100.1, 105.0),  # 発行
            ("S1", "2021-06-10", 105.0, 103.0),  # 自社株買い（−1.9%）
            ("S2", "2020-03-10", 50.0, 100.0),  # +100%（合併など）→ 落とす
        ]
    )
    out = ev.share_count_events(ch, NO_ADJ, MAPPING)
    assert out[["bid", "kind"]].values.tolist() == [["A", "issue"], ["A", "buyback"]]
    assert not out["reverted"].any()


def test_share_count_events_flags_round_trips_both_ways() -> None:
    """短期間に元へ戻った往復（自己株信託の出し入れなど）は、行きと帰りの両方に印を付ける。"""
    ch = _changes(
        [
            ("S1", "2021-09-30", 100.0, 90.0),
            ("S1", "2021-10-11", 90.0, 100.0),
        ]
    )
    out = ev.share_count_events(ch, NO_ADJ, MAPPING)
    assert out["reverted"].tolist() == [True, True]


def test_share_count_events_small_esop_before_buyback_is_not_a_reversal() -> None:
    """小さな増加の後の自社株買いを「戻り」と誤らない（行き過ぎは戻りではない）。"""
    ch = _changes(
        [
            ("S1", "2017-10-03", 100.0, 100.05),
            ("S1", "2017-12-21", 100.05, 93.5),
        ]
    )
    out = ev.share_count_events(ch, NO_ADJ, MAPPING)
    assert out[["kind", "reverted"]].values.tolist() == [["buyback", False]]


def test_share_count_events_drops_changes_near_adjustments() -> None:
    """分割・無償・ライツの日の前後の株数の変化は、調整で説明されるとみなして除く。"""
    ch = _changes(
        [("S1", "2020-06-20", 100.0, 110.0), ("S1", "2021-06-20", 110.0, 120.0)]
    )
    adj = pd.DataFrame(
        {"bid": ["A"], "date": pd.to_datetime(["2020-06-01"]), "kind": ["rights_like"]}
    )
    out = ev.share_count_events(ch, adj, MAPPING)
    assert out["date"].dt.strftime("%Y-%m-%d").tolist() == ["2021-06-20"]


def test_share_count_events_merges_episodes() -> None:
    """同じ種類の近い変化は 1 つのエピソードにまとめ、変化率は積み上げる。"""
    ch = _changes(
        [
            ("S1", "2019-05-10", 100.0, 99.0),
            ("S1", "2019-06-28", 99.0, 98.0),
            ("S1", "2020-06-28", 98.0, 97.0),
        ]
    )
    out = ev.share_count_events(ch, NO_ADJ, MAPPING)
    assert out["n_steps"].tolist() == [2, 1]
    assert out["chg"].round(4).tolist() == [-0.02, round(97 / 98 - 1, 4)]


# ---------------------------------------------------------------------------
# 保有者割合
# ---------------------------------------------------------------------------
def _rows() -> pd.DataFrame:
    """保有者割合の行（2 銘柄 × 4 か月）を作る。

    Returns:
        pd.DataFrame: :func:`shareholding_rows` と同じ列の表。
    """
    r = pd.DataFrame(
        {
            "ym": [202001, 202002, 202003, 202005] * 2,
            "bid": ["A"] * 4 + ["B"] * 4,
            "name": ["PSU"] * 4 + ["PVT"] * 4,
            "infocode": [1, 1, 1, 1, 2, 2, 3, 3],
            "placeholder": False,
            "govt_held_pct": [70.0, 64.0, 64.0, 60.0, 0.0, 0.0, 0.0, 0.0],
            "cmpy_held_pct": [0.0, 0.0, 0.0, 0.0, 50.0, 55.0, 40.0, 40.0],
            "emply_held_pct": 0.0,
        }
    )
    r["promoter_pct"] = r[["govt_held_pct", "cmpy_held_pct", "emply_held_pct"]].sum(
        axis=1
    )
    r["strat_hold_pct"] = r["promoter_pct"]
    return r


def test_stake_changes_requires_consecutive_months_and_same_infocode() -> None:
    """月が飛んだ組（202003 → 202005）と INFOCODE が替わった組（B の 202002 → 202003）は変化にしない。"""
    out = ev.stake_changes(_rows())
    got = out[["bid", "ym", "d_promoter_pct"]].values.tolist()
    assert got == [["A", 202002, -6.0], ["A", 202003, 0.0], ["B", 202002, 5.0]]


def test_stake_events_and_public_date() -> None:
    """政府の売却とプロモーターの買い増しを拾い、公開日はファイル月末 + 21 日。"""
    out = ev.stake_events(ev.stake_changes(_rows()))
    assert out[["bid", "kind", "delta"]].values.tolist() == [
        ["A", "govt_sale", -6.0],
        ["B", "promoter_up", 5.0],
    ]
    assert out["public_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-03-21",
        "2020-03-21",
    ]
    assert out["file_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-02-01",
        "2020-02-01",
    ]


def test_stake_events_excludes_transfers_within_strategic_holders() -> None:
    """政府 → 他の戦略保有者への付け替え（戦略保有の合計が動かない）は売却にしない。"""
    ch = pd.DataFrame(
        {
            "ym": [202209],
            "bid": ["REC"],
            "name": ["REC"],
            "prev_govt_held_pct": [53.0],
            "d_govt_held_pct": [-53.0],
            "prev_promoter_pct": [53.0],
            "d_promoter_pct": [0.0],
            "d_strat_hold_pct": [0.0],
        }
    )
    assert ev.stake_events(ch).empty
    assert len(ev.stake_events(ch, min_strat_change=0.0)) == 1


def test_link_share_change_window() -> None:
    """同じ四半期（ファイル月の 3 か月前の初日〜ファイル月末）の発行だけを希薄化とみなす。"""
    st = pd.DataFrame(
        {
            "bid": ["A", "A"],
            "ym": [202006, 202012],
            "file_date": pd.to_datetime(["2020-06-01", "2020-12-01"]),
        }
    )
    sh = pd.DataFrame(
        {
            "bid": ["A", "A"],
            "date": pd.to_datetime(["2020-03-01", "2020-07-15"]),
            "kind": ["issue", "issue"],
            "chg": [0.05, 0.05],
            "reverted": [False, True],
        }
    )
    assert ev.link_share_change(st, sh)["diluted"].tolist() == [True, False]


def test_public_date_from_file_month_handles_leap_year() -> None:
    """2 月末（閏年）からの 21 日。"""
    out = ev.public_date_from_file_month(np.array([202402]))
    assert out.strftime("%Y-%m-%d").tolist() == ["2024-03-21"]
