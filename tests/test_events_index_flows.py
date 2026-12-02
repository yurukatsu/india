"""``scripts/build_events_index_flows.py`` のテスト（MSCI 見直し・AMFI 区分・月替わりの検出）。"""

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
    spec.loader.exec_module(module)
    return module


m = _load_module("build_events_index_flows")


def test_classify_size_changes_kinds_and_review_months() -> None:
    """見直し月だけを使い、6 種類を正しく分類する。"""
    idx = pd.to_datetime(["2020-04-30", "2020-05-31", "2020-06-30"])
    ms = pd.DataFrame(
        {
            "new_small": [np.nan, 3, 3],
            "new_mid": [np.nan, 2, 2],
            "up_std": [3, 1, 1],
            "down_std": [2, 3, 3],
            "drop_small": [3, np.nan, np.nan],
            "drop_large": [1, np.nan, np.nan],
            "mid_to_large": [2, 1, 1],
            "large_to_mid": [1, 2, 2],
            "june_change": [3, 3, np.nan],  # 6 月は見直し月でないので無視
        },
        index=idx,
    )
    ev = m.classify_size_changes(ms, start="2020-01-01").set_index("bid")["kind"]
    assert ev.to_dict() == {
        "new_small": "small_add",
        "new_mid": "std_add",
        "up_std": "std_add",
        "down_std": "std_del",
        "drop_small": "small_del",
        "drop_large": "std_del",
        "mid_to_large": "large_up",
        "large_to_mid": "large_down",
    }


def test_classify_size_changes_respects_start() -> None:
    """``start`` より前の月はイベントにしない。"""
    idx = pd.to_datetime(["2010-04-30", "2010-05-31"])
    ms = pd.DataFrame({"A": [np.nan, 3]}, index=idx)
    assert m.classify_size_changes(ms, start="2011-01-01").empty


def test_detect_effective_days_peak_and_fallback() -> None:
    """ピークがあれば検出し、無ければ月の最終営業日に戻す。"""
    days = pd.bdate_range("2020-04-01", "2020-05-29")
    at = pd.DataFrame(0.0, index=days, columns=["A", "B", "C"])
    at.loc["2020-05-26", ["A", "B"]] = 2.0
    ev = pd.DataFrame(
        {
            "bid": ["A", "B", "C"],
            "known": pd.to_datetime(["2020-05-31", "2020-05-31", "2020-04-30"]),
        }
    )
    out = m.detect_effective_days(at, ev).set_index("known")
    may = out.loc[pd.Timestamp("2020-05-31")]
    assert may["detected"] and may["effective"] == pd.Timestamp("2020-05-26")
    apr = out.loc[pd.Timestamp("2020-04-30")]
    assert not apr["detected"] and apr["effective"] == pd.Timestamp("2020-04-30")


def test_log_abnormal_turnover_uses_lagged_base() -> None:
    """基準は ``gap`` 日前までの中央値なので、当日の急増は基準に入らない。"""
    to = pd.DataFrame({"A": [1.0] * 40 + [10.0]})
    out = m.log_abnormal_turnover(to, window=20, gap=5)
    assert out["A"].iloc[-1] == pytest.approx(np.log(10.0), rel=1e-6)
    assert out["A"].iloc[:5].isna().all()


def test_daily_full_cap_uses_previous_month_shares() -> None:
    """当月の日次時価総額 = 前月末の株数 × 当日の終値。前月末に構成でなければ NaN。"""
    days = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03", "2020-03-02"])
    close = pd.DataFrame(
        {"A": [9.0, 10.0, 11.0, 12.0], "B": [1.0, 1.0, 1.0, 1.0]}, index=days
    )
    fm = pd.DataFrame(
        {"A": [100.0, np.nan], "B": [np.nan, 5.0]},
        index=pd.to_datetime(["2020-01-31", "2020-02-29"]),
    )
    out = m.daily_full_cap(fm, close)
    assert np.isnan(out.loc["2020-01-31", "A"])
    assert out.loc["2020-02-03", "A"] == pytest.approx(110.0)
    assert np.isnan(out.loc["2020-03-02", "A"])  # 2 月末は構成でない
    assert out.loc["2020-03-02", "B"] == pytest.approx(5.0)


def test_six_month_avg_rank_coverage_filter() -> None:
    """値のある日が半分未満の銘柄は順位を付けない。"""
    days = pd.bdate_range("2020-01-01", "2020-06-30")
    dcap = pd.DataFrame({"A": 1.0, "B": 3.0, "C": np.nan}, index=days)
    dcap.loc[days[-10:], "C"] = 100.0
    r = m.six_month_avg_rank(dcap, [pd.Timestamp("2020-06-30")])
    assert r["bid"].tolist() == ["B", "A"]
    assert r["rank"].tolist() == [1, 2]


def test_calibrated_thresholds_interpolates_between_known_dates() -> None:
    """境界値のある日は件数、間の日は線形補間、範囲外は端の値。"""
    dates = pd.to_datetime(["2019-06-30", "2019-12-31", "2020-06-30", "2020-12-31"])
    rows = []
    for d, caps in zip(dates, [[5, 4, 3, 2, 1]] * 4, strict=True):
        for i, c in enumerate(caps):
            rows.append(
                {"list_date": d, "bid": f"S{i}", "avg_cap": float(c), "rank": i + 1}
            )
    r = pd.DataFrame(rows)
    cut = {"2019-12-31": (4.5, 2.5, "a"), "2020-12-31": (2.5, 1.5, "b")}
    th = m.calibrated_thresholds(r, cut).set_index("list_date")
    assert th.loc["2019-06-30", ["k_large", "k_mid"]].tolist() == [1, 3]
    assert th.loc["2019-12-31", ["k_large", "k_mid"]].tolist() == [1, 3]
    assert th.loc["2020-12-31", ["k_large", "k_mid"]].tolist() == [3, 4]
    assert th.loc["2020-06-30", "k_large"] == 2  # 1 と 3 の間
    assert th["calibrated"].tolist() == [False, True, False, True]


def test_amfi_category_events_transitions_and_controls() -> None:
    """区分の変化と、境界付近に留まった対照を分ける。"""
    d0, d1 = pd.Timestamp("2020-06-30"), pd.Timestamp("2020-12-31")
    prev = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
    cur = {"A": 2, "B": 1, "C": 4, "D": 3, "E": 5, "F": 6}
    rows = [
        {"list_date": d0, "bid": b, "avg_cap": 10.0 - k, "rank": k}
        for b, k in prev.items()
    ]
    rows += [
        {"list_date": d1, "bid": b, "avg_cap": 10.0 - k, "rank": k}
        for b, k in cur.items()
    ]
    th = pd.DataFrame({"list_date": [d0, d1], "k_large": [1, 1], "k_mid": [3, 3]})
    ev = m.amfi_category_events(pd.DataFrame(rows), th, band=2).set_index("bid")["kind"]
    assert ev["A"] == "L→M"
    assert ev["B"] == "M→L"
    assert ev["C"] == "M→S"
    assert ev["D"] == "S→M"
    assert ev["E"] == "control_S_nearM"  # 小型のまま、中型の境界 3 から 2 位以内
    assert "F" not in ev.index  # 境界から 3 位離れている


def test_turn_of_month_flags_count() -> None:
    """各月で月末 1 日 + 月初 3 日 = 4 日に印が付く。"""
    days = pd.bdate_range("2021-01-01", "2021-12-31")
    f = m.turn_of_month_flags(days, before=1, after=3)
    per_month = f.groupby(days.to_period("M")).sum()
    assert (per_month == 4).all()
    assert f.loc["2021-01-29"] and f.loc["2021-02-03"] and not f.loc["2021-02-04"]
