"""``scripts/build_events_microstructure.py`` のテスト（イベント検出の関数）。"""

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


bem = _load_module("build_events_microstructure")


def _frame(values: dict[str, list[float]], start: str = "2020-01-01") -> pd.DataFrame:
    """営業日 index のパネルを作る。

    Args:
        values (dict[str, list[float]]): 銘柄 → 値の列。
        start (str): 最初の営業日。

    Returns:
        pd.DataFrame: 営業日 × 銘柄。
    """
    n = len(next(iter(values.values())))
    return pd.DataFrame(values, index=pd.bdate_range(start, periods=n))


# ---------------------------------------------------------------------------
# 値幅制限
# ---------------------------------------------------------------------------


def test_nearest_band_tolerances() -> None:
    """帯の内側 0.3% まで・外側 0.05% までを一致とし、符号は無視する。"""
    r = np.array([0.0471, 0.0469, 0.0504, 0.0506, -0.0999, 0.199, 0.15])
    out = bem.nearest_band(r)
    np.testing.assert_allclose(out[[0, 2, 4, 5]], [0.05, 0.05, 0.10, 0.20])
    assert np.isnan(out[[1, 3, 6]]).all()


def test_detect_circuit_hits_upper_lower_locked() -> None:
    """上限・下限の張り付き、終日張り付き（locked）、終値 ≠ 高値の日は対象外。"""
    close = _frame({"A": [100.0, 110.0, 99.0, 99.5], "B": [50.0, 52.5, 53.0, 53.0]})
    high = _frame({"A": [100.0, 110.0, 105.0, 101.0], "B": [50.0, 52.5, 55.0, 53.0]})
    low = _frame({"A": [100.0, 104.0, 99.0, 99.0], "B": [50.0, 52.5, 52.0, 53.0]})
    vol = close * 0 + 1.0
    ev = bem.detect_circuit_hits(close, high, low, close, high, low, vol)
    got = {
        (r.bid, r.date.strftime("%m-%d")): (r.side, r.band, r.locked)
        for r in ev.itertuples()
    }
    # A: 1/2 上限 10%（終値 = 高値）、1/3 下限 10%（99 / 110 − 1 = −10%）
    assert got[("A", "01-02")] == (1, 0.10, False)
    assert got[("A", "01-03")] == (-1, 0.10, False)
    # B: 1/2 上限 5% で終日張り付き
    assert got[("B", "01-02")] == (1, 0.05, True)
    # A 1/6: 終値 99.5 ≠ 安値 99 → 対象外。B 1/3: 終値 53 ≠ 高値 55 → 対象外
    assert len(ev) == 3


def test_detect_circuit_hits_requires_volume_and_same_exchange() -> None:
    """出来高 0 の日と、前日と取引所が違う日は除く。"""
    close = _frame({"A": [100.0, 105.0, 110.25], "B": [100.0, 105.0, 110.25]})
    vol = _frame({"A": [1.0, 0.0, 1.0], "B": [1.0, 1.0, 1.0]})
    exch = _frame({"A": [132, 132, 132], "B": [132, 132, 14]})
    ev = bem.detect_circuit_hits(close, close, close, close, close, close, vol, exch)
    assert ev[["bid", "date"]].astype(str).values.tolist() == [
        ["B", "2020-01-02"],
        ["A", "2020-01-03"],
    ]


def test_detect_circuit_hits_low_price_tick_rounding() -> None:
    """低位株で呼値の丸めが帯の外に出ても（9.22 → 8.75 = −5.10%）連続の張り付きとして検出する。"""
    close = _frame({"A": [9.71, 9.22, 8.75, 8.31]})
    vol = close * 0 + 1.0
    ev = bem.detect_circuit_hits(close, close, close, close, close, close, vol)
    assert ev["date"].dt.strftime("%m-%d").tolist() == ["01-02", "01-03", "01-06"]
    assert (ev["band"] == 0.05).all()
    assert bem.circuit_streak(ev, close.index).tolist() == [1, 2, 3]
    # 呼値の補正を切ると 1/3 が抜けて連続が切れる（初日が水増しされる）
    ev0 = bem.detect_circuit_hits(
        close, close, close, close, close, close, vol, tick=None
    )
    assert ev0["date"].dt.strftime("%m-%d").tolist() == ["01-02", "01-06"]


def test_detect_circuit_hits_tick_tolerance_is_capped() -> None:
    """超低位株（前日 2 INR、呼値 2.5%）でも許容幅は ``MAX_TICK_TOL`` まで（2% 帯の誤検出を防ぐ）。"""
    close = _frame(
        {"A": [2.00, 1.97]}
    )  # −1.5%: 2% 帯から 0.5% 内側 → 上限 0.6% 以内なので一致
    vol = close * 0 + 1.0
    assert (
        len(bem.detect_circuit_hits(close, close, close, close, close, close, vol)) == 1
    )
    close2 = _frame({"A": [2.00, 1.98]})  # −1.0%: 2% 帯から 1% 内側 → 一致しない
    assert (
        len(
            bem.detect_circuit_hits(close2, close2, close2, close2, close2, close2, vol)
        )
        == 0
    )


def test_circuit_streak_counts_consecutive_days_by_side() -> None:
    """同じ向きの連続だけを数える（向きが変われば 1 に戻る）。"""
    d = pd.bdate_range("2020-01-01", periods=5)
    ev = pd.DataFrame(
        {
            "bid": ["A", "A", "A", "A", "B"],
            "date": d[[0, 1, 2, 4, 1]],
            "side": [1, 1, -1, -1, 1],
        }
    )
    assert bem.circuit_streak(ev, d).tolist() == [1, 2, 1, 1, 1]


# ---------------------------------------------------------------------------
# 出来高
# ---------------------------------------------------------------------------


def test_abnormal_volume_excludes_today_and_zero_days() -> None:
    """基準は前日までの中央値（窓の中の 0 の日は除く）。0 の日の比は欠損。"""
    v = _frame({"A": [2.0, 4.0, 0.0, 6.0, 100.0]})
    av = bem.abnormal_volume(v, lookback=3, min_obs=2)["A"]
    assert np.isnan(av.iloc[2])
    assert av.iloc[3] == pytest.approx(6.0 / 3.0)
    assert av.iloc[4] == pytest.approx(100.0 / 5.0)  # 窓 = [4, 欠損, 6]


def test_detect_volume_spikes_cooldown_and_exclusion() -> None:
    """直前 ``cooldown`` 日に急増があれば除き、除外日も除く。非構成銘柄も除く。"""
    av = _frame({"A": [11.0, 12.0, 1.0, 1.0, 15.0], "B": [1.0, 1.0, 20.0, 1.0, 1.0]})
    r = av * 0.0
    member = av > 0
    member.loc[:, "B"] = False
    ev = bem.detect_volume_spikes(av, r, member, cooldown=2)
    assert ev[["bid", "date"]].astype(str).values.tolist() == [
        ["A", "2020-01-01"],
        ["A", "2020-01-07"],
    ]
    ev2 = bem.detect_volume_spikes(av, r, av > 0, cooldown=0, exclude_days=av.index[:2])
    assert set(ev2["date"].astype(str)) == {"2020-01-03", "2020-01-07"}
    assert set(ev2["kind"]) == {"quiet"}


def test_market_volume_days_share() -> None:
    """構成銘柄のうち急増した割合が閾値以上の日。"""
    av = _frame({"A": [5.0, 5.0], "B": [5.0, 1.0], "C": [1.0, 1.0], "D": [1.0, 1.0]})
    days = bem.market_volume_days(av, av > 0, threshold=3.0, frac=0.5)
    assert list(days.strftime("%Y-%m-%d")) == ["2020-01-01"]


def test_index_review_days_months() -> None:
    """見直し月（2,3,5,6,8,9,11,12 月）の最後の営業日だけ。1 月は対象外。"""
    d = pd.bdate_range("2021-01-25", "2021-03-31")
    got = list(bem.index_review_days(d, last_n=1).strftime("%Y-%m-%d"))
    assert got == ["2021-02-26", "2021-03-31"]


# ---------------------------------------------------------------------------
# 決算期
# ---------------------------------------------------------------------------


def test_results_season_windows() -> None:
    """3 月期は 60 日、その他は 45 日まで。四半期末 + 10 日より前は期間外。"""
    d = pd.DatetimeIndex(
        [
            "2022-04-08",
            "2022-04-11",
            "2022-05-30",
            "2022-06-01",
            "2022-08-12",
            "2022-08-15",
        ]
    )
    s = bem.results_season(d)
    assert np.isnan(s.iloc[0])
    assert s.iloc[1] == 202203 and s.iloc[2] == 202203
    assert np.isnan(s.iloc[3])
    assert s.iloc[4] == 202206
    assert np.isnan(s.iloc[5])


def test_first_spike_in_season_takes_first_day_only() -> None:
    """各銘柄・各決算期の最初の急増日だけ（後の大きな急増は使わない = 先読みしない）。"""
    d = pd.DatetimeIndex(["2022-07-11", "2022-07-12", "2022-07-13", "2022-10-12"])
    av = pd.DataFrame({"A": [6.0, 50.0, 1.0, 7.0]}, index=d)
    ev = bem.first_spike_in_season(av, av > 0, bem.results_season(d))
    assert ev["date"].dt.strftime("%Y-%m-%d").tolist() == ["2022-07-11", "2022-10-12"]
    assert ev["season"].tolist() == [202206, 202209]


def test_first_spike_outside_season() -> None:
    """期間外の区間ごとに最初の急増日。期間内の急増は無視する。"""
    d = pd.DatetimeIndex(["2022-06-01", "2022-06-02", "2022-07-12", "2022-09-01"])
    av = pd.DataFrame({"A": [1.0, 6.0, 9.0, 8.0]}, index=d)
    ev = bem.first_spike_outside_season(av, av > 0, bem.results_season(d))
    assert ev["date"].dt.strftime("%Y-%m-%d").tolist() == ["2022-06-02", "2022-09-01"]


# ---------------------------------------------------------------------------
# 無償増資・分割
# ---------------------------------------------------------------------------


def test_is_simple_ratio() -> None:
    """整数比（分割・無償増資）と端数（株主割当）。"""
    assert bem.is_simple_ratio(0.2)
    assert bem.is_simple_ratio(2 / 3)
    assert bem.is_simple_ratio(1 / 3)
    assert not bem.is_simple_ratio(0.897231)
    assert not bem.is_simple_ratio(float("nan"))
    assert not bem.is_simple_ratio(0.0)


def test_detect_corporate_actions_kinds() -> None:
    """係数の変化日を権利落ち日とし、整数比 / 端数 / 併合を分ける。欠損日をまたいでも検出する。"""
    unadj = _frame(
        {
            "A": [100.0, 100.0, 50.0, 50.0, 50.0],
            "B": [100.0, np.nan, 90.0, 90.0, 90.0],
            "C": [10.0, 10.0, 10.0, 30.0, 30.0],
        }
    )
    adj = _frame(
        {
            "A": [50.0, 50.0, 50.0, 50.0, 50.0],
            "B": [89.7231, np.nan, 90.0, 90.0, 90.0],
            "C": [30.0, 30.0, 30.0, 30.0, 30.0],
        }
    )
    ev = bem.detect_corporate_actions(adj, unadj)
    got = {r.bid: (r.date.strftime("%m-%d"), r.kind) for r in ev.itertuples()}
    assert got == {
        "A": ("01-03", "bonus_split"),
        "B": ("01-03", "rights"),
        "C": ("01-06", "consolidation"),
    }
    assert ev.set_index("bid").loc["A", "factor"] == pytest.approx(0.5)


def test_share_growth_after_separates_rights_from_demerger() -> None:
    """権利落ち後に株数が増えた（株主割当）か、増えない（会社分割など）か。窓の外の変化は数えない。"""
    ev = pd.DataFrame(
        {"bid": ["R", "D", "X"], "date": pd.to_datetime(["2020-01-10"] * 3)}
    )
    ch = pd.DataFrame(
        {
            "bid": ["R", "R", "D"],
            "date": pd.to_datetime(["2020-02-15", "2020-03-01", "2020-12-01"]),
            "chg": [0.10, 0.10, 0.30],
        }
    )
    got = bem.share_growth_after(ev, ch)
    assert got.tolist() == pytest.approx([0.21, 0.0, 0.0])
