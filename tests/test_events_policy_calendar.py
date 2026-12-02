"""``scripts/build_events_policy_calendar.py`` のテスト（日付表と検出・集計の関数）。"""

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
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


m = _load_module("build_events_policy_calendar")


# ---------------------------------------------------------------------------
# 日付表
# ---------------------------------------------------------------------------
def test_event_tables_are_valid() -> None:
    """日付が一意で、出典が空でなく、既知の日付（土日の予算・会合外の RBI）が入っている。"""
    b = m.budget_events()
    assert b["date"].is_unique and b["source"].str.len().gt(0).all()
    assert set(
        b.loc[b["weekday"].isin(["Sat", "Sun"]), "date"].dt.strftime("%Y-%m-%d")
    ) == {
        "2015-02-28",
        "2020-02-01",
        "2025-02-01",
        "2026-02-01",
    }
    # 2017 年以降の本予算・暫定予算は 2/1（選挙年の 7 月の本予算を除く）
    feb = b[(b["date"].dt.year >= 2017) & (b["date"].dt.month == 2)]
    assert (feb["date"].dt.day == 1).all()
    assert "2024-07-23" in set(b["date"].dt.strftime("%Y-%m-%d"))

    r = m.rbi_events()
    assert r["date"].is_unique and r["date"].is_monotonic_increasing
    assert r["source"].str.len().gt(0).all()
    assert r.loc[r["after_hours"], "date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2013-07-15"
    ]
    assert (r.loc[r["date"] >= "2016-10-01", "regime"] == "mpc").all()

    e = m.election_events()
    assert (e.loc[e["kind"] == "exit_poll", "after_hours"]).all()
    s = m.shock_events()
    assert s["name"].is_unique and (s["end"] >= s["start"]).all()


def test_write_event_csvs_roundtrip(tmp_path: Path) -> None:
    """CSV に書き出して読み直すと同じ行数・日付になる。"""
    paths = m.write_event_csvs(tmp_path)
    assert set(paths) == {
        "union_budget",
        "rbi_policy",
        "general_election",
        "india_shocks",
    }
    b = pd.read_csv(paths["union_budget"], parse_dates=["date"])
    assert len(b) == len(m.BUDGETS)
    assert b["date"].equals(m.budget_events()["date"])


# ---------------------------------------------------------------------------
# 暦
# ---------------------------------------------------------------------------
def test_advance_tax_dates_rolls_forward_over_holidays() -> None:
    """納期が休日なら翌営業日、月をまたぐ・離れすぎる場合は捨てる。"""
    td = pd.bdate_range("2019-01-01", "2019-12-31")
    td = td.drop(pd.Timestamp("2019-03-15"))  # 休日扱い
    at = m.advance_tax_dates(td, "2019-01-01", "2019-12-31")
    assert at["date"].dt.strftime("%m-%d").tolist() == [
        "03-18",
        "06-17",
        "09-16",
        "12-16",
    ]
    assert (at["date"] >= at["due"]).all()
    # 月の後半が丸ごと欠けているときは採らない
    td2 = td[(td < "2019-06-10") | (td > "2019-07-31")]
    at2 = m.advance_tax_dates(td2, "2019-06-01", "2019-06-30")
    assert at2.empty


def test_last_trading_days_and_day_of_month() -> None:
    """月の最終営業日と、月内の営業日番号。"""
    td = pd.DatetimeIndex(
        ["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04", "2020-02-28"]
    )
    assert m.last_trading_days(td).strftime("%m-%d").tolist() == ["01-31", "02-28"]
    dom = m.trading_day_of_month(td)
    assert dom["tdm"].tolist() == [1, 2, 1, 2, 3]
    assert dom["to_end"].tolist() == [1, 0, 2, 1, 0]


# ---------------------------------------------------------------------------
# スプレッド
# ---------------------------------------------------------------------------
def _toy_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """月末の特性値・日次リターン・構成フラグの小さなパネル。"""
    days = pd.bdate_range("2020-02-03", "2020-03-31")
    cols = list("ABCDEFGHIJ")
    char = pd.DataFrame(
        [np.arange(10, dtype=float), np.arange(10, dtype=float)[::-1]],
        index=pd.to_datetime(["2020-01-31", "2020-02-29"]),
        columns=cols,
    )
    ret = pd.DataFrame(0.0, index=days, columns=cols)
    ret["J"] = 0.01  # 2 月の上位（J）
    ret["A"] = -0.01  # 2 月の下位（A）、3 月は A が上位
    mem = pd.DataFrame(True, index=days, columns=cols)
    return char, ret, mem


def test_quantile_spread_uses_previous_month_end() -> None:
    """月末 t の特性値 → 月 t+1 の日次スプレッド（先読みしない）。"""
    char, ret, mem = _toy_panel()
    sp = m.quantile_spread_daily(char, ret, mem, q=5, min_names=5)
    # 2 月: 上位 {I, J}、下位 {A, B} → (0.01 + 0) / 2 − (−0.01 + 0) / 2 = 0.01
    assert np.allclose(sp.loc["2020-02"], 0.01)
    # 3 月（2 月末の特性値が逆順）: 上位 {A, B}、下位 {I, J} → −0.01
    assert np.allclose(sp.loc["2020-03"], -0.01)
    # 上位 − 全体
    lo = m.quantile_spread_daily(char, ret, mem, q=5, min_names=5, against="all")
    assert np.allclose(lo.loc["2020-02"], 0.005 - 0.0)
    # 銘柄数が足りなければ NaN
    assert m.quantile_spread_daily(char, ret, mem, min_names=11).isna().all()


def test_group_and_basket_returns() -> None:
    """群のスプレッドは NaN の分類を両群から除く。バスケットは加重平均。"""
    days = pd.bdate_range("2020-02-03", periods=2)
    ret = pd.DataFrame([[0.02, 0.0, 1.0, 0.04]] * 2, index=days, columns=list("ABCD"))
    flag = pd.DataFrame([[1.0, 0.0, np.nan, 1.0]] * 2, index=days, columns=list("ABCD"))
    mem = pd.DataFrame(True, index=days, columns=list("ABCD"))
    g = m.group_spread_daily(flag, ret, mem, min_names=1)
    assert np.allclose(g, 0.03)
    assert m.group_spread_daily(flag, ret, mem, min_names=2).isna().all()
    w = pd.DataFrame([[1.0, 1.0, 1.0, 3.0]] * 2, index=days, columns=list("ABCD"))
    b = m.basket_return_daily(flag == 1, ret, w, min_names=1)
    assert np.allclose(b, (0.02 + 3 * 0.04) / 4)


def test_month_end_winner_spread_no_lookahead() -> None:
    """順位は月末の lookback_end 営業日前までのリターンで決まり、後の日のリターンは使わない。"""
    days = pd.bdate_range("2020-01-01", "2020-02-14")
    cols = list("ABCDE")
    ret = pd.DataFrame(0.0, index=days, columns=cols)
    ret.loc["2020-01-02", "A"] = 0.10  # 月内の勝ち組 A
    ret.loc["2020-01-29":"2020-01-31", "E"] = (
        0.50  # 順位付けの後の E の急騰は順位に影響しない
    )
    mem = pd.DataFrame(True, index=days, columns=cols)
    out = m.month_end_winner_spread(ret, mem, lookback_end=3, q=5, min_names=5)
    jan = out[out["month_end"] == "2020-01-31"].set_index("rel")["spread"]
    assert jan.index.tolist() == [-2, -1, 0, 1, 2, 3]
    # 勝ち組 = A（リターン 0）、負け組 = 同順位の最初の銘柄（B、0）なので E の急騰は出ない
    assert np.allclose(jan.to_numpy(), 0.0)
    with pytest.raises(ValueError):
        m.month_end_winner_spread(ret, mem, lookback_end=0)


# ---------------------------------------------------------------------------
# イベントの寄せ・窓
# ---------------------------------------------------------------------------
def test_events_with_data_drops_pre_start_and_missing() -> None:
    """系列の開始前・欠損日のイベントを落とし、土日は翌営業日に寄せる。"""
    td = pd.bdate_range("2020-01-01", periods=6)
    s = pd.Series([np.nan, 1.0, np.nan, 2.0, 3.0, 4.0], index=td)
    d = pd.to_datetime(
        ["2019-12-31", "2020-01-01", "2020-01-03", "2020-01-04", "2020-01-07"]
    )
    out = m.events_with_data(d, s, td)
    assert out.strftime("%m-%d").tolist() == ["01-06", "01-07"]


def test_window_percentile_alignment_and_null() -> None:
    """取引時間後の発表は翌営業日から、土日は月曜の 1 日窓、帰無はイベント窓を除く。"""
    idx = pd.bdate_range("2021-01-01", periods=400)
    s = pd.Series(0.0, index=idx)
    s.iloc[200] = -0.10
    w = m.window_percentile(s, idx[200], idx[200])
    assert w["n_days"] == 1 and w["value"] == pytest.approx(-0.10) and w["pct"] == 0.0
    # 取引時間後（strict）: 翌営業日から数える
    w2 = m.window_percentile(s, idx[199], idx[200], strict=True)
    assert w2["day0"] == idx[200] and w2["n_days"] == 1
    # 系列の開始前は NaN
    assert np.isnan(m.window_percentile(s, "2020-06-01", "2020-06-02")["value"])


def test_yield_change_on_uses_previous_trading_day() -> None:
    """利回りの変化は前営業日比（bp）、取引時間後なら翌営業日の変化。"""
    idx = pd.bdate_range("2020-01-01", periods=5)
    y = pd.DataFrame({"y2": [5.00, 5.00, 5.10, 5.30, 5.30]}, index=idx)
    out = m.yield_change_on(y, [idx[2], idx[2]], idx, strict=[False, True])
    assert out["y2"].round(1).tolist() == [10.0, 20.0]
    assert out["day0"].tolist() == [idx[2], idx[3]]


def test_rbi_repo_changes_are_filled() -> None:
    """RBI の表は全行で政策金利の変更幅が埋まっている（2026-06-05 は据え置き = 0 を確認済み）。"""
    r = m.rbi_events()
    assert r["repo_change_bp"].notna().all()
    assert r.loc[r["date"] == "2026-06-05", "repo_change_bp"].item() == 0


def test_quote_stats_frame_and_trailing_median(tmp_path: Path) -> None:
    """クオート・スプレッドと終値 − VWAP のずれは日次の中央値、異常値は捨てる。月次ファイルからも読める。"""
    d = pd.DataFrame(
        {
            "sedol": ["A", "B", "C", "A"],
            "market_date": ["2020-01-02"] * 3 + ["2020-01-03"],
            "exch_int_code": [132, 132, 132, 132],
            "unadj_close": [100.0, 50.0, 10.0, 100.0],
            "unadj_bid": [99.9, 49.9, 12.0, 99.8],  # C は bid > ask（捨てる）
            "unadj_ask": [100.1, 50.1, 11.0, 100.2],
            "unadj_vwap": [100.0, 51.0, 10.0, 99.0],
            "unadj_volume": [10, 10, 10, 10],
        }
    )
    out = m.quote_stats_frame(d)
    assert out.loc["2020-01-02", "qspread"] == pytest.approx((0.002 + 0.004) / 2)
    assert out.loc["2020-01-03", "close_vwap"] == pytest.approx(1 / 99)
    d.to_csv(tmp_path / "202001.csv", index=False)
    q = m.daily_quote_stats(tmp_path, start="202001")
    assert list(q.index.strftime("%Y-%m-%d")) == ["2020-01-02", "2020-01-03"]
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert m.rel_to_trailing_median(s, 2).tolist()[-1] == pytest.approx(4 / 2.5 - 1)


def test_xs_pure_spread_removes_sector_and_style() -> None:
    """フラグ群のリターンがセクターかスタイルで説明できるなら、純粋なスプレッドは 0 になる。"""
    days = pd.bdate_range("2020-01-01", periods=3)
    cols = [f"s{i}" for i in range(20)]
    rng = np.random.default_rng(0)
    sector = pd.DataFrame([[10.0] * 10 + [20.0] * 10] * 3, index=days, columns=cols)
    flag = pd.DataFrame(
        [[1.0] * 8 + [0.0] * 10 + [1.0] * 2] * 3, index=days, columns=cols
    )
    style = pd.DataFrame(rng.normal(size=(3, 20)), index=days, columns=cols)
    mem = pd.DataFrame(True, index=days, columns=cols)
    # リターン = セクター 10 は +1%、スタイル 1 単位あたり +0.5%（フラグ自体の効果は無い）
    r = (sector == 10).astype(float) * 0.01 + style * 0.005
    pure = m.xs_pure_spread(r, mem, {"x": style}, sector, flag, min_names=10)
    raw = r.where(flag == 1).mean(axis=1) - r.where(flag == 0).mean(axis=1)
    assert (raw.abs() > 0.003).all()
    assert pure.abs().max() < 1e-12
    # 五分位: 特性値 = スタイルそのものならスタイルを統制しなければ Q5 − Q1 が正
    q = m.xs_pure_spread(r, mem, {}, sector, style, kind="quintile", min_names=10)
    assert (q > 0).all()
