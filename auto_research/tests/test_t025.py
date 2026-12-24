"""t025（MSCI の除外を発表の翌営業日に売る）の部品のテスト。合成データだけなので数秒で終わる。

- 確認 (b): 手で計算した 1 件のイベントで、上書きの式・日付・監査の表が合う（:func:`test_hand_computed_event`）。
- 確認 (c): イベントの表を読むとき、2021-12-31 より後の日付の行を捨てる。
- 評価の写し: 元の表を渡すと共通の ``build_monthly`` と完全に一致し、上書きは ``port`` の該当月だけを変え、
  ``bm`` と ``ew`` を変えない（データの読み込みを合成データに差し替えて確かめる）。

実行: ``uv run pytest auto_research/tests/test_t025.py -q``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_research.common import config, data
from auto_research.common import evaluate as common_eval
from auto_research.t025_msci_deletion_exec import events as ev_mod
from auto_research.t025_msci_deletion_exec import overlay as ov

APR, MAY, JUN = (
    pd.Timestamp("2015-04-30"),
    pd.Timestamp("2015-05-31"),
    pd.Timestamp("2015-06-30"),
)


def _setup() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex
]:
    """手で計算できる 1 件のイベント（銘柄 x が 2015-05 に除外）の合成データ。

    - 営業日は 2015-04-01〜2015-06-05 の平日。効力発生日 T = 2015-05-28（木）、S = 9 営業日前の 2015-05-15、
      d_t = 2015-05-29、d_prev = 2015-04-30。
    - x の日次リターン: 05-05 に +17%、05-20 に −5%、05-28 に −3%（ほかは 0）。r_i(S, d_t] = 0.95 × 0.97 − 1
      = −0.0785。月の積み上げは 1.17 × 0.9215 − 1 = 0.078155。月次リターン R = 0.08。
    - 指数: 05-19 に +1%、05-29 に +2%。B(S, d_t] = 1.01 × 1.02 − 1 = 0.0302。

    Returns:
        tuple: (月次リターン, 日次リターン, 指数の日次リターン, イベント, 構成, 営業日)。
    """
    days = pd.bdate_range("2015-04-01", "2015-06-05")
    ret = pd.DataFrame(0.0, index=days, columns=["x", "y"])
    ret.loc["2015-05-05", "x"] = 0.17
    ret.loc["2015-05-20", "x"] = -0.05
    ret.loc["2015-05-28", "x"] = -0.03
    bench = pd.Series(0.0, index=days)
    bench.loc["2015-05-19"] = 0.01
    bench.loc["2015-05-29"] = 0.02
    rtn = pd.DataFrame(
        {"x": [0.01, 0.08, 0.03], "y": [0.02, -0.01, 0.04]}, index=[APR, MAY, JUN]
    )
    members = pd.DataFrame({"x": [True, False], "y": [True, True]}, index=[APR, MAY])
    events = pd.DataFrame({"bid": ["x"], "known": [MAY], "kind": ["small_del"]})
    return rtn, ret, bench, events, members, pd.DatetimeIndex(days)


def _calendar(days: pd.DatetimeIndex, effective: str = "2015-05-28") -> pd.DataFrame:
    """見直し月 2015-05 の日付の表。

    Args:
        days (pd.DatetimeIndex): 営業日。
        effective (str): 効力発生日。

    Returns:
        pd.DataFrame: :func:`events.review_calendar` の 1 行。
    """
    return ev_mod.review_calendar(pd.Series({MAY: pd.Timestamp(effective)}), days)


def test_load_sealed_csv_drops_rows_after_dev_end(tmp_path: Path) -> None:
    """日付の列のどれかが 2021-12-31 より後の行と、日付が欠損の行を捨てる（確認 (c)）。"""
    p = tmp_path / "ev.csv"
    p.write_text(
        "bid,known,date\n"
        "a,2021-11-30,2021-11-30\n"
        "b,2021-12-31,2022-01-03\n"
        "c,2022-02-28,2022-02-28\n"
        "d,2021-11-30,\n"
    )
    df = ev_mod.load_sealed_csv(p, ("known", "date"))
    assert df["bid"].tolist() == ["a"]
    assert (df[["known", "date"]] <= config.DEV_END).all().all()


def test_review_calendar_dates() -> None:
    """T は効力発生日以前の最後の営業日、S はその 9 営業日前、d_t と d_prev は月末以前の最後の営業日。"""
    days = pd.bdate_range("2015-04-01", "2015-06-05")
    # 効力発生日が土曜（05-30）でも T は金曜（05-29）
    cal = ev_mod.review_calendar(pd.Series({MAY: pd.Timestamp("2015-05-30")}), days)
    row = cal.loc[MAY]
    assert row["T"] == pd.Timestamp("2015-05-29")
    assert row["S"] == pd.Timestamp("2015-05-18")
    assert row["d_t"] == pd.Timestamp("2015-05-29")
    assert row["d_prev"] == pd.Timestamp("2015-04-30")
    assert row["T1"] == pd.Timestamp("2015-06-01")
    assert bool(row["apply"])
    # 診断 (a): T−5
    cal5 = ev_mod.review_calendar(pd.Series({MAY: pd.Timestamp("2015-05-28")}), days, 5)
    assert cal5.loc[MAY, "S"] == pd.Timestamp("2015-05-21")


def test_review_calendar_no_apply_when_sell_day_before_prev_month_end() -> None:
    """S が前月の判断日以前なら当てない（効力発生日が月初）。"""
    days = pd.bdate_range("2015-04-01", "2015-06-05")
    cal = ev_mod.review_calendar(pd.Series({MAY: pd.Timestamp("2015-05-08")}), days)
    assert cal.loc[MAY, "S"] == pd.Timestamp("2015-04-27")
    assert not bool(cal.loc[MAY, "apply"])


def test_effective_series_rejects_duplicates() -> None:
    """同じ見直し月の効力発生日が 2 つあれば止める。"""
    eff = pd.DataFrame(
        {"known": [MAY, MAY], "effective": pd.to_datetime(["2015-05-28", "2015-05-29"])}
    )
    with pytest.raises(ValueError):
        ev_mod.effective_series(eff)


def test_proxy_effective_series_falls_back_to_month_end() -> None:
    """診断 (c): 効力発生日の表に無い見直し月は d_t、表にある月は表の値。"""
    days = pd.bdate_range("2009-01-01", "2009-06-30")
    eff = pd.DataFrame(
        {
            "known": [pd.Timestamp("2009-05-31")],
            "effective": [pd.Timestamp("2009-05-27")],
        }
    )
    s = ev_mod.proxy_effective_series(eff, days, end=pd.Timestamp("2009-06-30"))
    assert s.to_dict() == {
        pd.Timestamp("2009-02-28"): pd.Timestamp("2009-02-27"),
        pd.Timestamp("2009-05-31"): pd.Timestamp("2009-05-27"),
    }


def test_window_return_counts_missing() -> None:
    """(start, end] の日次リターンを複利で積み、欠損は 0 として数える。"""
    days = pd.bdate_range("2020-01-01", periods=5)
    s = pd.Series([0.5, 0.1, np.nan, np.nan, -0.1], index=days)
    r, n = ov.window_return(s, days, days[0], days[-1])
    assert r == pytest.approx(1.1 * 0.9 - 1)
    assert n == 2
    r, n = ov.window_return(pd.Series(dtype=float), days, days[0], days[-1])
    assert r == 0.0 and n == 4


def test_hand_computed_event() -> None:
    """確認 (b): 手で計算した 1 件。R′ = 1.08 × 1.0302 × 0.996 / 0.9215 − 1 = 0.2025670…"""
    rtn, ret, bench, events, members, days = _setup()
    cal = _calendar(days)
    before = rtn.copy()
    out, audit = ov.deletion_returns(rtn, ret, bench, events, cal, members, days)
    # 手計算の値
    assert out.at[MAY, "x"] == pytest.approx(0.2025670, abs=1e-7)
    assert out.at[MAY, "x"] == pytest.approx(
        1.08 * 1.0302 * 0.996 / (0.95 * 0.97) - 1, rel=1e-12
    )
    # ほかのセルは変わらず、元の表も書き換えない
    assert ov.changed_cells(out, rtn) == {(MAY, "x")}
    pd.testing.assert_frame_equal(rtn, before)
    row = audit.iloc[0]
    assert row["status"] == ov.APPLIED and not row["excluded"]
    assert row["S"] == pd.Timestamp("2015-05-15")
    assert row["T"] == pd.Timestamp("2015-05-28")
    assert row["d_t"] == pd.Timestamp("2015-05-29")
    assert row["d_prev"] == pd.Timestamp("2015-04-30")
    assert row["r_i"] == pytest.approx(-0.0785)
    assert row["B"] == pytest.approx(0.0302)
    assert row["avoided"] == pytest.approx(0.1087)
    assert row["r_month"] == pytest.approx(0.078155)
    assert row["n_missing"] == 0


@pytest.mark.parametrize(("n_nan", "status"), [(2, ov.APPLIED), (3, ov.EXCL_MISSING)])
def test_exclusion_missing_daily(n_nan: int, status: str) -> None:
    """(S, d_t] の日次リターンの欠損が 2 日までなら当て、3 日なら除外する（表は変えない）。"""
    rtn, ret, bench, events, members, days = _setup()
    for d in ["2015-05-18", "2015-05-21", "2015-05-22"][:n_nan]:
        ret.loc[d, "x"] = np.nan
    out, audit = ov.deletion_returns(
        rtn, ret, bench, events, _calendar(days), members, days
    )
    assert audit.loc[0, "status"] == status
    assert audit.loc[0, "n_missing"] == n_nan
    if status == ov.APPLIED:
        assert ov.changed_cells(out, rtn) == {(MAY, "x")}
    else:
        assert ov.changed_cells(out, rtn) == set()
        assert bool(audit.loc[0, "excluded"])


@pytest.mark.parametrize("monthly", [0.20, np.nan])
def test_exclusion_month_mismatch(monthly: float) -> None:
    """月の日次の積み上げ（0.078）と月次リターンが 5% ポイント超ずれる、または月次が欠損なら除外する。"""
    rtn, ret, bench, events, members, days = _setup()
    rtn.loc[MAY, "x"] = monthly
    out, audit = ov.deletion_returns(
        rtn, ret, bench, events, _calendar(days), members, days
    )
    assert audit.loc[0, "status"] == ov.EXCL_MISMATCH
    assert bool(audit.loc[0, "excluded"])
    assert ov.changed_cells(out, rtn) == set()


def test_untriggered_statuses() -> None:
    """t でまだ構成銘柄、見直し月の日付が無い、S が前月の判断日以前は、当てずに理由を残す（除外には数えない）。"""
    rtn, ret, bench, _, members, days = _setup()
    events = pd.DataFrame({"bid": ["y", "x"], "known": [MAY, JUN]})
    out, audit = ov.deletion_returns(
        rtn, ret, bench, events, _calendar(days), members, days
    )
    assert audit["status"].tolist() == [ov.MEMBER_AT_T, ov.NO_CALENDAR]
    assert not audit["excluded"].any()
    rtn2, ret2, bench2, events2, members2, days2 = _setup()
    early = _calendar(days2, "2015-05-08")
    out2, audit2 = ov.deletion_returns(
        rtn2, ret2, bench2, events2, early, members2, days2
    )
    assert audit2["status"].tolist() == [ov.NOT_AFTER_PREV]
    assert ov.changed_cells(out, rtn) == set() and ov.changed_cells(out2, rtn2) == set()


def test_duplicate_events_rejected() -> None:
    """同じ (銘柄, 月) のイベントが 2 つあれば止める。"""
    rtn, ret, bench, events, members, days = _setup()
    with pytest.raises(ValueError):
        ov.deletion_returns(
            rtn, ret, bench, pd.concat([events, events]), _calendar(days), members, days
        )


def test_additions_returns_new_buys_only() -> None:
    """診断 (b): t で新しく買う採用銘柄だけ、T（= d_t）の翌営業日に買う。R′ = 1.10 / 1.02 − 1。"""
    rtn, ret, _, _, _, days = _setup()
    rtn.loc[JUN, "x"] = 0.10
    ret.loc["2015-06-01", "x"] = 0.02
    ret.loc["2015-06-01", "y"] = 0.05
    weights = pd.DataFrame({"x": [0.0, 0.5], "y": [0.5, 0.5]}, index=[APR, MAY])
    adds = pd.DataFrame({"bid": ["x", "y"], "known": [MAY, MAY]})
    cal = _calendar(days, "2015-05-29")
    out, audit = ov.additions_returns(weights, rtn, ret, adds, cal, days)
    assert out.at[JUN, "x"] == pytest.approx(1.10 / 1.02 - 1)
    assert ov.changed_cells(out, rtn) == {(JUN, "x")}
    assert audit["bid"].tolist() == ["x"]
    assert audit.loc[0, "status"] == ov.APPLIED
    # 効力発生日が判断日でなければ当てない
    out2, audit2 = ov.additions_returns(weights, rtn, ret, adds, _calendar(days), days)
    assert audit2.loc[0, "status"] == ov.NOT_AT_DECISION
    assert ov.changed_cells(out2, rtn) == set()


def test_exits_at_reviews_only_review_months() -> None:
    """診断 (c): 見直し月（2・5・8・11 月）の月末に構成から外れた銘柄だけ。"""
    idx = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31", "2015-04-30"])
    m = pd.DataFrame(
        {
            "a": [True, False, False, False],
            "b": [True, True, False, False],
            "c": [False, True, True, True],
        },
        index=idx,
    )
    ex = ov.exits_at_reviews(m, pd.Timestamp("2015-01-31"), pd.Timestamp("2015-12-31"))
    assert ex.values.tolist() == [["a", pd.Timestamp("2015-02-28")]]


def test_held_events_uses_previous_month_weight() -> None:
    """保有の判定は前月末のウェイト（月末でない日付のインデックスも月末に揃える）。"""
    w = pd.DataFrame(
        {"a": [0.02, 0.0], "b": [0.0, 0.01]},
        index=pd.to_datetime(["2015-04-30", "2015-05-29"]),
    )
    audit = pd.DataFrame(
        {"t": [MAY, MAY], "bid": ["a", "b"], "status": ["applied"] * 2}
    )
    h = ov.held_events(audit, w)
    assert h["bid"].tolist() == ["a"]
    assert h["weight"].tolist() == [0.02]
    assert h["w_t"].tolist() == [0.0]


def _patch_data(monkeypatch: pytest.MonkeyPatch) -> tuple[pd.DataFrame, pd.DataFrame]:
    """データの読み込みを、2008-01〜2009-06 の 6 銘柄の合成データに差し替える。

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest の差し替え。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ウェイト（スコア月 × 銘柄）と月次リターン。
    """
    rng = np.random.default_rng(1)
    months = pd.date_range("2008-01-31", "2009-07-31", freq=pd.offsets.MonthEnd())
    cols = list("abcdef")
    rtn = pd.DataFrame(
        rng.normal(0.01, 0.08, (len(months), 6)), index=months, columns=cols
    )
    score_months = months[:-1]
    w = pd.DataFrame(
        rng.random((len(score_months), 6)), index=score_months, columns=cols
    )
    w = w.where(w > 0.3, 0.0)
    w["a"] = w["a"] + 0.1  # 毎月 1 銘柄以上を持つ
    w = w.div(w.sum(axis=1), axis=0)
    bm = pd.DataFrame(1 / 6, index=score_months, columns=cols)
    mem = pd.DataFrame(True, index=score_months, columns=cols)
    liq = {
        "adv": pd.DataFrame(5e9, index=months, columns=cols),
        "sigma": pd.DataFrame(0.02, index=months, columns=cols),
    }
    fx = pd.Series(70.0, index=months)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": rtn)
    monkeypatch.setattr(data, "benchmark", lambda name="msci_india": bm)
    monkeypatch.setattr(data, "members", lambda: mem)
    monkeypatch.setattr(data, "fx", lambda: fx)
    monkeypatch.setattr(common_eval, "liquidity", lambda: liq)
    return w, rtn


def test_build_monthly_exec_matches_common(monkeypatch: pytest.MonkeyPatch) -> None:
    """元の表を渡すと、共通の build_monthly と完全に一致する（3 つの台帳を含む全列）。"""
    w, rtn = _patch_data(monkeypatch)
    m_common, s_common = common_eval.build_monthly(w)
    m_exec, s_exec = ov.build_monthly_exec(w, rtn.copy())
    pd.testing.assert_frame_equal(m_exec, m_common, check_exact=True)
    assert sorted(s_exec) == ["current", "historical", "reset"]
    for k in s_common:
        pd.testing.assert_frame_equal(s_exec[k].monthly, s_common[k].monthly)


def test_build_monthly_exec_override_changes_port_month_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """保有銘柄の 1 か月のリターンを上書きすると、port はその月だけ変わり、bm と ew は変わらない。"""
    w, rtn = _patch_data(monkeypatch)
    m_common, _ = common_eval.build_monthly(w)
    t = pd.Timestamp("2008-11-30")
    held = w.loc[t - pd.offsets.MonthEnd(1)]
    name = held[held > 0].index[0]
    port_rtn = rtn.copy()
    port_rtn.loc[t, name] = rtn.loc[t, name] - 0.10
    m_exec, _ = ov.build_monthly_exec(w, port_rtn)
    pd.testing.assert_series_equal(m_exec["bm"], m_common["bm"], check_exact=True)
    pd.testing.assert_series_equal(m_exec["ew"], m_common["ew"], check_exact=True)
    d = (m_exec["port"] - m_common["port"]).abs()
    row = t - pd.offsets.MonthEnd(1)
    assert d.loc[row] == pytest.approx(0.10 * held[name])
    # ほかの月は丸めの差だけ（period_returns は対数リターンの累和の差で期間リターンを作るため）
    assert (d.drop(row) < 1e-12).all()


def test_extra_sale_impact_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    """条件 4: 売った額 T、率 σ√(T × AUM / ADV_usd)（上限 10%）、インパクト T × 率。"""
    w, _ = _patch_data(monkeypatch)
    pre = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    t = pd.Timestamp("2008-11-30")
    pre.loc[t, "a"] = 0.02
    sales = pd.DataFrame({"t": [t], "bid": ["a"]})
    aum = 50e6
    out = ov.extra_sale_impact(w, pre, sales, aum)
    rate = 0.02 * np.sqrt(0.02 * aum / (5e9 / 70.0))
    assert out.loc[t] == pytest.approx(0.02 * min(rate, config.IMPACT_CAP))
    assert (out.drop(t) == 0).all()
