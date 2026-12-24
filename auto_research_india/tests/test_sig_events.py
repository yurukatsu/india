"""s06 のイベントのシグナル（:mod:`auto_research_india.common.sig_events`）の時点・窓のテスト。

実データは読まない（小さな合成の暦・イベント表だけ）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_research_india.common import sig_events as se

#: 事前の計画（PLAN_round2.md の s06）の名前・種類・向き
PLAN: dict[str, tuple[str, int]] = {
    "ev:bonus_split": ("flag", -1),
    "ev:bonus_split_small": ("flag", -1),
    "ev:rights": ("flag", -1),
    "ev:demerger": ("flag", -1),
    "ev:buyback": ("flag", -1),
    "ev:issuance": ("flag", -1),
    "ev:prom_cut": ("flag", -1),
    "ev:prom_up": ("flag", 1),
    "ev:govt_sale": ("flag", -1),
    "ev:msci_new": ("flag", -1),
    "ev:msci_up": ("flag", -1),
    "ev:msci_down": ("flag", 1),
    "ev:msci_del_risk": ("flag", -1),
    "ev:results_pead": ("rank", 1),
    "ev:news_up": ("flag", 1),
    "ev:news_down": ("flag", -1),
    "ev:quiet_spike": ("flag", 1),
    "ev:uc_hit": ("flag", -1),
    "ev:lc_hit": ("flag", -1),
    "ev:uc_12m": ("flag", -1),
}


def test_signals_match_plan() -> None:
    """計画の名前・種類・向きをすべてそのまま持ち、追加は探索的と書いた 3 本以下。"""
    for name, (kind, sign) in PLAN.items():
        assert se.SIGNALS[name][:2] == (kind, sign), name
    extra = [k for k in se.SIGNALS if k not in PLAN]
    assert len(extra) <= 3
    assert all(se.SIGNALS[k][2].startswith("（探索的）") for k in extra)
    assert all(k in se.SIGNALS for k in se.NEG_PARTS + se.POS_PARTS)
    assert all(se.SIGNALS[k][1] == -1 for k in se.NEG_PARTS)
    assert all(se.SIGNALS[k][1] == 1 for k in se.POS_PARTS)


def test_load_events_seals_rows_after_last(tmp_path: Path) -> None:
    """封印: 日付の列のどれかが最終スコア月より後（または欠損）の行は読み込んだ直後に落ちる。"""
    df = pd.DataFrame(
        {
            "bid": ["A", "B", "C", "D"],
            "file_date": ["2021-11-01", "2021-12-01", "2021-12-01", ""],
            "public_date": ["2021-12-21", "2022-01-21", "2021-12-31", "2021-01-21"],
        }
    )
    df.to_csv(tmp_path / "x.csv", index=False)
    out = se.load_events(
        "x", ["file_date", "public_date"], tmp_path, pd.Timestamp("2021-12-31")
    )
    assert out["bid"].tolist() == ["A", "C"]
    assert out["public_date"].max() <= pd.Timestamp("2021-12-31")


def test_event_positions_use_next_trading_day() -> None:
    """営業日でない日は次の営業日の終値で分かる。暦の外は −1。"""
    days = pd.bdate_range("2020-05-25", "2020-06-05")
    d = pd.to_datetime(
        ["2020-05-29", "2020-05-30", "2020-05-31", "2020-05-01", "2020-07-01"]
    )
    pos = se.event_positions(d, days)
    assert pos.tolist() == [4, 5, 5, -1, -1]
    assert days[5] == pd.Timestamp("2020-06-01")


def test_day_window_boundaries() -> None:
    """``n`` 営業日以内 = 月末の最終営業日を含む直近 ``n`` 営業日。短い次の月にもかかる。"""
    days = pd.DatetimeIndex(
        pd.to_datetime(
            [
                "2020-01-27",
                "2020-01-28",
                "2020-01-29",
                "2020-01-30",
                "2020-01-31",
                "2020-02-03",
                "2020-02-04",
                "2020-02-05",
            ]
        )
    )
    ev = pd.DataFrame(
        {
            "bid": ["A", "B", "C"],
            "date": pd.to_datetime(["2020-01-31", "2020-01-27", "2020-02-05"]),
        }
    )
    f = se.event_flags(ev, "date", days, 5, "days")
    # A: 1 月の最終日（k=0）と、2 月の最終日（k=3 ≤ 4）
    assert f["A"].tolist() == [True, True]
    # B: 1 月の最終日から 4 営業日前（k=4）は入り、2 月（k=7）は入らない
    assert f["B"].tolist() == [True, False]
    # C: 2 月の最終日のイベントは 2 月だけ（1 月には先に立たない）
    assert f["C"].tolist() == [False, True]
    # 窓を 4 営業日にすると B は 1 月にも入らない（k=4 > 3）
    assert not se.event_flags(ev, "date", days, 4, "days")["B"].any()


def test_month_window_after_last_trading_day() -> None:
    """月の最終営業日より後（週末）の日付は、その月ではなく翌月から立つ。``k`` か月で消える。"""
    days = pd.bdate_range("2020-05-01", "2020-08-31")
    ev = pd.DataFrame(
        {
            "bid": ["A", "B"],
            # 2020-05-29 は金曜（5 月の最終営業日）、05-30 は土曜
            "date": pd.to_datetime(["2020-05-29", "2020-05-30"]),
        }
    )
    f1 = se.event_flags(ev, "date", days, 1, "months")
    assert f1["A"].tolist() == [True, False, False, False]
    assert f1["B"].tolist() == [False, True, False, False]
    f3 = se.event_flags(ev, "date", days, 3, "months")
    assert f3["A"].tolist() == [True, True, True, False]
    assert f3["B"].tolist() == [False, True, True, True]


def _reference_flags(
    events: pd.DataFrame, days: pd.DatetimeIndex, n: int, unit: str
) -> pd.DataFrame:
    """総当たりの参照実装（月末の最終営業日 ``P_t`` とイベントの営業日 ``p`` から直接判定）。"""
    me = days.to_period("M").to_timestamp(how="end").normalize()
    months = pd.DatetimeIndex(sorted(set(me)))
    last_pos = np.array([np.flatnonzero(me == m).max() for m in months])
    out = pd.DataFrame(False, index=months, columns=sorted(set(events["bid"])))
    for b, d in zip(events["bid"], events["date"], strict=True):
        cand = np.flatnonzero(days >= d)
        if d < days[0] or len(cand) == 0:
            continue
        p = cand[0]
        for i, m in enumerate(months):
            pt = last_pos[i]
            if unit == "days":
                hit = 0 <= pt - p <= n - 1
            else:
                prev = last_pos[i - n] if i - n >= 0 else -1
                hit = (p <= pt) and (p > prev)
            if hit:
                out.loc[m, b] = True
    return out


@pytest.mark.parametrize(
    ("n", "unit"), [(20, "days"), (60, "days"), (1, "months"), (3, "months")]
)
def test_flags_match_bruteforce_and_never_lead(n: int, unit: str) -> None:
    """ランダムなイベント（週末・祝日の日付を含む）で総当たりと一致し、イベントより前の月には立たない。"""
    rng = np.random.default_rng(n)
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    days = days.delete(rng.choice(len(days), 25, replace=False))  # 祝日の代わり
    cal = pd.date_range("2018-12-01", "2021-01-15")
    ev = pd.DataFrame(
        {
            "bid": rng.choice(list("ABCDEFG"), 60),
            "date": pd.DatetimeIndex(rng.choice(cal, 60)),
        }
    )
    got = se.event_flags(ev, "date", days, n, unit)
    ref = _reference_flags(ev, days, n, unit)
    got = got.reindex(index=ref.index, columns=ref.columns).fillna(False)
    pd.testing.assert_frame_equal(
        got.astype(bool), ref, check_freq=False, check_names=False
    )
    # 先読みが無い: 立った (月, 銘柄) には、その月の最終営業日以前のイベントが必ずある
    last = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    for m, row in got.iterrows():
        for b in row.index[row.to_numpy()]:
            ld = last[m.to_period("M")]
            assert (ev.loc[ev["bid"] == b, "date"] <= ld).any()


def test_min_count_over_twelve_months() -> None:
    """12 か月の窓で 3 件以上（``ev:uc_12m`` の形）: 3 件目の月から立ち、最初の件が窓を出ると消える。"""
    days = pd.bdate_range("2020-01-01", "2021-03-31")
    ev = pd.DataFrame(
        {
            "bid": ["A"] * 3,
            "date": pd.to_datetime(["2020-01-15", "2020-05-15", "2020-12-15"]),
        }
    )
    f = se.event_flags(ev, "date", days, 12, "months", min_count=3)["A"]
    assert not f.loc[:"2020-11-30"].any()
    assert f.loc["2020-12-31"]
    # 2020-01 の件は 2020-12 まで（12 か月）なので、2021-01 からは 2 件
    assert not f.loc["2021-01-31":].any()


def test_window_panel_values_and_missing() -> None:
    """値の和は欠損を飛ばし、すべて欠損なら NaN。"""
    m = pd.DatetimeIndex(pd.to_datetime(["2020-01-31", "2020-02-29"]))
    p = se.window_panel(
        np.array(["A", "A", "B"]),
        np.array([0, 0, 0]),
        np.array([2, 1, 2]),
        m,
        values=np.array([0.1, np.nan, np.nan]),
    )
    assert p["A"].tolist() == [0.1, 0.1]
    assert p["B"].isna().all()


def test_results_pead_market_adjusted_sum() -> None:
    """決算期の大商いの日の ``ret − mkt`` の 3 か月の和。イベントの無い銘柄は欠損、窓を出たら消える。"""
    days = pd.bdate_range("2020-01-01", "2020-05-31")
    ret = pd.DataFrame(0.0, index=days, columns=["A", "B", "C"])
    mkt = pd.Series(0.0, index=days)
    ret.loc["2020-01-15", "A"] = 0.05
    mkt.loc["2020-01-15"] = 0.01
    ret.loc["2020-02-20", "A"] = 0.02
    ret.loc["2020-03-02", "C"] = np.nan
    sp = pd.DataFrame(
        {
            "bid": ["A", "A", "C"],
            "date": pd.to_datetime(["2020-01-15", "2020-02-20", "2020-03-02"]),
        }
    )
    out = se.results_pead_panel(sp, ret, mkt, days, n_months=3)
    np.testing.assert_allclose(
        out["A"].to_numpy(), [0.04, 0.06, 0.06, 0.02, np.nan], equal_nan=True
    )
    assert "B" not in out.columns
    assert out["C"].isna().all()


def test_del_risk_only_pre_review_months_and_members() -> None:
    """見直しの前月だけ、構成銘柄の中の下位 10% に立つ（構成外・時価総額の欠損は数えない）。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-04-30"])
    cols = [f"S{i:02d}" for i in range(25)]
    cap = pd.DataFrame([np.arange(1.0, 26.0)] * 3, index=idx, columns=cols)
    mem = pd.DataFrame(True, index=idx, columns=cols)
    mem[["S00", "S01", "S02", "S03", "S04"]] = False  # 最も小さい 5 銘柄は構成外
    cap.loc["2020-04-30", "S05"] = np.nan
    f = se.del_risk_flags(cap, mem)
    assert f.loc["2020-01-31"][lambda s: s].index.tolist() == ["S05", "S06"]
    assert not f.loc["2020-02-29"].any()
    # 4 月: S05 の時価総額が欠損 → 残り 19 銘柄の下位 10%（1 銘柄）
    assert f.loc["2020-04-30"][lambda s: s].index.tolist() == ["S06"]


def test_union_flags_aligns() -> None:
    """インデックス・列の違うフラグをそろえて和集合にする。"""
    i1 = pd.to_datetime(["2020-01-31"])
    i2 = pd.to_datetime(["2020-01-31", "2020-02-29"])
    a = pd.DataFrame({"A": [True]}, index=i1)
    b = pd.DataFrame({"A": [False, True], "B": [True, False]}, index=i2)
    u = se.union_flags([a, b])
    assert u.loc["2020-01-31"].tolist() == [True, True]
    assert u.loc["2020-02-29"].tolist() == [True, False]
