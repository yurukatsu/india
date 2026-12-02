"""alphaeval.event のテスト（合成データ）。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaeval.event import (
    DEFAULT_PANEL_DIR,
    abnormal_returns,
    align_to_trading_day,
    bh_adjust,
    caar_path,
    calendar_time_alpha,
    car_by_event,
    car_summary,
    event_sigma,
    event_window,
    holding_matrix,
    load_daily_panel,
    market_event_test,
    market_model_window,
    matched_benchmark,
    membership_events,
    monthly_to_daily,
    newey_west_t,
    ols_newey_west,
    resolve_panel_dir,
    rolling_beta,
    subset_masks,
    unclipped_returns,
)


@pytest.fixture
def panel() -> dict[str, pd.DataFrame | pd.Series]:
    """3 年 × 40 銘柄の合成パネル（サイズ 2 区分 × セクター 2 つ、全銘柄が構成）。"""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2016-01-01", "2018-12-31")
    bids = [f"S{i:02d}" for i in range(40)]
    mkt = pd.Series(rng.normal(0.0003, 0.01, len(days)), index=days)
    beta = np.linspace(0.5, 1.5, 40)
    ret = pd.DataFrame(
        mkt.to_numpy()[:, None] * beta[None, :] + rng.normal(0, 0.015, (len(days), 40)),
        index=days,
        columns=bids,
    )
    size = pd.DataFrame(
        np.tile(np.repeat([1.0, 3.0], 20), (len(days), 1)), index=days, columns=bids
    )
    sector = pd.DataFrame(
        np.tile(np.tile([10.0, 40.0], 20), (len(days), 1)), index=days, columns=bids
    )
    member = pd.DataFrame(True, index=days, columns=bids)
    return {
        "days": days,
        "mkt": mkt,
        "ret": ret,
        "size": size,
        "sector": sector,
        "member": member,
        "beta": pd.Series(beta, index=bids),
    }


def test_newey_west_and_ols() -> None:
    x = np.array([1.0, 2.0, 3.0] * 10)
    assert newey_west_t(x, lags=0) == pytest.approx(13.42, abs=0.01)
    assert np.isnan(newey_west_t(np.array([1.0, 2.0])))
    rng = np.random.default_rng(1)
    xx = pd.Series(rng.normal(size=2000), name="m")
    yy = 0.5 + 1.2 * xx + rng.normal(scale=0.5, size=2000)
    reg = ols_newey_west(yy, xx, lags=3)
    assert reg.loc["m", "coef"] == pytest.approx(1.2, abs=0.05)
    assert reg.loc["const", "coef"] == pytest.approx(0.5, abs=0.05)


def test_bh_adjust_series_and_nan() -> None:
    p = pd.Series([0.001, 0.2, np.nan, 0.03], index=list("abcd"))
    q = bh_adjust(p)
    assert isinstance(q, pd.Series)
    assert np.isnan(q["c"])
    assert q["a"] == pytest.approx(0.003)
    assert q["d"] == pytest.approx(0.045)
    assert q["b"] == pytest.approx(0.2)


def test_subset_masks() -> None:
    d = pd.to_datetime(["2017-12-29", "2018-01-02", "2020-06-01"])
    m = subset_masks(d)
    assert m["IS"].tolist() == [True, False, False]
    assert m["ex2020"].tolist() == [True, True, False]
    with pytest.raises(ValueError):
        subset_masks(d, ["foo"])


def test_monthly_to_daily_and_membership_events() -> None:
    me = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    m = pd.DataFrame(
        {"A": [np.nan, 1.0, 1.0, np.nan], "B": [1.0, np.nan, 1.0, 1.0]}, index=me
    )
    days = pd.bdate_range("2020-02-01", "2020-05-31")
    d = monthly_to_daily(m, days)
    assert d.loc["2020-03-02", "A"] == 1.0 and np.isnan(d.loc["2020-02-03", "A"])
    assert d.loc["2020-05-04", "A"] != d.loc["2020-05-04", "A"]  # 除外後は NaN
    assert monthly_to_daily(m, days, "ffill").loc["2020-05-04", "A"] == 1.0
    ev = membership_events(m, days)
    got = {
        (r.bid, r.kind, r.known.strftime("%m"), r.date.strftime("%m-%d"))
        for r in ev.itertuples()
    }
    assert got == {
        ("A", "entry", "02", "03-02"),
        ("A", "exit", "04", "05-01"),
        ("B", "exit", "02", "03-02"),
        ("B", "entry", "03", "04-01"),
    }


def test_unclipped_returns_keeps_large_moves() -> None:
    idx = pd.bdate_range("2020-01-01", periods=4)
    c = pd.DataFrame({"A": [100.0, np.nan, 300.0, 0.0]}, index=idx)
    r = unclipped_returns(c)
    assert r["A"].iloc[1] == 0.0  # 前方補完
    assert r["A"].iloc[2] == pytest.approx(2.0)


def test_matched_benchmark_excludes_self_and_falls_back(panel: dict) -> None:
    ret = panel["ret"]
    bench, level = matched_benchmark(
        ret,
        panel["size"],
        panel["sector"],
        panel["member"],
        min_names=5,
        return_level=True,
    )
    # 手計算: S00 は (size 1, sector 10) = S00, S02, ..., S18 の 10 銘柄
    cell = [f"S{i:02d}" for i in range(0, 20, 2)]
    expect = ret[[c for c in cell if c != "S00"]].mean(axis=1)
    np.testing.assert_allclose(bench["S00"], expect)
    assert (level == 3).all().all()
    # min_names を上げるとサイズのみへ、さらに上げると全体へ落ちる
    b2, l2 = matched_benchmark(
        ret,
        panel["size"],
        panel["sector"],
        panel["member"],
        min_names=15,
        return_level=True,
    )
    np.testing.assert_allclose(b2["S00"], ret.iloc[:, 1:20].mean(axis=1))
    assert (l2 == 2).all().all()
    b1, l1 = matched_benchmark(
        ret,
        panel["size"],
        panel["sector"],
        panel["member"],
        min_names=30,
        return_level=True,
    )
    np.testing.assert_allclose(b1["S00"], ret.iloc[:, 1:].mean(axis=1))
    assert (l1 == 1).all().all()


def test_matched_benchmark_nonmember_gets_cell_without_contributing(
    panel: dict,
) -> None:
    ret = panel["ret"]
    member = panel["member"].copy()
    member["S00"] = False
    bench = matched_benchmark(ret, panel["size"], panel["sector"], member)
    other = matched_benchmark(ret, panel["size"], panel["sector"], panel["member"])
    cell = [f"S{i:02d}" for i in range(2, 20, 2)]
    np.testing.assert_allclose(bench["S00"], ret[cell].mean(axis=1))
    # S02 の基準から S00 が抜ける
    np.testing.assert_allclose(
        bench["S02"], ret[[c for c in cell if c != "S02"]].mean(axis=1)
    )
    assert not np.allclose(bench["S02"], other["S02"])


def test_rolling_beta_and_market_model(panel: dict) -> None:
    ret, mkt = panel["ret"], panel["mkt"]
    _, b = rolling_beta(ret, mkt, window=250, gap=5, min_obs=200)
    assert b.iloc[:204].isna().all().all()
    est = b.iloc[-1]
    assert np.corrcoef(est, panel["beta"])[0, 1] > 0.9
    ar = abnormal_returns(ret, "market_model", market=mkt, beta_window=250, beta_gap=5)
    assert ar.iloc[-200:].std().mean() < (ret.sub(mkt, axis=0)).iloc[-200:].std().mean()
    # 当日の値は当日の係数に入らない
    r2 = ret.copy()
    r2.iloc[-1] += 1.0
    _, b2 = rolling_beta(r2, mkt, window=250, gap=1, min_obs=200)
    _, b1 = rolling_beta(ret, mkt, window=250, gap=1, min_obs=200)
    pd.testing.assert_series_equal(b2.iloc[-1], b1.iloc[-1])
    with pytest.raises(ValueError):
        rolling_beta(ret, mkt, gap=0)


def test_abnormal_returns_market_and_matched(panel: dict) -> None:
    ret, mkt = panel["ret"], panel["mkt"]
    ar = abnormal_returns(ret, "market", market=mkt)
    np.testing.assert_allclose(ar["S05"], ret["S05"] - mkt)
    bench = matched_benchmark(ret, panel["size"], panel["sector"], panel["member"])
    ar2 = abnormal_returns(ret, "matched", matched=bench)
    np.testing.assert_allclose(ar2["S05"], ret["S05"] - bench["S05"])
    with pytest.raises(ValueError):
        abnormal_returns(ret, "matched")


def test_align_to_trading_day() -> None:
    td = pd.to_datetime(["2020-01-03", "2020-01-06", "2020-01-07"])
    d = pd.to_datetime(["2020-01-04", "2020-01-06", "2020-01-08", "2020-01-01"])
    assert align_to_trading_day(d, td).strftime("%d").tolist()[:2] == ["06", "06"]
    nxt = align_to_trading_day(d, td)
    assert pd.isna(nxt[2]) and nxt[3] == td[0]
    assert align_to_trading_day(d, td, strict=True)[1] == td[2]
    prv = align_to_trading_day(d, td, "prev")
    assert prv[0] == td[0] and prv[2] == td[2] and pd.isna(prv[3])
    assert align_to_trading_day(["2020-01-06"], td, "prev", strict=True)[0] == td[0]


def test_event_window_gather_and_edges(panel: dict) -> None:
    ret = panel["ret"]
    days = panel["days"]
    ev = pd.DataFrame(
        {
            "bid": ["S01", "S02", "ZZZ", "S03"],
            "date": [
                days[10],
                days[1],
                days[10],
                pd.Timestamp("2016-01-02"),
            ],  # 土曜 → 翌営業日
        },
        index=[7, 8, 9, 10],
    )
    w = event_window(ret, ev, pre=3, post=2)
    assert list(w.columns) == [-3, -2, -1, 0, 1, 2]
    assert list(w.index) == [7, 8, 9, 10]
    np.testing.assert_allclose(w.loc[7].to_numpy(), ret["S01"].iloc[7:13].to_numpy())
    assert w.loc[8, -3] != w.loc[8, -3] and w.loc[8, -1] == ret["S02"].iloc[0]
    assert w.loc[9].isna().all()
    assert w.loc[10, 0] == ret["S03"].iloc[days.get_loc(pd.Timestamp("2016-01-04"))]
    assert w.attrs["day0"].loc[10] == pd.Timestamp("2016-01-04")
    ws = event_window(ret, ev.loc[[7]], pre=0, post=0, strict=True)
    assert ws.iloc[0, 0] == ret["S01"].iloc[11]


def test_market_model_window_recovers_beta(panel: dict) -> None:
    ret, mkt, days = panel["ret"], panel["mkt"], panel["days"]
    ev = pd.DataFrame({"bid": ["S00", "S39"], "date": [days[400], days[500]]})
    w = market_model_window(ret, mkt, ev, pre=5, post=10)
    assert list(w.columns) == list(range(-5, 11))
    # 推定窓 (-250, -21) の OLS と一致する
    for k, (b, p0) in enumerate([("S00", 400), ("S39", 500)]):
        sl = slice(p0 - 250, p0 - 20)
        slope, icpt = np.polyfit(mkt.iloc[sl], ret[b].iloc[sl], 1)
        assert w.attrs["beta"].iloc[k] == pytest.approx(slope)
        assert w.attrs["alpha"].iloc[k] == pytest.approx(icpt)
        np.testing.assert_allclose(
            w.iloc[k].to_numpy(),
            (ret[b] - slope * mkt).iloc[p0 - 5 : p0 + 11].to_numpy(),
        )
    assert (w.attrs["sigma"] > 0.01).all()
    # 推定窓が足りないイベントは NaN
    w2 = market_model_window(
        ret, mkt, pd.DataFrame({"bid": ["S00"], "date": [days[50]]}), 5, 5
    )
    assert w2.isna().all().all()


def test_car_summary_detects_planted_effect(panel: dict) -> None:
    rng = np.random.default_rng(3)
    ret, mkt, days = panel["ret"].copy(), panel["mkt"], panel["days"]
    n_ev = 120
    pos = rng.integers(260, len(days) - 30, n_ev)
    bids = rng.choice(ret.columns, n_ev)
    ev = pd.DataFrame({"bid": bids, "date": days[pos]})
    ev = ev.drop_duplicates(["bid", "date"]).reset_index(drop=True)
    for r in ev.itertuples():  # 0 日目に +3%、1..5 日目に 0
        ret.loc[r.date, r.bid] += 0.03
    ar = abnormal_returns(ret, "market", market=mkt)
    w = event_window(ar, ev, pre=5, post=20)
    sig = event_sigma(ar, ev)
    s = car_summary(w, ev, windows=[(-5, -1), (0, 0), (1, 5)], sigma=sig)
    assert s.loc[("all", "(0,0)"), "mean"] == pytest.approx(0.03, abs=0.006)
    assert s.loc[("all", "(0,0)"), "t_c"] > 5
    assert s.loc[("all", "(0,0)"), "bmp_t"] > 5
    assert abs(s.loc[("all", "(1,5)"), "t_c"]) < 3
    assert s.loc[("all", "(0,0)"), "n_events"] == len(ev)
    assert s.loc[("IS", "(0,0)"), "n_events"] + s.loc[
        ("OOS", "(0,0)"), "n_events"
    ] == len(ev)
    # 同じ日のイベントは 1 クラスタ
    ev2 = pd.concat(
        [ev.assign(bid=b) for b in ["S00", "S01", "S02"]], ignore_index=True
    )
    w2 = event_window(ar, ev2, 0, 0)
    s2 = car_summary(w2, ev2, windows=[(0, 0)], subsets=["all"])
    assert s2.loc[("all", "(0,0)"), "n_clusters"] == ev["date"].nunique()
    assert s2.loc[("all", "(0,0)"), "n_events"] == 3 * len(ev)
    # グループ別
    ev["grp"] = np.where(np.arange(len(ev)) % 2 == 0, "a", "b")
    s3 = car_summary(w, ev, windows=[(0, 0)], by="grp", subsets=["all"])
    assert set(s3.index.get_level_values("group")) == {"a", "b"}


def test_car_by_event_min_frac_and_uncovered() -> None:
    w = pd.DataFrame([[0.01, np.nan, np.nan, np.nan]], columns=[0, 1, 2, 3])
    c = car_by_event(w, [(0, 3), (0, 1), (0, 5)], min_frac=0.5)
    assert np.isnan(c.iloc[0, 0])  # 1/4 < 0.5
    assert c.iloc[0, 1] == pytest.approx(0.01)
    assert np.isnan(c.iloc[0, 2])  # 窓が区間を覆っていない


def test_caar_path() -> None:
    w = pd.DataFrame([[0.0, 0.01, 0.01], [0.0, 0.03, -0.01]], columns=[-1, 0, 1])
    w.attrs["day0"] = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"]))
    p = caar_path(w, start=0)
    assert p.index.tolist() == [0, 1]
    assert p["caar"].tolist() == pytest.approx([0.02, 0.02])
    assert p["n_clusters"].iloc[0] == 2
    assert (p["lo"] <= p["caar"]).all()


def test_holding_matrix_and_calendar_time(panel: dict) -> None:
    ret, mkt, days = panel["ret"].copy(), panel["mkt"], panel["days"]
    idx = days
    ev = pd.DataFrame({"bid": ["S00", "S00"], "date": [idx[10], idx[12]]})
    h = holding_matrix(ev, idx, ret.columns, (1, 3))
    assert h["S00"].iloc[10:17].tolist() == [0, 1, 1, 2, 1, 1, 0]
    hs = holding_matrix(ev, idx, ret.columns, (1, 3), weighting="stock")
    assert hs["S00"].max() == 1
    # 保有期間に毎日 +0.5% を植える
    rng = np.random.default_rng(5)
    pos = np.sort(rng.choice(np.arange(5, len(days) - 25), 200, replace=False))
    ev = pd.DataFrame({"bid": rng.choice(ret.columns, 200), "date": days[pos]})
    hold = holding_matrix(ev, idx, ret.columns, (1, 20)) > 0
    ret = ret + hold * 0.005
    bench = matched_benchmark(ret, panel["size"], panel["sector"], panel["member"])
    res = calendar_time_alpha(ev, ret, mkt, hold=(1, 20), matched=bench, min_names=1)
    assert res.summary.loc["all", "mkt_ar"] == pytest.approx(0.005, abs=0.002)
    assert res.summary.loc["all", "mkt_ar_t"] > 5
    assert res.summary.loc["all", "matched_ar_t"] > 5
    assert res.summary.loc["all", "beta"] == pytest.approx(1.0, abs=0.2)
    assert {"port", "market", "mkt_ar", "matched_ar", "n_names"} <= set(
        res.daily.columns
    )


def test_market_event_test_planted_and_null() -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2008-01-01", "2024-12-31")
    s = pd.Series(rng.normal(0.0004, 0.012, len(idx)), index=idx)
    ev = idx[50::200][:20]
    s_eff = s.copy()
    s_eff.loc[ev] += 0.02
    res = market_event_test(s_eff, ev, window=(0, 0), n_perm=2000)
    assert res.summary.loc["all", "n_events"] == 20
    assert res.summary.loc["all", "p_perm"] < 0.01
    assert res.summary.loc["all", "excess"] == pytest.approx(0.02, abs=0.008)
    assert len(res.null) == 2000
    assert set(res.events.columns) >= {"date", "day0", "value", "overlap"}
    res0 = market_event_test(s, ev, window=(-1, 1), n_perm=2000, same_month=True)
    assert res0.summary.loc["all", "p_perm"] > 0.01
    # 窓リターンは区間の和
    e0 = res0.events.iloc[0]
    p0 = idx.get_loc(e0["day0"])
    assert e0["value"] == pytest.approx(s.iloc[p0 - 1 : p0 + 2].sum())
    # 複利
    rc = market_event_test(
        s, ev[:3], window=(0, 2), n_perm=99, compound=True, subsets=["all"]
    )
    p1 = idx.get_loc(rc.events["day0"].iloc[0])
    assert rc.events["value"].iloc[0] == pytest.approx(
        np.prod(1 + s.iloc[p1 : p1 + 3]) - 1
    )


def _write_tiny_panel(d: Path, close_scale: float) -> None:
    """``build_market_panel`` と同じ名前の pickle を 2 銘柄 × 3 か月分だけ書く。"""
    d.mkdir(parents=True)
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    me = pd.to_datetime(["2019-12-31", "2020-01-31", "2020-02-29", "2020-03-31"])
    bids = ["A", "B"]
    close = pd.DataFrame(
        close_scale * (1 + np.arange(len(days)))[:, None] * np.ones((1, 2)),
        index=days,
        columns=bids,
    )
    close.iloc[10, 0] = close.iloc[9, 0] * 3  # クリップ（±50%）を超える動き
    ret = close.pct_change().clip(-0.5, 0.5)
    ret.astype("float32").to_pickle(d / "daily_ret.pkl")
    close.astype("float32").to_pickle(d / "daily_close.pkl")
    (close * 0 + 0.01).astype("float32").to_pickle(d / "daily_turnover.pkl")
    pd.DataFrame({"cw_imi": ret.mean(axis=1)}).to_pickle(d / "daily_index.pkl")
    cap = pd.DataFrame({"A": [1.0, 1.0, np.nan, 1.0], "B": [2.0] * 4}, index=me)
    cap.to_pickle(d / "monthly_cap.pkl")
    pd.DataFrame({"A": [1.0] * 4, "B": [3.0] * 4}, index=me).to_pickle(
        d / "monthly_size.pkl"
    )
    pd.DataFrame({"A": [10.0] * 4, "B": [40.0] * 4}, index=me).to_pickle(
        d / "monthly_sector.pkl"
    )
    (cap * 0.01).to_pickle(d / "monthly_drtn.pkl")


def test_load_daily_panel_defaults_to_new_price_panel(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write_tiny_panel(root / DEFAULT_PANEL_DIR, close_scale=1.0)
    _write_tiny_panel(root / "market_panel", close_scale=100.0)
    assert DEFAULT_PANEL_DIR == "market_panel_px"
    assert resolve_panel_dir(root) == root / "market_panel_px"
    p = load_daily_panel(root, extra_fields=("turnover",), monthly_fields=("drtn",))
    assert p.panel_dir == root / "market_panel_px"
    assert p.ret.dtypes.eq("float64").all()
    assert set(p.monthly) == {"cap", "size", "sector", "drtn"}
    assert "turnover" in p.extra
    # 月末 2 月に A が非構成 → 3 月の営業日は member=False、size は前後で埋まる
    mar = p.days[p.days.month == 3]
    assert not p.member.loc[mar, "A"].any()
    assert p.member.loc[mar, "B"].all()
    assert (p.size.loc[mar, "A"] == 1.0).all()
    # ret はクリップ、ret_raw はクリップなし
    assert p.ret.iloc[10, 0] == pytest.approx(0.5)
    assert p.ret_raw.iloc[10, 0] == pytest.approx(2.0)
    # 旧パネルは明示したときだけ（相対名でも絶対パスでも）
    old = load_daily_panel(root, panel_dir="market_panel", raw=False)
    assert old.panel_dir == root / "market_panel"
    assert old.ret_raw is None
    old2 = load_daily_panel("nowhere", panel_dir=root / "market_panel", raw=False)
    assert old2.panel_dir == root / "market_panel"
    with pytest.raises(FileNotFoundError):
        load_daily_panel(tmp_path / "empty")


def test_caar_path_and_car_summary_accept_row_subset() -> None:
    """``event_window`` の行を抽出しても ``attrs['day0']`` をラベルで引き直して動く。"""
    from alphaeval.event import caar_path, car_summary

    w = pd.DataFrame(
        [[0.0, 0.01], [0.0, 0.03], [0.0, -0.02]], index=[5, 6, 7], columns=[0, 1]
    )
    w.attrs["day0"] = pd.Series(
        pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]), index=[5, 6, 7]
    )
    sub = w.loc[[6, 7]]
    assert caar_path(sub)["caar"].round(3).tolist() == [0.0, 0.005]
    ev = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])},
        index=[5, 6, 7],
    )
    out = car_summary(sub, ev, windows=[(1, 1)], subsets=["all"])
    assert int(out["n_events"].iloc[0]) == 2


def test_market_event_test_drops_far_events() -> None:
    """系列の始まりより前のイベントは 0 日目にずらさず除く。"""
    import warnings

    from alphaeval.event import market_event_test

    idx = pd.bdate_range("2010-01-01", periods=300)
    s = pd.Series(np.random.default_rng(1).normal(0, 0.01, 300), index=idx)
    ev = pd.to_datetime(["2009-06-01", "2010-03-01", "2010-07-01"])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = market_event_test(s, ev, n_perm=99, subsets=["all"])
    assert any("dropped" in str(r.message) for r in rec)
    assert int(res.summary.loc["all", "n_events"]) == 2
