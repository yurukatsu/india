"""t029（広い帯の信頼性）の部品のテスト。合成データだけを使う（実データは読まない）。

- 格子の点（出る ≤ 入る の 24 点）と、欠損のある格子の台地、同点の決め方。
- 選択の成績 S が、Y 年 11 月より後のスコア月と 2008 年を使わないこと（README の確認 3・4）。
- 12 月の選択を翌年に当てる予定表と、帯を月ごとに変える経路の組み方（帯一定なら ``hysteresis_portfolio``
  と完全に一致し、切り替えた月から新しい帯が効く）。
- 採用の条件 (a)〜(d) の境界。

実行: ``uv run pytest auto_research/tests/test_t029_band_credibility.py -q``（数秒）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import config, data
from auto_research.common.evaluate import Evaluation
from auto_research.common.portfolio import (
    cs_pct,
    hysteresis_portfolio,
    select_hysteresis,
)
from auto_research.t020_construction_grid.run import plateau
from auto_research.t029_band_credibility.run import (
    BASE,
    ENTERS,
    EXITS,
    POOL,
    WIDE,
    band_schedule,
    constant_schedule,
    csv_gap,
    decide,
    grid_points,
    mean_diff_series,
    pair_row,
    panel_frame,
    path_portfolio,
    pick,
    plateau_nan,
    point_name,
    selection_stat,
    selection_window,
    sub_period_means,
    to_grid,
    weights_gap,
    wf_bands,
)

ME = pd.offsets.MonthEnd()


def _panel(seed: int = 0, keys: tuple[str, ...] = ("a", "b")) -> pd.DataFrame:
    """スコア月 2008-01〜2021-12 × (score, enter, exit) の乱数のパネル。"""
    months = pd.date_range("2008-01-31", "2021-12-31", freq=ME)
    rng = np.random.default_rng(seed)
    cols = [(k, en, ex) for k in keys for en, ex in grid_points()]
    vals = rng.normal(0.005, 0.02, (len(months), len(cols)))
    out = pd.DataFrame(vals, index=months)
    out.columns = pd.MultiIndex.from_tuples(cols, names=["score", "enter", "exit"])
    return out


def test_grid_points_are_24_with_exit_not_above_enter() -> None:
    """格子は出る ≤ 入る の 24 点。無効なのは (0.75, 0.8) だけで、(0.80, 0.80) は入る。"""
    pts = grid_points()
    assert len(pts) == 24 and len(set(pts)) == 24
    assert len(POOL) * len(pts) == 216
    assert (0.75, 0.8) not in pts
    assert (0.8, 0.8) in pts
    assert all(ex <= en for en, ex in pts)
    assert BASE in pts and WIDE in pts
    assert point_name("t014", *WIDE) == "t014_e0.80_x0.5"


def test_plateau_nan_equals_t020_plateau_without_gaps() -> None:
    """欠損が無ければ t020 の台地と同じ。"""
    rng = np.random.default_rng(1)
    table = pd.DataFrame(rng.normal(size=(5, 5)), index=ENTERS, columns=EXITS)
    pd.testing.assert_frame_equal(plateau_nan(table), plateau(table))


def test_plateau_nan_skips_invalid_cells() -> None:
    """無効な点は欠損のまま、隣の平均にも入れない。"""
    table = pd.DataFrame(1.0, index=ENTERS, columns=EXITS)
    table.loc[0.75, 0.8] = np.nan
    table.loc[0.75, 0.7] = 4.0
    flat = plateau_nan(table)
    assert np.isnan(flat.loc[0.75, 0.8])
    # (0.75, 0.7) の隣: 自分 4、下 (0.80, 0.7) 1、左 (0.75, 0.6) 1。右は無効、上は格子の外
    assert flat.loc[0.75, 0.7] == pytest.approx(2.0)
    # (0.80, 0.8) の隣: 自分 1、上は無効、下 1、左 1。右は格子の外
    assert flat.loc[0.80, 0.8] == pytest.approx(1.0)


def test_pick_tie_breaks_on_exit_then_enter() -> None:
    """最大の点を選ぶ。同点は出る閾値が高いほう、次に入る閾値が高いほう。欠損は選ばない。"""
    flat = pd.DataFrame(0.0, index=ENTERS, columns=EXITS)
    flat.loc[0.75, 0.8] = np.nan
    flat.loc[0.80, 0.5] = 2.0
    assert pick(flat) == (0.80, 0.5)
    flat.loc[0.95, 0.4] = 2.0
    flat.loc[0.85, 0.5] = 2.0
    assert pick(flat) == (0.85, 0.5)
    flat.loc[0.90, 0.6] = 2.0
    assert pick(flat) == (0.90, 0.6)
    flat[:] = np.nan
    with pytest.raises(ValueError):
        pick(flat)


def test_to_grid_places_values_and_leaves_invalid_nan() -> None:
    """(入る, 出る) → 値を 5 × 5 に置き、無効な点は欠損。"""
    idx = pd.MultiIndex.from_tuples(grid_points(), names=["enter", "exit"])
    s = pd.Series(np.arange(24, dtype=float), index=idx)
    table = to_grid(s)
    assert table.shape == (5, 5)
    assert np.isnan(table.loc[0.75, 0.8])
    assert table.loc[0.80, 0.5] == s.loc[(0.80, 0.5)]
    assert int(table.notna().sum().sum()) == 24


def test_selection_stat_uses_no_month_after_november_and_no_2008() -> None:
    """Y 年 12 月の S は、2009-01〜Y 年 11 月だけを使う（確認 3・4）。"""
    panel = _panel()
    year = 2015
    s = selection_stat(panel, year)
    # 手で計算: スコアごとの月平均 → スコアの間で平均
    win = panel.loc["2009-01-31":"2015-11-30"]
    manual = win.mean().groupby(level=["enter", "exit"]).mean()
    pd.testing.assert_series_equal(s, manual)
    # 11 月より後と 2008 年を壊しても変わらない
    broken = panel.copy()
    broken.loc[broken.index > pd.Timestamp("2015-11-30")] = 99.0
    broken.loc[broken.index < config.EVAL_START] = -99.0
    pd.testing.assert_series_equal(selection_stat(broken, year), s)
    # 11 月の値を変えると変わる
    moved = panel.copy()
    moved.loc[pd.Timestamp("2015-11-30")] += 1.0
    assert not np.allclose(selection_stat(moved, year), s)
    # 2009-01 の値を変えると変わる（窓の初め）
    moved = panel.copy()
    moved.loc[config.EVAL_START] += 1.0
    assert not np.allclose(selection_stat(moved, year), s)
    assert selection_window(year) == (
        config.EVAL_START,
        pd.Timestamp("2015-11-30"),
    )


def test_wf_bands_have_no_lookahead() -> None:
    """選択は 11 回。Y 年 11 月より後の値をどう変えても、Y 年の選択は変わらない。"""
    panel = _panel(2, keys=("a", "b", "c"))
    bands = wf_bands(panel)
    assert bands["year"].tolist() == list(range(2010, 2021))
    assert bands["n_months"].tolist() == [23 + 12 * i for i in range(11)]
    assert set(map(tuple, bands[["enter", "exit"]].to_numpy())) <= set(grid_points())
    for year in (2010, 2014, 2020):
        cut = pd.Timestamp(f"{year}-11-30")
        rigged = panel.copy()
        # 11 月より後で (0.95, 0.4) だけを極端に良くする
        late = rigged.index > cut
        for k in ("a", "b", "c"):
            rigged.loc[late, (k, 0.95, 0.4)] = 10.0
        got = wf_bands(rigged, (year,)).iloc[0]
        want = bands.set_index("year").loc[year]
        assert (got["enter"], got["exit"]) == (want["enter"], want["exit"])
    # 選んだ点は、台地の高さが最大の点（%/年に直した値）
    flat = plateau_nan(to_grid(selection_stat(panel, 2012)))
    row = bands.set_index("year").loc[2012]
    assert row["plateau"] == pytest.approx(float(flat.max().max()) * 1200)


def test_band_schedule_applies_selection_to_next_year() -> None:
    """Y 年 12 月の選択は Y+1 年 1〜12 月に使い、2010 年までは本来の帯。"""
    months = pd.date_range("2008-01-31", "2021-12-31", freq=ME)
    bands = pd.DataFrame(
        {
            "year": list(range(2010, 2021)),
            "enter": [0.8] * 11,
            "exit": [0.5 if y % 2 else 0.6 for y in range(2010, 2021)],
        }
    )
    sched = band_schedule(bands, months)
    assert (sched.loc[:"2010-12-31", "enter"] == BASE[0]).all()
    assert (sched.loc[:"2010-12-31", "exit"] == BASE[1]).all()
    assert (sched.loc["2011-01-31":"2011-12-31", "exit"] == 0.6).all()  # 2010 年の選択
    assert (sched.loc["2012-01-31":"2012-12-31", "exit"] == 0.5).all()  # 2011 年の選択
    assert (sched.loc["2021-01-31":"2021-12-31", "exit"] == 0.6).all()  # 2020 年の選択
    assert sched.index.equals(months)


def _fake_market(
    monkeypatch: pytest.MonkeyPatch, n_names: int = 300, n_months: int = 30
) -> pd.DataFrame:
    """``data`` の読み込みを合成データに差し替え、持続性のあるスコアを返す。"""
    rng = np.random.default_rng(7)
    months = pd.date_range("2008-01-31", periods=n_months, freq=ME)
    ret_idx = pd.date_range("2008-01-31", periods=n_months + 1, freq=ME)
    names = [f"s{i:03d}" for i in range(n_names)]
    mem = pd.DataFrame(True, index=months, columns=names)
    mem.iloc[5:, :10] = False  # 途中でユニバースから外れる銘柄
    rtn = pd.DataFrame(
        rng.normal(0.01, 0.08, (len(ret_idx), n_names)), index=ret_idx, columns=names
    )
    z = rng.normal(size=n_names)
    rows = []
    for _ in months:
        z = 0.85 * z + np.sqrt(1 - 0.85**2) * rng.normal(size=n_names)
        rows.append(z.copy())
    score = pd.DataFrame(rows, index=months, columns=names)
    cap = pd.DataFrame(1.0, index=months, columns=names)
    monkeypatch.setattr(data, "score_months", lambda start=None: months)
    monkeypatch.setattr(data, "members", lambda: mem)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": rtn)
    monkeypatch.setattr(data, "monthly", lambda field: cap)
    return score


def test_path_portfolio_constant_band_equals_hysteresis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """帯が一定なら、経路の組み方は ``hysteresis_portfolio`` のドリフト版と完全に一致する（確認 5）。"""
    score = _fake_market(monkeypatch)
    months = data.score_months()
    for band in (BASE, WIDE):
        a = path_portfolio(score, constant_schedule(*band, months))
        b = hysteresis_portfolio(score, enter=band[0], exit=band[1], rebalance="drift")
        pd.testing.assert_frame_equal(a, b)
        assert weights_gap(a, b) == 0.0


def test_path_portfolio_switch_applies_new_band_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """帯を切り替えた月から、新しい入る・出る閾値で選ぶ（保有は引き継ぎ、売買は実際に起きる）。"""
    score = _fake_market(monkeypatch)
    months = data.score_months()
    sched = constant_schedule(*BASE, months)
    sched.loc[months[10] : months[19], ["enter", "exit"]] = WIDE  # 広げる
    w = path_portfolio(score, sched)
    pct = cs_pct(score)
    for k in (10, 20):  # 広げた月と、戻した月
        held_prev = w.columns[w.loc[months[k - 1]] > 0]
        en, ex = sched.loc[months[k], "enter"], sched.loc[months[k], "exit"]
        mem = data.members().loc[months[k]]
        expected = select_hysteresis(
            pct.loc[months[k]].dropna(), held_prev, en, ex, config.MIN_HOLDINGS
        )
        expected = expected[mem.reindex(expected).to_numpy()]
        actual = w.columns[w.loc[months[k]] > 0]
        assert set(actual) == set(expected)
    # 広げた月: 出る 0.5〜0.7 の保有を残す。戻した月: その銘柄を売る
    p10, p20 = pct.loc[months[10]], pct.loc[months[20]]
    kept = [
        b for b in w.columns[w.loc[months[9]] > 0] if 0.5 <= p10.get(b, np.nan) < 0.7
    ]
    assert kept and all(w.loc[months[10], b] > 0 for b in kept)
    sold = [
        b for b in w.columns[w.loc[months[19]] > 0] if 0.5 <= p20.get(b, np.nan) < 0.7
    ]
    assert sold and all(w.loc[months[20], b] == 0 for b in sold)
    # 広げると保有が増える
    assert (w.loc[months[15]] > 0).sum() > (w.loc[months[5]] > 0).sum()


def test_decide_boundaries() -> None:
    """採用の条件 (a)〜(d) の境界（6/9、2/3、8/11、0.30、0.75 倍で 8/9）。"""
    part_a = pd.DataFrame(
        {
            "diff_rs": [0.5, 0.4, 0.3, 0.2, 0.1, 0.1, -0.1, -0.2, -0.3],
            "tax_rs_cut": [0.30] * 9,
            "impact_ratio": [0.75] * 8 + [0.9],
        },
        index=[f"k{i}" for i in range(9)],
    )
    subs = pd.Series({"2009_13": 0.1, "2014_17": -0.1, "2018_21": 0.2})
    bands = pd.DataFrame({"exit": [0.6] * 8 + [0.7] * 3})
    dec = decide(part_a, subs, bands)
    assert dec["a_wins"] == 6 and dec["a_ok"]
    assert dec["b_n_pos"] == 2 and dec["b_ok"]
    assert dec["c_n_wide"] == 8 and dec["c_ok"]
    assert dec["d_n_impact_ok"] == 8 and dec["d_ok"]
    assert dec["adopted"]
    # どれか 1 つでも外れれば不採用
    worse = part_a.copy()
    worse.loc["k5", "diff_rs"] = -0.1
    assert not decide(worse, subs, bands)["a_ok"]
    assert not decide(worse, subs, bands)["adopted"]
    neg = part_a.copy()
    neg["diff_rs"] = [0.01] * 6 + [-1.0] * 3
    assert not decide(neg, subs, bands)["a_ok"]  # 6 勝でも平均が負
    assert not decide(part_a, subs.clip(upper=0.05) - 0.06, bands)["b_ok"]
    assert not decide(part_a, subs, pd.DataFrame({"exit": [0.6] * 7 + [0.7] * 4}))[
        "c_ok"
    ]
    low_tax = part_a.assign(tax_rs_cut=0.29)
    assert not decide(low_tax, subs, bands)["d_ok"]
    high_imp = part_a.assign(impact_ratio=[0.75] * 7 + [0.76, 0.9])
    assert not decide(high_imp, subs, bands)["d_ok"]


def _monthly(seed: int, level: float) -> pd.DataFrame:
    """``window_metrics`` が要る列を持つ合成の月次系列（2008-01〜2021-12）。"""
    idx = pd.date_range("2008-01-31", "2021-12-31", freq=ME)
    rng = np.random.default_rng(seed)
    n = len(idx)
    port = rng.normal(0.01 + level, 0.05, n)
    bm = rng.normal(0.01, 0.05, n)
    cols = {
        "port": port,
        "bm": bm,
        "ew": rng.normal(0.01, 0.05, n),
        "gross_excess": port - bm,
        "cost_drag": np.full(n, 0.0003),
        "tax_drag": np.full(n, 0.001 + level / 10),
        "tax_drag_hist": np.full(n, 0.0008),
        "turnover": np.full(n, 0.05 + level),
        "gain_short": rng.normal(0.0, 0.01, n),
        "gain_long": rng.normal(0.0, 0.01, n),
        "liq_tax": np.full(n, 0.02),
        "impact": np.full(n, 0.004 + level),
        "liq_days": np.full(n, 1.0),
        "n_hold": np.full(n, 50.0),
        "max_w": np.full(n, 0.04),
        "max_w_pre": np.full(n, 0.05),
        "active_share": np.full(n, 0.8),
        "bm_out": np.full(n, 0.3),
        "tax_drag_rs": np.full(n, 0.002 + level / 10),
        "liq_tax_rs": np.full(n, 0.02),
    }
    m = pd.DataFrame(cols, index=idx)
    m["at_excess"] = m["gross_excess"] - m["cost_drag"] - m["tax_drag"]
    m["at_excess_hist"] = m["gross_excess"] - m["cost_drag"] - m["tax_drag_hist"]
    m["at_excess_rs"] = m["gross_excess"] - m["cost_drag"] - m["tax_drag_rs"]
    m["net_ret"] = m["port"] - m["cost_drag"] - m["tax_drag"]
    return m


def test_pair_row_and_mean_diff() -> None:
    """Part A の 1 行: 差・サブ期間・税の減り幅・インパクトの比が、月次から直接計算した値と合う。"""
    wide, base = _monthly(1, -0.001), _monthly(2, 0.0)
    row = pair_row(wide, base)
    dev = slice(config.EVAL_START, config.DEV_END)
    d = (wide["at_excess_rs"] - base["at_excess_rs"]).loc[dev]
    assert row["diff_rs"] == pytest.approx(d.mean() * 1200)
    assert row["diff_rs_2018_21"] == pytest.approx(
        d.loc["2018-01-31":"2021-12-31"].mean() * 1200
    )
    assert row["tax_rs_cut"] == pytest.approx(
        (base["tax_drag_rs"] - wide["tax_drag_rs"]).loc[dev].mean() * 1200
    )
    assert row["impact_ratio"] == pytest.approx(
        wide["impact"].loc[dev].mean() / base["impact"].loc[dev].mean()
    )
    assert row["diff_old"] == pytest.approx(
        (wide["at_excess"] - base["at_excess"]).loc[dev].mean() * 1200
    )
    # 9 スコアの差の平均の系列は、スコアごとの差の平均
    wides = {"x": wide, "y": _monthly(3, 0.0)}
    bases = {"x": base, "y": _monthly(4, 0.0)}
    dm = mean_diff_series(wides, bases)
    dx = (wides["x"]["at_excess_rs"] - bases["x"]["at_excess_rs"]).loc[dev]
    dy = (wides["y"]["at_excess_rs"] - bases["y"]["at_excess_rs"]).loc[dev]
    pd.testing.assert_series_equal(dm, (dx + dy) / 2, check_names=False)
    subs = sub_period_means(dm)
    assert list(subs.index) == list(config.SUB_PERIODS)
    assert subs["2009_13"] == pytest.approx(dm.loc[:"2013-12-31"].mean() * 1200)


def test_panel_frame_from_evaluations() -> None:
    """格子の評価から (score, enter, exit) のパネルを作る。"""
    idx = pd.date_range("2008-01-31", periods=3, freq=ME)
    evals = {}
    for k in ("a", "b"):
        for i, (en, ex) in enumerate(grid_points()):
            m = pd.DataFrame(
                {"at_excess_rs": [i, i + 1.0, i + 2.0], "at_excess": [0.0] * 3},
                index=idx,
            )
            evals[point_name(k, en, ex)] = Evaluation(
                name=k, metrics={}, monthly=m, sims={}, weights=pd.DataFrame()
            )
    panel = panel_frame(evals, ("a", "b"))
    assert panel.shape == (3, 48)
    assert panel.columns.names == ["score", "enter", "exit"]
    assert (
        panel[("b", 0.80, 0.5)].tolist()
        == evals["b_e0.80_x0.5"].monthly["at_excess_rs"].tolist()
    )


def test_gaps() -> None:
    """ウェイトの差（持たない銘柄は 0）と、6 桁の CSV との食い違い。"""
    idx = pd.date_range("2020-01-31", periods=2, freq=ME)
    a = pd.DataFrame({"x": [0.5, 0.5], "y": [0.5, 0.5]}, index=idx)
    b = pd.DataFrame({"x": [0.5, 0.5], "y": [0.5, 0.4], "z": [0.0, 0.1]}, index=idx)
    assert weights_gap(a, a) == 0.0
    assert weights_gap(a, b) == pytest.approx(0.1)
    assert weights_gap(a, b.iloc[:1]) == float("inf")
    fresh = pd.Series(
        [0.0123456789, -0.5, 1e-9],
        index=pd.date_range("2020-01-31", periods=3, freq=ME),
    )
    saved = pd.Series([float(f"{v:.6g}") for v in fresh], index=fresh.index)
    assert csv_gap(fresh, saved) < 1e-5
    assert csv_gap(fresh, saved * 1.001) > 1e-5
    assert csv_gap(fresh, saved.where(saved > 0)) == float("inf")


def test_posthoc_decomposition_adds_up() -> None:
    """事後の分解: 選んだ帯の差 + 切り替えの差 = 経路 − t014（暦年ごと、年内の合計 %）。"""
    from auto_research.t029_band_credibility.posthoc import decompose_years

    idx = pd.date_range("2010-01-31", "2012-12-31", freq=ME)
    rng = np.random.default_rng(3)
    path = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    base = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    same = {
        y: pd.Series(rng.normal(0, 0.01, len(idx)), index=idx) for y in (2011, 2012)
    }
    bands = pd.DataFrame(
        {"enter": [0.95, 0.85], "exit": [0.4, 0.6]}, index=[2010, 2011]
    )
    table = decompose_years(path, same, base, bands)
    assert list(table.index) == [2011, 2012, "mean"]
    for y in (2011, 2012):
        sl = slice(f"{y}-01-31", f"{y}-12-31")
        assert table.loc[y, "path"] == pytest.approx(path.loc[sl].sum() * 100)
        assert table.loc[y, "selection"] + table.loc[y, "switching"] == pytest.approx(
            table.loc[y, "path"] - table.loc[y, "t014"]
        )
    assert table.loc[2012, "exit"] == 0.6  # 2011 年 12 月の選択を 2012 年に使う
    assert table.loc["mean", "switching"] == pytest.approx(
        table.loc[[2011, 2012], "switching"].mean()
    )
