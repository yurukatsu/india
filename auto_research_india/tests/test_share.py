"""共有資料の数字を作る部品（``share/build.py``）のテスト（小さな合成データだけ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research_india.bax_export import eval_elements
from auto_research_india.share import bax, build, peers, year_review
from auto_research_india.share.figures import (
    COLORS,
    SIGNAL_LABELS,
    cumulative_excess,
    spread,
)


def test_window_is_the_bax_simulation_period() -> None:
    """スコア月 2012-12〜2026-06（リターン月 2013-01〜2026-07）の 163 か月で、期間別の区切りと隙間なく一致する。"""
    i = pd.date_range("2012-01-31", "2026-12-31", freq="M")
    x = build.window(pd.Series(range(len(i)), index=i))
    assert x.index[0] == pd.Timestamp("2012-12-31")
    assert x.index[-1] == pd.Timestamp("2026-06-30")
    assert len(x) == 163
    parts = [x.loc[a:b] for a, b in build.SUB_PERIODS.values()]
    pd.testing.assert_series_equal(pd.concat(parts), x, check_freq=False)


def test_row_rank_corr_uses_names_in_both() -> None:
    """片方に値の無い銘柄を除いてから順位を付ける。"""
    a = pd.DataFrame([[1.0, 2.0, 3.0, 9.0]])
    b = pd.DataFrame([[10.0, 20.0, 30.0, np.nan]])
    assert build.row_rank_corr(a, b).iloc[0] == pytest.approx(1.0)


def test_quantile_excess_is_relative_to_base_and_annualised() -> None:
    """分位の超過は、渡した相手（EW・BM）との差の月平均 × 12（%）。"""
    f = pd.DataFrame(
        {f"q{k}": [0.01 * k, 0.01 * k + 0.001] for k in range(1, 6)}
        | {"ew": [0.03, 0.031]}
    )
    vs_ew = build.quantile_excess(f, f["ew"])["excess"]
    assert vs_ew.tolist() == pytest.approx([-24.0, -12.0, 0.0, 12.0, 24.0])
    bm = f["ew"] - pd.Series([0.001, 0.003])  # 対 BM は、どの分位も同じだけずれる
    assert (build.quantile_excess(f, bm)["excess"] - vs_ew).tolist() == pytest.approx(
        [2.4] * 5
    )


def test_base_levels_reports_the_gap_between_ew_and_bm() -> None:
    """EW − BM の行は、2 つの水準の差に等しい。"""
    ew = pd.Series([0.02, 0.01, 0.03, 0.00])
    bm = pd.Series([0.01, 0.01, 0.01, 0.01])
    got = build.base_levels(ew, bm)["ann"]
    assert got["ew_bm"] == pytest.approx(got["ew"] - got["bm"])


def test_monthly_counts_only_members_and_keeps_zero_months() -> None:
    """構成銘柄だけを数え、点灯の無い月は 0 のまま残す。連続値は値のある銘柄を数える。"""
    i = pd.date_range("2013-01-31", periods=2, freq="M")
    mem = pd.DataFrame([[True, True, False], [True, True, True]], index=i)
    flag = pd.DataFrame([[True, False, True], [False, False, False]], index=i)
    score = pd.DataFrame([[0.0, np.nan, 1.0], [0.5, 0.1, 0.2]], index=i)
    got = build.monthly_counts({"flag": flag, "score": score}, mem)
    assert got["flag"].tolist() == [1, 0]
    assert got["score"].tolist() == [1, 3]
    assert got["universe"].tolist() == [2, 3]


def test_labels_cover_all_factors_and_ten_signals() -> None:
    """図の色は全部のファクターに、ラベルは 10 シグナルにある。"""
    assert set(COLORS) == set(build.FACTORS)
    assert len(SIGNAL_LABELS) == 10


def test_cumulative_excess_starts_at_zero_and_is_dated_by_return_month() -> None:
    """累積は 0 から始まり、行はリターン月。最後の値は、月平均 × 12 の超過と整合する。"""
    i = pd.date_range("2012-12-31", periods=4, freq="M")
    q = pd.DataFrame({"q1": [0.0, 0.01, -0.02, 0.03]}, index=i)
    base = pd.Series([0.01, 0.0, 0.01, 0.01], index=i)
    got = cumulative_excess(q, base)["q1"]
    assert got.iloc[0] == 0.0 and got.index[0] == i[0]
    assert got.index[-1] == pd.Timestamp("2013-04-30")
    assert got.iloc[-1] == pytest.approx((q["q1"] - base).mean() * len(q) * 100)


def test_spread_keeps_order_and_minimum_gap() -> None:
    """ラベルは並び順を保ち、最小の間隔より近づかない。"""
    got = spread(pd.Series({"a": 1.0, "b": 1.2, "c": 1.1, "d": 9.0}), 2.0)
    assert got.index.tolist() == ["a", "c", "b", "d"]
    assert got.diff().dropna().min() >= 2.0 - 1e-6


def test_industry_mean_includes_self_and_skips_missing() -> None:
    """自社を含む産業平均。値の無い銘柄は平均から外れ、産業の無い銘柄は NaN。"""
    x = pd.DataFrame([[1.0, 3.0, np.nan, 7.0]])
    got = build.industry_mean(x, pd.DataFrame([[10.0, 10.0, 10.0, np.nan]])).iloc[0]
    assert got[0] == got[1] == 2.0
    assert np.isnan(got[3])


def test_rank_residual_is_uncorrelated_with_the_control() -> None:
    """残差は、除いた側の順位と無相関になり、片方しか値の無い銘柄は NaN。"""
    rng = np.random.default_rng(0)
    z = pd.DataFrame(rng.normal(size=(3, 50)))
    y = z * 0.7 + rng.normal(size=(3, 50))
    y.iloc[0, 0] = np.nan
    r = build.rank_residual(y, z)
    assert np.isnan(r.iloc[0, 0])
    ranks = z.where(y.notna()).rank(axis=1)
    assert r.corrwith(ranks, axis=1).abs().max() < 1e-9


def test_blom_rows_keeps_order_and_missing_names() -> None:
    """順位だけを使い、値の無い銘柄は数えない。"""
    x = pd.DataFrame([[1.0, 100.0, np.nan, 2.0]])
    z = build.blom_rows(x).iloc[0]
    assert np.isnan(z[2])
    assert z[0] < z[3] < z[1]
    assert z[3] == pytest.approx(0.0, abs=1e-12)
    assert z[0] == pytest.approx(-z[1])


def test_neutral_score_removes_sector_and_size() -> None:
    """中立化したスコアは、セクター平均が 0、規模と無相関、標準偏差 1 になる。"""
    rng = np.random.default_rng(0)
    n = 60
    sector = pd.DataFrame([np.repeat([10, 20, 30], n // 3)])
    cap = pd.DataFrame([rng.normal(size=n)])
    x = pd.DataFrame([rng.normal(size=n)]) + 2 * cap + sector / 10
    x.iloc[0, 0] = np.nan
    z = build.neutral_score(x, sector, cap).iloc[0]
    assert np.isnan(z[0])
    assert z.groupby(sector.iloc[0]).mean().abs().max() < 1e-9
    assert abs(z.corr(cap.iloc[0])) < 1e-9
    assert z.std() == pytest.approx(1.0)


def test_neutral_score_is_missing_when_names_are_too_few() -> None:
    """セクター数 + 2 以下の銘柄しか無い月は、値を付けない。"""
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])
    sector = pd.DataFrame([[10, 10, 20, 20]])
    z = build.neutral_score(x, sector, x)
    assert z.isna().all(axis=None)


def test_neutral_score_with_control_removes_it_too() -> None:
    """``control`` を渡すと、そのスコアとも無相関になり、値の無い銘柄は外れる。"""
    rng = np.random.default_rng(1)
    n = 60
    sector = pd.DataFrame([np.repeat([10, 20, 30], n // 3)])
    cap = pd.DataFrame([rng.normal(size=n)])
    control = pd.DataFrame([rng.normal(size=n)])
    x = control + 0.5 * pd.DataFrame([rng.normal(size=n)])
    control.iloc[0, 3] = np.nan
    z = build.neutral_score(x, sector, cap, control=control).iloc[0]
    assert np.isnan(z[3])
    assert abs(z.corr(control.iloc[0])) < 1e-9
    assert abs(build.neutral_score(x, sector, cap).iloc[0].corr(control.iloc[0])) > 0.5


def test_rebuild_sleeve_averages_available_materials_only() -> None:
    """値のある材料だけで平均し、どの材料も無い銘柄は値なしのまま。"""
    like = pd.DataFrame([[1.0, 1.0, 1.0, 1.0]])
    a = pd.DataFrame([[1.0, 3.0, np.nan, np.nan]])
    b = pd.DataFrame([[np.nan, -1.0, 2.0, np.nan]])
    out = build.rebuild_sleeve({"a": a, "b": b}, like).iloc[0]
    # 平均は 1.0, 1.0, 2.0, 値なし。同じ平均の 2 銘柄は同じ点になる
    assert out[0] == pytest.approx(out[1])
    assert out[2] > out[0]
    assert np.isnan(out[3])


def test_mean_t_skips_missing_months_and_annualises() -> None:
    """欠けた月を除いた平均を年率 % で返し、符号の向きが t と合う。"""
    x = pd.Series([0.01, np.nan, 0.03, 0.02, 0.01, 0.03])
    mean, t = build.mean_t(x)
    assert mean == pytest.approx(0.02 * 1200)
    assert t > 0
    assert build.mean_t(-x)[1] == pytest.approx(-t)


def test_sleeve_groups_cover_every_material_once() -> None:
    """材料のまとまりは、スリーブの材料をちょうど 1 回ずつ含む。"""
    for name, materials in build.SLEEVES.items():
        grouped = [k for g in build.SLEEVE_GROUPS[name].values() for k in g]
        assert sorted(grouped) == sorted(materials)


def test_bax_names_cover_every_optimised_score_once() -> None:
    """最適化したスコアすべてに、重ならない資料の名前がある。知らないスコアは止める。"""
    assert set(bax.NAMES) == set(eval_elements.SCORES)
    assert len(set(bax.NAMES.values())) == len(bax.NAMES)
    assert {bax.NAMES[s] for s in eval_elements.ELEMENTS} == set(bax.ELEMENTS)
    with pytest.raises(KeyError):
        bax.rename_scores(pd.DataFrame({"score": ["unknown"]}))


def test_sweeps_move_one_setting_from_the_start() -> None:
    """制約の調整は、最初の設定の 3 つの制約を 1 つずつ動かす。最終の設定も同じ 3 つで表す。"""
    assert sorted(k for _, _, k in bax.SWEEPS.values()) == sorted(bax.START_SETTING)
    assert set(bax.FINAL_SETTING) == set(bax.START_SETTING)


def test_yearly_sum_adds_months_and_drops_short_years() -> None:
    """年ごとの超過は月次の単純な合計で、月数の足りない年は出さない。"""
    i = pd.date_range("2013-12-31", "2014-12-31", freq="M")
    y = bax.yearly_sum(pd.DataFrame({"a": 0.01}, index=i))
    assert y["a"].dropna().index.tolist() == [2014]
    assert y["a"][2014] == pytest.approx(12.0)


def test_comparisons_pick_one_column_per_setting() -> None:
    """制約ごとの比較は、図の凡例と同じ順の列を取り出し、ほかの設定やスコアを混ぜない。"""
    for key, (_, colors) in bax.COMPARISONS.items():
        cols = [
            f"{key}|{n}|{v}|{k}"
            for n in ("india", "india-old")
            for v in colors
            for k in ("net", "after_tax")
        ]
        m = pd.DataFrame([range(len(cols))], columns=cols)
        x = bax.compare_columns(m, key, "india", "net")
        assert list(x.columns) == list(colors)
        assert x.iloc[0].tolist() == [
            cols.index(f"{key}|india|{v}|net") for v in colors
        ]


def test_growth_buckets_cover_every_value_once() -> None:
    """生の値の区切りは昇順で、両端が開いていて、0 を境に減っている銘柄を分ける。"""
    for edges in build.GROWTH_EDGES.values():
        assert edges == sorted(set(edges))
        assert edges[0] == -np.inf and edges[-1] == np.inf
        assert 0.0 in edges


def test_peer_ranks_never_count_our_own_versions() -> None:
    """順位は競合だけと比べる。自分のほかの版が上にいても、順位も本数も変わらない。"""
    i = pd.date_range(peers.START, peers.END, freq="M")
    ours = {n: 0.02 + 0.001 * k for k, n in enumerate(peers.OURS)}
    r = pd.DataFrame({"A": 0.03, "B": 0.01, **ours}, index=i)
    assert peers.peer_names(r) == ["A", "B"]
    out = peers.leave_one_year_out(r, pd.Series(0.0, index=i))
    assert set(out["rank"]) == {2}
    assert set(out["n"]) == {3}


def test_peer_windows_split_the_full_period_without_gaps() -> None:
    """2022-01 までと 2022-02 以降の区切りは、全期間とちょうど一致する。"""
    i = pd.date_range(peers.START, peers.END, freq="M")
    x = pd.Series(range(len(i)), index=i)
    a, b = (x.loc[slice(*peers.WINDOWS[k])] for k in ("dev", "holdout"))
    pd.testing.assert_series_equal(pd.concat([a, b]), x, check_freq=False)
    assert len(x) == 151


def test_peer_scatter_labels_name_known_windows() -> None:
    """散布図の名前の位置の指定は、実際にある期間だけを指し、置く側の名前も決まったものを使う。"""
    assert {p for p, _ in peers.LABEL_SIDES} <= set(peers.WINDOWS)
    assert set(peers.LABEL_SIDES.values()) <= {"left", "above", "below"}


def test_peer_lines_pair_after_tax_and_pre_tax() -> None:
    """同じ版は税後と税引き前で同じ色、線の種類だけが違う。"""
    for n in peers.MAIN:
        a, b = peers.line_style(n), peers.line_style(f"{n} (pre-tax)")
        assert a["color"] == b["color"] == COLORS[n]
        assert a["linestyle"] != b["linestyle"]


def test_stock_contributions_add_up_to_the_excess() -> None:
    """銘柄の寄与の合計は、ポートフォリオと BM のリターンの差に一致する。"""
    rng = np.random.default_rng(0)
    cols = list("ABCD")
    wp, wb = (
        pd.DataFrame(rng.dirichlet(np.ones(4), 3), columns=cols) for _ in range(2)
    )
    r = pd.DataFrame(rng.normal(0, 0.1, (3, 4)), columns=cols)
    c = year_review.contributions(wp, wb, r)
    pd.testing.assert_series_equal(c.sum(axis=1), ((wp - wb) * r).sum(axis=1) * 100)


def test_cgo_bins_cover_every_value_once_and_split_at_zero() -> None:
    """CGO の区分は、どの値もちょうど 1 つに入り、0 で含み益と含み損に分かれる。"""
    level = pd.DataFrame([[-0.9, -0.2, -0.1, 0.0, 0.05, 0.1, 0.15, 0.4, 0.8, np.nan]])
    t = build.bin_means(level, {"gain": (level > 0).astype(float)})
    assert list(t.index) == list(build.CGO_BINS)
    assert t["n_names"].sum() == level.notna().sum().sum()
    assert t["gain"].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]


def test_sector_quintiles_rank_inside_each_sector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """分位はセクターごとに付ける（全体の順位ではなく、セクターの中の順位で決まる）。"""
    idx = pd.to_datetime(["2015-01-31"])
    names = list("ABCDEFGHIJ")
    sector = pd.DataFrame([[10.0] * 5 + [20.0] * 5], idx, names)
    score = pd.DataFrame([[1, 2, 3, 4, 5, 101, 102, 103, 104, 105]], idx, names)
    ret = np.array([[-0.2, -0.1, 0.0, 0.1, 0.2] * 2])
    member = pd.DataFrame(True, idx, names)
    monkeypatch.setattr(build.sa, "_base", lambda: (member, None))
    monkeypatch.setattr(build.sa, "sector_groups", lambda: sector)
    monkeypatch.setattr(build.sa, "_demeaned_cached", lambda kind: ret)
    q = build.sector_quintiles(score.astype(float)).iloc[0]
    assert q.round(6).tolist() == [-0.2, -0.1, 0.0, 0.1, 0.2]
