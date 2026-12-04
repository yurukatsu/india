"""``scripts/ml_core.py`` のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ml_core import (
    VARIANTS,
    WalkForwardConfig,
    build_dataset,
    fit_select,
    gauss_target,
    make_estimator,
    make_splits,
    mask_low_coverage,
    param_grid,
    peer_deviation,
    rank_uniform,
    ret_target,
    run_walkforward,
    split_table,
    write_alpha,
)

from alphaeval import InputStore

MONTHS = pd.date_range("2007-01-31", "2026-07-31", freq="M")


def _synthetic(
    n_months: int = 90, n_names: int = 80, beta: float = 0.02, seed: int = 0
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """シグナル ``s`` だけが翌月リターンを予測する合成パネル（``noise`` は無関係）。

    Args:
        n_months (int): 月数（2007-01 から）。
        n_names (int): 銘柄数。
        beta (float): シグナル 1 標準偏差あたりの翌月リターン。
        seed (int): 乱数シード。

    Returns:
        tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]: 特徴量、ユニバース、翌月リターン。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2007-01-31", periods=n_months, freq="M")
    cols = [f"IND{i:03d}1" for i in range(n_names)]
    u = pd.DataFrame(1.0, index=idx, columns=cols)
    s = pd.DataFrame(rng.normal(size=u.shape), index=idx, columns=cols)
    noise = pd.DataFrame(rng.normal(size=u.shape), index=idx, columns=cols)
    fwd = beta * s + 0.1 * pd.DataFrame(
        rng.normal(size=u.shape), index=idx, columns=cols
    )
    return {"s": s, "noise": noise}, u, fwd


# ---------------------------------------------------------------------------- splits


@pytest.mark.parametrize("horizon,embargo", [(1, None), (1, 2), (3, None), (3, 4)])
def test_splits_have_no_leakage(horizon: int, embargo: int | None) -> None:
    """学習のターゲットは検証の最初の月より前に確定し、検証のターゲットは T までに確定する。"""
    cfg = WalkForwardConfig(embargo_months=embargo)
    e = embargo if embargo is not None else horizon
    splits = make_splits(MONTHS, cfg, horizon)
    pos = {d: i for i, d in enumerate(MONTHS)}
    assert len(splits) == 14
    for s in splits:
        tr_max, va_min, va_max = pos[s.train[-1]], pos[s.val[0]], pos[s.val[-1]]
        iT = pos[s.T]
        # 学習標本のターゲット区間 (i, i+h] が検証のスコア月より前に終わり、エンバーゴ分空く
        assert tr_max + horizon < va_min
        assert tr_max + 1 + e == va_min
        assert va_min - e - 1 == tr_max
        # 検証のターゲットは T までに確定
        assert va_max + horizon <= iT
        assert len(s.val) == 12
        assert s.train[0] == pd.Timestamp("2007-01-31")
        assert s.predict[0] == s.T
        assert not set(s.train) & set(s.val)
        assert not set(s.val) & set(s.predict)


def test_splits_cover_prediction_months_once() -> None:
    """予測月は 2012-12 から末尾まで重複・抜けなく並ぶ。"""
    splits = make_splits(MONTHS, WalkForwardConfig(), 1)
    pred = [d for s in splits for d in s.predict]
    assert pred == list(MONTHS[MONTHS >= "2012-12-31"])
    assert splits[0].T == pd.Timestamp("2012-12-31")
    assert splits[0].train[-1] == pd.Timestamp("2011-10-31")
    assert splits[0].val[0] == pd.Timestamp("2011-12-31")
    assert splits[0].val[-1] == pd.Timestamp("2012-11-30")
    assert splits[-1].predict[-1] == pd.Timestamp("2026-07-31")


def test_split_table_and_embargo_check() -> None:
    """分割表の列と、エンバーゴがホライズン未満ならエラー。"""
    tbl = split_table(make_splits(MONTHS, WalkForwardConfig(), 1))
    assert list(tbl.columns[:3]) == ["train_start", "train_end", "n_train_months"]
    assert tbl["n_train_months"].is_monotonic_increasing
    with pytest.raises(ValueError):
        make_splits(MONTHS, WalkForwardConfig(embargo_months=0), 1)


# ---------------------------------------------------------------------------- features / target


def test_rank_uniform_and_nan_fill() -> None:
    """日付内の一様順位、同順位は平均、欠損は 0.5 で埋まる。"""
    idx = pd.date_range("2020-01-31", periods=2, freq="M")
    u = pd.DataFrame(1.0, index=idx, columns=["A", "B", "C", "D"])
    u.iloc[1, 3] = np.nan  # D は 2 月にユニバース外
    x = pd.DataFrame(
        [[4.0, 1.0, 1.0, np.nan], [np.nan, 2.0, 1.0, 100.0]],
        index=idx,
        columns=u.columns,
    )
    r = rank_uniform(pd.DataFrame({"x": [4.0, 1.0, 1.0, np.nan]}), np.zeros(4))
    assert r["x"].tolist()[:3] == pytest.approx([5 / 6, 1 / 3, 1 / 3])
    ds = build_dataset({"x": x}, u, pd.DataFrame(0.0, index=idx, columns=u.columns))
    assert len(ds.X) == 7  # ユニバース外の行は無い
    assert ds.X[:, 0].tolist() == pytest.approx(
        [5 / 6, 1 / 3, 1 / 3, 0.5, 0.5, 0.75, 0.25]
    )
    assert ds.bids.tolist() == ["A", "B", "C", "D", "A", "B", "C"]


def test_peer_deviation_groups() -> None:
    """産業グループ内の平均順位からの偏差。小さいグループと欠損は NaN。"""
    r = pd.DataFrame({"x": [0.1, 0.5, 0.9, 0.2, 0.4, np.nan]})
    d = np.zeros(6, dtype=int)
    g = np.array([1.0, 1, 1, 2, 2, 1])
    out = peer_deviation(r, d, g)["x_pr"]
    assert out[:3].tolist() == pytest.approx([-0.4, 0.0, 0.4])
    assert out[3:].isna().all()


def test_build_dataset_peer_adds_columns() -> None:
    """peer 版は ``{f}_pr`` 列が加わり、値は 0〜1。"""
    feats, u, fwd = _synthetic(n_months=3, n_names=30)
    gics = pd.DataFrame(
        np.tile(np.r_[[10101010] * 15, [20101010] * 15], (3, 1)).astype(float),
        index=u.index,
        columns=u.columns,
    )
    ds = build_dataset(feats, u, fwd, gics, peer=True)
    assert ds.feature_names == ["s", "noise", "s_pr", "noise_pr"]
    assert ds.X.min() > 0 and ds.X.max() < 1


def test_gauss_target_and_ret_target() -> None:
    """ガウス順位は対称で、ret は winsorize 後に日付内平均 0。"""
    y = pd.Series([0.05, -0.1, 0.0, 0.3, -0.2, np.nan])
    d = np.zeros(6)
    g = gauss_target(y, d)
    assert g.iloc[2] == pytest.approx(0.0, abs=1e-12)  # 中央値
    assert g.iloc[0] == pytest.approx(-g.iloc[1])
    assert g.iloc[3] == pytest.approx(-g.iloc[4])
    assert g.iloc[3] == pytest.approx(1.2815515655446004)  # Φ^{-1}(0.9)
    assert np.isnan(g.iloc[5])
    rng = np.random.default_rng(0)
    yy = pd.Series(rng.standard_t(2, size=400))
    dd = np.repeat([0, 1], 200)
    r = ret_target(yy, dd)
    assert r.groupby(dd).mean().abs().max() < 1e-12
    assert r.max() < yy.max() - yy.groupby(dd).transform("mean").max() + 1e-9


def test_mask_low_coverage_drops_month() -> None:
    """ターゲットのある構成銘柄が半分未満の月はターゲットなし。"""
    feats, u, fwd = _synthetic(n_months=3, n_names=10)
    fwd.iloc[1, :6] = np.nan
    ds = build_dataset(feats, u, fwd)
    m = ds.dates == u.index[1]
    assert np.isnan(ds.y["gauss"][m]).all()
    assert not np.isnan(ds.y["gauss"][~m]).any()
    assert mask_low_coverage(pd.Series([1.0, np.nan]), np.zeros(2)).notna().sum() == 1


# ---------------------------------------------------------------------------- models


def test_selection_picks_best_val_ic() -> None:
    """選ばれるパラメータはグリッドの中で検証 IC が最大のもの。"""
    feats, u, fwd = _synthetic(n_months=40, n_names=100, beta=0.03)
    ds = build_dataset(feats, u, fwd)
    tr = ds.dates < u.index[28]
    va = ds.dates >= u.index[30]
    y = ds.y["gauss"]
    for model in ("ridge", "lasso", "enet"):
        res = fit_select(model, ds.X[tr], y[tr], ds.X[va], y[va], ds.dates[va])
        ics = [g["val_ic"] for g in res.grid]
        finite = [ic for ic in ics if np.isfinite(ic)]
        assert res.val_ic == max(finite)
        assert res.params == {
            k: v
            for k, v in res.grid[ics.index(max(finite))].items()
            if k not in ("val_ic", "converged")
        }
        assert res.val_ic > 0.05


def test_lasso_large_alpha_is_never_chosen_when_constant() -> None:
    """全係数 0（予測が定数 → 検証 IC が NaN）のパラメータは選ばれない。"""
    feats, u, fwd = _synthetic(n_months=30, n_names=80, beta=0.02)
    ds = build_dataset(feats, u, fwd)
    tr = ds.dates < u.index[20]
    va = ds.dates >= u.index[22]
    y = ds.y["gauss"]
    res = fit_select(
        "lasso",
        ds.X[tr],
        y[tr],
        ds.X[va],
        y[va],
        ds.dates[va],
        grid=[{"alpha": 10.0}, {"alpha": 1e-4}],
    )
    assert np.isnan(res.grid[0]["val_ic"])
    assert res.params == {"alpha": 1e-4}


def test_walkforward_recovers_planted_signal() -> None:
    """ウォークフォワードで、信号の係数が正、雑音の係数がほぼ 0、OOS の IC が正。"""
    feats, u, fwd = _synthetic(n_months=80, n_names=120, beta=0.02)
    ds = build_dataset(feats, u, fwd)
    pred, info, coefs = run_walkforward(ds, "lasso", "gauss", WalkForwardConfig())
    assert len(info) == 1
    assert pred["date"].min() == pd.Timestamp("2012-12-31")
    assert coefs["s"].iloc[0] > 10 * abs(coefs["noise"].iloc[0])
    m = np.isin(ds.dates, pred["date"].unique())
    joined = pred.assign(
        y=fwd.stack()
        .reindex(pd.MultiIndex.from_arrays([pred["date"], pred["bid"]]))
        .to_numpy()
    )
    ic = (
        joined.dropna()
        .groupby("date")
        .apply(lambda g: g["score"].corr(g["y"], method="spearman"))
    )
    assert ic.mean() > 0.05
    assert m.sum() == len(pred)


def test_ret_target_predictions_in_return_units() -> None:
    """ret ターゲットの予測は小数 / 月の単位（係数 ≈ beta × 標準化した順位の傾き）。"""
    feats, u, fwd = _synthetic(n_months=80, n_names=120, beta=0.02)
    ds = build_dataset(feats, u, fwd)
    pred, info, coefs = run_walkforward(ds, "ols", "ret", WalkForwardConfig())
    # 正規の s を一様順位 u に回帰した傾きは cov(s, u) / var(u) = 12 / (2√π) ≈ 3.39 なので beta × 3.39 ≈ 0.068
    assert 0.05 < coefs["s"].iloc[0] < 0.085
    assert pred["score"].std() < 0.05
    assert info[0]["target_scale"] > 0


def test_enet_l1_ratio_one_matches_lasso() -> None:
    """l1_ratio = 1 の Elastic Net は Lasso と同じ係数。"""
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(500, 5))
    y = X @ np.array([1.0, -0.5, 0.0, 0.0, 0.2]) + 0.3 * rng.normal(size=500)
    a = make_estimator("lasso", {"alpha": 1e-3}).fit(X, y)
    b = make_estimator("enet", {"alpha": 1e-3, "l1_ratio": 1.0}).fit(X, y)
    np.testing.assert_allclose(a.coef_, b.coef_, atol=1e-8)
    assert a.intercept_ == pytest.approx(b.intercept_, abs=1e-8)


def test_param_grid_and_variants() -> None:
    """グリッドの大きさと、指定の変種がそろっていること。"""
    assert [len(param_grid(m)) for m in ("ridge", "lasso", "enet", "ols")] == [
        6,
        9,
        27,
        1,
    ]
    assert {
        "ridge_comp",
        "lasso_comp",
        "enet_comp",
        "ols_comp",
        "ridge_comp_ret",
        "lasso_comp_ret",
        "enet_comp_ret",
        "ols_comp_ret",
        "ridge_comp_peer",
        "lasso_comp_peer",
        "enet_comp_peer",
        "ridge_all",
        "lasso_all",
        "enet_all",
        "ridge_sleeve",
        "ols_sleeve",
    } == set(VARIANTS)


# ---------------------------------------------------------------------------- writer


def test_writer_round_trip(tmp_path: Path) -> None:
    """書き出した alpha を ``InputStore.alpha`` で読むと同じ値に戻る。古いファイルは消える。"""
    stale = tmp_path / "alpha" / "ml_core" / "demo" / "199901.dat"
    stale.parent.mkdir(parents=True)
    stale.write_text("#bid demo\nINDAAA1 1.0\n")
    pred = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-01-31", "2020-02-29"]),
            "bid": ["INDAAA1", "INDAAB1", "INDAAA1"],
            "score": [0.123456789012345, -0.5, 1e-7],
        }
    )
    write_alpha(pred, "demo", tmp_path)
    assert not stale.exists()
    got = InputStore(tmp_path).alpha("ml_core/demo")
    assert got.loc["2020-01-31", "INDAAA1"] == 0.123456789012345
    assert got.loc["2020-01-31", "INDAAB1"] == -0.5
    assert got.loc["2020-02-29", "INDAAA1"] == 1e-7
    assert np.isnan(got.loc["2020-02-29", "INDAAB1"])
    head = (
        (tmp_path / "alpha" / "ml_core" / "demo" / "202001.dat")
        .read_text()
        .splitlines()[0]
    )
    assert head == "#bid demo"
