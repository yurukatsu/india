"""t027（前後 3 か月を空けた年単位の交差検証）の部品のテスト。

合成データだけを使う（LightGBM の小さな学習を含めて数十秒）。

- 確認 G3: ブロックの学習月に、ブロックの前後 3 か月以内の月と、窓の外の月が無い。
- 確認 G4: 基準はブロックの外の予測だけから作る（雑音だけのデータで交差検証の IC は 0 に近く、学習データの中で
  測ると大きく出る）。
- 確認 G2 / G6 / G7 の単体版: 固有値分解のリッジ = sklearn の Ridge、400 本で学習して r 本目まで = r 本で学習、
  最終モデルの 400 本目まで = ``ml.walkforward``。

実行: ``uv run pytest auto_research/tests/test_t027_honest.py -q``
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from auto_research.common import data, ml
from auto_research.t027_honest_cv import honest

ME = pd.offsets.MonthEnd()


def _months(start: str, end: str) -> pd.DatetimeIndex:
    """``start``〜``end`` の月末。"""
    return pd.date_range(start, end, freq=ME)


def _panel(
    months: pd.DatetimeIndex, n_stocks: int, p: int, signal: float, seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    """合成の (月, 銘柄) × 特徴量（0〜1 のパーセンタイル風）と、目的変数（月ごとのパーセンタイル）。

    目的変数は ``signal × x0 + 雑音`` の月の中の順位（``signal = 0`` なら雑音だけ）。
    """
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [months, [f"b{i:03d}" for i in range(n_stocks)]], names=["month", "bid"]
    )
    X = pd.DataFrame(
        rng.random((len(idx), p)).astype("float32"),
        index=idx,
        columns=[f"f{j}" for j in range(p)],
    )
    raw = signal * X["f0"].to_numpy() + rng.normal(size=len(idx))
    y = pd.Series(raw, index=idx).groupby(level="month").rank(pct=True)
    return X, y


def test_purged_folds_purge_and_cover() -> None:
    """ブロックは暦年、学習月はブロックの前後 3 か月を除いた窓の月で、ブロックは窓を重複なく覆う。"""
    win = _months("2004-01-31", "2012-09-30")
    folds = honest.purged_folds(win)
    assert [f.block for f in folds] == list(range(2004, 2013))
    honest.check_folds(folds, win, pd.Timestamp("2012-09-30"))
    f08 = next(f for f in folds if f.block == 2008)
    assert pd.Timestamp("2007-09-30") in f08.train
    assert pd.Timestamp("2009-04-30") in f08.train
    for m in ("2007-10-31", "2007-12-31", "2009-01-31", "2009-03-31"):
        assert pd.Timestamp(m) not in f08.train
    for f in folds:
        gap = np.abs(
            honest.month_number(f.train)[:, None] - honest.month_number(f.test)[None, :]
        )
        assert gap.min() > honest.PURGE
        assert f.train.max() <= pd.Timestamp("2012-09-30")
    assert sum(len(f.test) for f in folds) == len(win)


def test_purged_folds_min_train() -> None:
    """学習月が 24 か月未満のブロックは使わない。"""
    folds = honest.purged_folds(_months("2004-01-31", "2005-09-30"))
    assert [(f.block, len(f.train), f.valid) for f in folds] == [
        (2004, 6, False),
        (2005, 9, False),
    ]


def test_check_folds_detects_leaks() -> None:
    """前後 3 か月以内の学習月や、窓より後の月があれば止める。"""
    win = _months("2004-01-31", "2007-09-30")
    good = honest.purged_folds(win)
    bad_gap = [
        honest.Fold(
            f.block,
            f.test,
            f.train.union(pd.DatetimeIndex([pd.Timestamp("2004-12-31")]))
            if f.block == 2005
            else f.train,
            f.valid,
        )
        for f in good
    ]
    with pytest.raises(AssertionError):
        honest.check_folds(bad_gap, win, pd.Timestamp("2007-09-30"))
    with pytest.raises(AssertionError):
        honest.check_folds(good, win, pd.Timestamp("2007-06-30"))


def test_ridge_path_matches_sklearn() -> None:
    """固有値分解のリッジの予測は sklearn の Ridge(α, 切片あり) と 1e-8 以内で一致する（G2 の単体版）。"""
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(1)
    months = _months("2010-01-31", "2010-12-31")
    rm = pd.DatetimeIndex(np.repeat(months, 50))
    Z = honest.ridge_design(rng.random((len(rm), 8)).astype("float32"))
    Z[rng.random(Z.shape) < 0.1] = 0.0
    y = rng.random(len(rm))
    stats = honest.month_stats(Z, y, rm)
    train_m = months[:7]
    mask = stats.months.isin(train_m)
    trn = np.asarray(rm.isin(train_m))
    alphas = np.array([1.0, 1e3, 1e6])
    coef, b0 = honest.ridge_alpha_path(stats, mask, alphas)
    pred = Z[~trn] @ coef + b0
    for k, a in enumerate(alphas):
        sk = Ridge(alpha=a, fit_intercept=True).fit(Z[trn], y[trn])
        assert np.abs(sk.predict(Z[~trn]) - pred[:, k]).max() < 1e-8


def test_cv_table_matches_spearman_and_top() -> None:
    """月ごとの IC はスピアマンの順位相関、上位 10% は予測のパーセンタイル 0.9 以上の目的変数の平均。"""
    rng = np.random.default_rng(2)
    months = pd.DatetimeIndex(np.repeat(_months("2010-01-31", "2010-04-30"), 40))
    pred = rng.normal(size=(len(months), 3))
    y = rng.random(len(months))
    tab = honest.cv_table(pred, y, months)
    for j, m in enumerate(sorted(set(months))):
        rows = np.asarray(months == m)
        for k in range(3):
            rho = spearmanr(pred[rows, k], y[rows]).statistic
            assert tab["ic"][j, k] == pytest.approx(rho, abs=1e-12)
        p_pct = (pd.Series(pred[rows, 0]).rank() - 0.5) / rows.sum()
        y_pct = pd.Series(y[rows]).rank(pct=True)
        assert tab["top10"][j, 0] == pytest.approx(y_pct[p_pct >= 0.9].mean())
        assert tab["base"][j] == pytest.approx(y_pct.mean())
    summ = honest.cv_summary(tab)
    assert summ["n_months"] == 4
    assert summ["ic"] == pytest.approx(tab["ic"].mean(axis=0))


def test_cv_table_constant_prediction_is_zero() -> None:
    """予測が月の中で一定なら IC は 0、上位の質は無選択の水準。"""
    months = pd.DatetimeIndex(["2010-01-31"] * 10)
    tab = honest.cv_table(np.ones((10, 1)), np.arange(10.0), months)
    assert tab["ic"][0, 0] == 0.0
    assert tab["top10"][0, 0] == pytest.approx(tab["base"][0])


def test_select_rules() -> None:
    """同点は α の大きい方・本数の少ない方。最大の IC が 0 以下なら α = 10^7。"""
    ic = np.zeros(15)
    ic[[3, 5]] = 0.02
    assert honest.select_alpha(ic) == (honest.ALPHAS[5], False)
    assert honest.select_alpha(np.full(15, -0.01)) == (1e7, True)
    assert honest.select_alpha(np.zeros(15)) == (1e7, True)
    assert honest.select_rounds(np.array([0.0, 0.01, 0.01, 0.0, 0.0])) == 50
    assert honest.select_rounds(np.array([0.0, 0.0, 0.0, 0.0, 0.02])) == 400
    assert honest.grid_position(honest.ALPHAS, 1e7) == 14
    assert set(honest.ORIG_ALPHAS) <= set(honest.ALPHAS)


def test_noise_cv_is_held_out_only() -> None:
    """雑音だけのデータでは、交差検証の IC は 0 に近い。学習データの中で測ると大きく出る（G4 の単体版）。

    特徴量（400 本）が行（窓で 1,380 行）に比べて多いので、学習データの中では雑音を覚えて IC が 0.5 前後になる。
    ブロックの外の予測で測る交差検証では、覚えた雑音は効かない。
    """
    months = _months("2004-01-31", "2010-12-31")
    X, y = _panel(months, n_stocks=20, p=400, signal=0.0, seed=0)
    res = honest.honest_walkforward(
        X, y, 3, "ridge", months=_months("2010-01-31", "2010-12-31"), verbose=False
    )
    log = res.log[0]
    assert log["december"] == 2009
    assert log["n_valid_folds"] == 6
    assert max(abs(v) for v in log["ic"]) < 0.15
    # ブロックの外の予測がある月 = 窓の月（すべてのブロックが使える）
    win = months[months <= pd.Timestamp("2009-09-30")]
    assert set(res.oof["month"]) == set(win)
    # 同じ窓で学習して、同じ行で測る（学習データの中）と IC は大きく出る
    ym = y.index.get_level_values("month")
    tr = y.loc[ym <= pd.Timestamp("2009-09-30")].sort_index()
    rm = tr.index.get_level_values("month")
    Z = honest.ridge_design(X.reindex(tr.index).to_numpy())
    stats = honest.month_stats(Z, tr.to_numpy(), rm)
    coef, b0 = honest.ridge_alpha_path(stats, np.ones(len(stats.months)))
    insample = honest.cv_summary(honest.cv_table(Z @ coef + b0, tr.to_numpy(), rm))
    assert insample["ic"][0] > 0.35


def test_honest_ridge_recovers_signal_and_rechooses() -> None:
    """信号のあるデータで、選び直し（保存した予測から）と組み立てが本番の結果と一致する。"""
    months = _months("2004-01-31", "2011-12-31")
    X, y = _panel(months, n_stocks=50, p=10, signal=1.5, seed=4)
    score_months = _months("2010-01-31", "2011-12-31")
    res = honest.honest_walkforward(
        X, y, 3, "ridge", months=score_months, verbose=False
    )
    assert sorted(res.choice) == [2010, 2011]
    assert all(a in honest.ALPHAS for a in res.choice.values())
    assert all(e["ic_chosen"] > 0.2 for e in res.log)
    assert honest.choose(res, "ic") == res.choice
    rebuilt = honest.assemble(res.test, res.choice, "ridge", res.grid)
    pd.testing.assert_frame_equal(rebuilt, res.score)
    assert res.score.shape == (24, 50)
    assert float(res.score.min().min()) > 0 and float(res.score.max().max()) <= 1


def test_lgbm_truncation_matches_short_model() -> None:
    """400 本で学習して r 本目までで予測した値は、r 本で学習したモデルと完全に一致する（G7 の単体版）。"""
    rng = np.random.default_rng(5)
    Xtr = rng.random((3000, 6)).astype("float32")
    ytr = Xtr[:, 0] + rng.normal(size=3000)
    Xte = rng.random((200, 6)).astype("float32")
    full = honest.lgbm_model(0)
    full.fit(Xtr, ytr)
    for r in (25, 100):
        short = honest.lgbm_model(0, n_estimators=r)
        short.fit(Xtr, ytr)
        assert np.array_equal(full.predict(Xte, num_iteration=r), short.predict(Xte))


def test_honest_lgbm_at_400_equals_walkforward(monkeypatch: pytest.MonkeyPatch) -> None:
    """LightGBM の最終モデルの 400 本目までは ``ml.walkforward`` と完全に一致する（G6 の単体版）。"""
    months = _months("2004-01-31", "2009-12-31")
    X, y = _panel(months, n_stocks=60, p=5, signal=1.0, seed=6)
    score_months = _months("2008-01-31", "2009-12-31")
    monkeypatch.setattr(data, "score_months", lambda start=None: score_months)
    res = honest.honest_walkforward(X, y, 3, "lgbm", verbose=False)
    full = {year: honest.ORIG_ROUNDS for year in res.choice}
    at400 = honest.assemble(res.test, full, "lgbm", res.grid)
    ref = ml.walkforward(X, y, 3, objective="regression")
    pd.testing.assert_frame_equal(at400, ref, check_exact=True)
    assert all(r in honest.ROUNDS for r in res.choice.values())
    assert honest.choose(res, "ic") == res.choice
