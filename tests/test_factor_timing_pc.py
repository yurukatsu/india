"""``scripts/factor_timing_pc.py`` のテスト（合成データ）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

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


fp = _load_module("factor_timing_pc")


def _months(n: int, start: str = "2008-01-31") -> pd.DatetimeIndex:
    """月末の暦日。

    Args:
        n (int): 月数。
        start (str): 最初の月末。

    Returns:
        pd.DatetimeIndex: 月末。
    """
    return pd.date_range(start, periods=n, freq="M")


def _synthetic(
    T: int = 90, N: int = 8, M: int = 5, k: int = 2, beta: float = 0.0, seed: int = 0
) -> tuple[pd.DataFrame, np.ndarray]:
    """2 因子のリターンと、第 1 因子の翌月リターンを ``beta`` で予測する特性を作る。

    Args:
        T (int): 月数。
        N (int): ファクター数。
        M (int): 特性数。
        k (int): 因子数。
        beta (float): 特性 0 の予測力。
        seed (int): 乱数の種。

    Returns:
        tuple[pd.DataFrame, np.ndarray]: (リターン月 × ファクター, (月, ファクター, 特性))。
    """
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(N, k))
    L[:, 0] = np.abs(L[:, 0]) + 0.5
    C = rng.normal(size=(T, N, M))
    w0 = L[:, 0] / np.linalg.norm(L[:, 0])
    g = np.einsum("tn,n->t", C[:, :, 0], w0)
    f = rng.normal(size=(T, k))
    f[1:, 0] += beta * g[:-1]
    R = f @ L.T + 0.2 * rng.normal(size=(T, N))
    return pd.DataFrame(R, index=_months(T), columns=[f"f{i}" for i in range(N)]), C


# ---------------------------------------------------------------------------- パネル


def test_portfolio_characteristics_matches_manual_means() -> None:
    """脚の平均は特性のある銘柄だけで取る。Q5 − Q1 = (Q5 − U) − (Q1 − U)。"""
    rng = np.random.default_rng(0)
    S = 12
    u = pd.DataFrame([[True] * S, [True] * (S - 2) + [False] * 2])
    x = pd.DataFrame(rng.normal(size=(2, S)))
    x.iloc[0, 3] = np.nan
    r = fp.centered_ranks(x, u)
    top = pd.DataFrame(rng.random((2, S)) > 0.6) & u
    bot = pd.DataFrame(rng.random((2, S)) < 0.3) & u & ~top
    out = fp.portfolio_characteristics({"a": (top, bot)}, {"c": r}, u)
    for t in range(2):
        m5 = r.iloc[t][top.iloc[t]].mean()
        m1 = r.iloc[t][bot.iloc[t]].mean()
        mu = r.iloc[t][u.iloc[t]].mean()
        assert np.isclose(out["ls"][t, 0, 0], m5 - m1, atol=1e-6)
        assert np.isclose(out["q5u"][t, 0, 0], m5 - mu, atol=1e-6)
        assert np.isclose(out["q1u"][t, 0, 0], m1 - mu, atol=1e-6)


def test_cross_section_standardize_uses_reference_assets() -> None:
    """参照外の資産は、参照資産の平均・標準偏差で変換される。"""
    C = np.array([[[0.0], [2.0], [5.0]]])
    out = fp.cross_section_standardize(C, ref=[0, 1])
    assert out[0, :, 0].tolist() == [-1.0, 1.0, 4.0]


def test_select_characteristics_negated_assets() -> None:
    """反転版は ``ls`` で符号反転、``lo`` で元の Q1 − ユニバースになる。"""
    idx = _months(3)
    rng = np.random.default_rng(1)
    pc = {
        "months": idx,
        "assets": ["a", "b"],
        "chars": ["c0", "c1"],
        **{k: rng.normal(size=(3, 2, 2)) for k in ("ls", "q5u", "q1u")},
    }
    ls = fp.select_characteristics(pc, ["-a", "b"], idx[1:], "ls")
    lo = fp.select_characteristics(pc, ["-a", "b"], idx[1:], "lo")
    np.testing.assert_allclose(ls[:, 0], -pc["ls"][1:, 0])
    np.testing.assert_allclose(ls[:, 1], pc["ls"][1:, 1])
    np.testing.assert_allclose(lo[:, 0], pc["q1u"][1:, 0])
    np.testing.assert_allclose(lo[:, 1], pc["q5u"][1:, 1])


# ---------------------------------------------------------------------------- 推定の部品


def test_rppca_with_gamma_minus_one_is_pca() -> None:
    """:math:`\\gamma=-1` の RPPCA は共分散行列の PCA と同じ。"""
    rng = np.random.default_rng(2)
    R = rng.normal(size=(200, 6)) @ rng.normal(size=(6, 6)) + rng.normal(size=6)
    a = fp.pc_loadings(R, 3, "pca")
    b = fp.pc_loadings(R, 3, "rppca", gamma=-1.0)
    np.testing.assert_allclose(np.abs(a.T @ b), np.eye(3), atol=1e-8)


def test_rppca_tilts_toward_high_mean_direction() -> None:
    """平均リターンが大きい方向は、RPPCA の第 1 成分に寄る。"""
    rng = np.random.default_rng(3)
    R = rng.normal(size=(500, 2)) * np.array([1.0, 0.9])
    R[:, 1] += 0.8
    a = fp.pc_loadings(R, 1, "pca")[:, 0]
    b = fp.pc_loadings(R, 1, "rppca", gamma=10.0)[:, 0]
    assert abs(b[1]) > abs(a[1])


def test_nipals_first_direction_is_covariance() -> None:
    """PLS の第 1 スコアは :math:`XX'y` に比例し、スコアは互いに直交する。"""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(80, 6))
    X -= X.mean(0)
    y = X @ rng.normal(size=6) + rng.normal(size=80)
    y -= y.mean()
    S = X @ fp.nipals_rotation(X, y, 4)
    v = X @ (X.T @ y)
    assert abs(np.corrcoef(S[:, 0], v)[0, 1]) > 1 - 1e-10
    G = S.T @ S
    np.testing.assert_allclose(G - np.diag(np.diag(G)), 0, atol=1e-8)


def test_rotation_scores_are_orthonormal_for_pls() -> None:
    """PLS の回転でも、返すスコアは中心化・直交・分散 1。"""
    rng = np.random.default_rng(5)
    H = rng.normal(size=(70, 8))
    z = H[:, 0] + rng.normal(size=70)
    X, x = fp.rotation_scores(H, z, H[-1], "pls", 5)
    np.testing.assert_allclose(X.mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(X.T @ X / len(X), np.eye(X.shape[1]), atol=1e-8)
    assert x.shape == (X.shape[1],)


def test_soft_threshold_matches_sklearn_lasso() -> None:
    """直交・標準化済みの説明変数では、閉形式が sklearn の LASSO と一致する。"""
    rng = np.random.default_rng(6)
    Q, _ = np.linalg.qr(rng.normal(size=(100, 4)))
    X = (Q - Q.mean(0)) / (Q - Q.mean(0)).std(0)
    X, _ = np.linalg.qr(X)
    X = X * np.sqrt(100)
    z = X @ np.array([0.5, -0.2, 0.0, 0.05]) + 0.3 * rng.normal(size=100) + 1.0
    x_new = rng.normal(size=4)
    pred, _ = fp.soft_threshold_path(X, z, x_new, [0.5])
    c = X.T @ (z - z.mean()) / 100
    lam = 0.5 * np.abs(c).max()
    m = Lasso(alpha=lam, fit_intercept=True, tol=1e-12, max_iter=100000).fit(X, z)
    assert np.isclose(pred[0], m.predict(x_new[None, :])[0], atol=1e-6)


def test_choose_by_validation_ignores_future_rows() -> None:
    """月 :math:`t` の選択は :math:`t` 以降の誤差に依存しない。"""
    rng = np.random.default_rng(7)
    e = rng.random((40, 5))
    j = fp.choose_by_validation(e, 30, 12)
    e2 = e.copy()
    e2[30:] = 0.0
    e2[30:, 0] = -100.0
    assert fp.choose_by_validation(e2, 30, 12) == j


# ---------------------------------------------------------------------------- 予測


def test_pc_char_forecasts_no_lookahead() -> None:
    """月 :math:`s` の予測は、リターン :math:`\\le s` と特性 :math:`\\le s` だけに依存する。"""
    ret, C = _synthetic(beta=0.5)
    kw = {"k": 2, "oos_start": "2012-12-31", "min_train": 24, "val_months": 12}
    a = fp.pc_char_forecasts(ret, C, right="pls", **kw)["lasso"]
    s = int(ret.index.searchsorted(pd.Timestamp("2013-06-30")))
    ret2, C2 = ret.copy(), C.copy()
    ret2.iloc[s + 1 :] = 99.0
    C2[s + 1 :] = -99.0
    b = fp.pc_char_forecasts(ret2, C2, right="pls", **kw)["lasso"]
    pd.testing.assert_frame_equal(a.iloc[: s + 1], b.iloc[: s + 1])
    assert a.iloc[: s + 1].notna().any().all()


def test_pc_char_forecasts_find_true_predictor() -> None:
    """第 1 因子が特性で予測できるデータでは、PC 平均より予測と実現の相関が高い。"""
    ret, C = _synthetic(T=160, beta=1.0, seed=8)
    o = fp.pc_char_forecasts(
        ret, C, k=2, right="pca", oos_start="2013-12-31", min_train=36
    )
    act = ret.shift(-1)
    ok = o["lasso"].notna() & act.notna()

    def corr(f: pd.DataFrame) -> float:
        return float(np.corrcoef(f[ok].stack(), act[ok].stack())[0, 1])

    assert corr(o["lasso"]) > corr(o["pc_mean"]) + 0.1


def test_extra_assets_are_projected_on_pcs() -> None:
    """PC に含めない資産の予測は、PC リターンへの回帰係数 × PC の予測。"""
    ret, C = _synthetic(beta=0.5, seed=9)
    extra = pd.DataFrame({"x": ret.iloc[:, :3].mean(axis=1)}, index=ret.index)
    o = fp.pc_char_forecasts(
        ret, C, k=2, oos_start="2013-12-31", min_train=24, val_months=12, extra=extra
    )
    s = "2014-06-30"
    approx = o["lasso"].loc[s, ret.columns[:3]].mean()
    assert np.isclose(o["lasso"].loc[s, "x"], approx, atol=0.05)


def test_asset_lasso_no_lookahead() -> None:
    """ファクターごとの全特性 LASSO も、未来のデータに依存しない。"""
    ret, C = _synthetic(T=70, N=3, M=4, beta=0.5, seed=10)
    kw = {"oos_start": "2012-06-30", "min_train": 24, "val_months": 12, "n_jobs": 1}
    a = fp.asset_lasso_forecasts(ret, C, **kw)
    s = int(ret.index.searchsorted(pd.Timestamp("2012-10-31")))
    ret2, C2 = ret.copy(), C.copy()
    ret2.iloc[s + 1 :] = 5.0
    C2[s + 1 :] = 5.0
    b = fp.asset_lasso_forecasts(ret2, C2, **kw)
    pd.testing.assert_frame_equal(a.iloc[: s + 1], b.iloc[: s + 1])
    assert a.iloc[: s + 1].notna().any().all()


# ---------------------------------------------------------------------------- 評価


def test_dm_stat_sign() -> None:
    """モデルの誤差が小さければ正。"""
    idx = _months(40)
    rng = np.random.default_rng(11)
    ret = pd.DataFrame(rng.normal(size=(40, 3)), index=idx)
    act = ret.shift(-1)
    good = act + 0.1 * rng.normal(size=(40, 3))
    bad = pd.DataFrame(0.0, index=idx, columns=ret.columns)
    assert fp.dm_stat(ret, good, bad) > 2
    assert fp.dm_stat(ret, bad, good) < -2


def test_factor_strategies_lss_weights() -> None:
    """LSS は予測の上位を買い下位を売る。予測が完全なら正のリターン。"""
    idx = _months(30)
    rng = np.random.default_rng(12)
    ret = pd.DataFrame(rng.normal(size=(30, 10)), index=idx)
    st = fp.factor_strategies(ret, ret.shift(-1), share=0.2, min_vol_obs=5)
    a = ret.shift(-1)
    s = idx[10]
    exp = a.loc[s].nlargest(2).mean() - a.loc[s].nsmallest(2).mean()
    assert np.isclose(st["LSS"].loc[s + pd.offsets.MonthEnd(1)], exp)
    assert (st["TSFM"] > 0).mean() > 0.9
