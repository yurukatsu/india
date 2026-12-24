"""第 11 ラウンドの部品のテスト（期待リターンの係数、制約付きの最適化、族 (e) の判定）。

実行: ``uv run pytest auto_research/tests/test_round11.py``。実データで組み直すものは ``slow_`` で始まる名前に
してあるので、``-k slow_`` と ``-k "not slow_"`` に分けて同時に走らせると速い。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.analysis.a15_expected_return import run as a15
from auto_research.common import config, data, round10, round11
from auto_research.common.evaluate import Evaluation

ME = pd.offsets.MonthEnd()


def _t014() -> pd.DataFrame:
    """t014 の本命スコア（キャッシュ済み）。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア。
    """
    from auto_research.t014_linear_tree_blend.run import scores

    return scores()["main"]


def _saved(trial: str) -> pd.DataFrame:
    """保存済みのウェイト。

    Args:
        trial (str): トライ ID。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。
    """
    return pd.read_pickle(min(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl")))


def _short_months(monkeypatch: pytest.MonkeyPatch, n: int) -> pd.DatetimeIndex:
    """組む月を最初の ``n`` か月に絞る。

    Args:
        monkeypatch (pytest.MonkeyPatch): 差し替え用。
        n (int): 月数。

    Returns:
        pd.DatetimeIndex: 絞った月。
    """
    months = data.score_months()[:n]
    monkeypatch.setattr(data, "score_months", lambda start=None: months)
    return months


def _toy(n: int = 40) -> dict[str, object]:
    """小さい最適化の問題（:func:`round10.solve_impact` の引数）。

    Args:
        n (int): 銘柄数。

    Returns:
        dict[str, object]: 引数。
    """
    rng = np.random.default_rng(1)
    names = pd.Index([f"n{i:02d}" for i in range(n)])
    expo = pd.DataFrame(rng.normal(size=(n, 2)), index=names, columns=["f1", "f2"])
    fcov = pd.DataFrame(
        [[0.02, 0.0], [0.0, 0.01]], index=["f1", "f2"], columns=["f1", "f2"]
    )
    return {
        "alpha": pd.Series(rng.normal(scale=0.05, size=n), index=names),
        "omega": pd.Series(0.3, index=names),
        "expo": expo,
        "fcov": fcov,
        "bench": pd.Series(1.0 / n, index=names),
        "pre": pd.Series(dtype=float),
        "tax": pd.Series(dtype=float),
        "kappa": pd.Series(0.05, index=names),
        "lam": 0.0,
        "cap": 0.2,
    }


def _te(w: pd.Series, p: dict[str, object]) -> float:
    """小さい問題での推定 TE。

    Args:
        w (pd.Series): ウェイト。
        p (dict[str, object]): :func:`_toy` の引数。

    Returns:
        float: 推定 TE（年率、小数）。
    """
    act = (w - p["bench"]).to_numpy()
    fv = p["expo"].to_numpy().T @ act
    var = fv @ p["fcov"].to_numpy() @ fv + float(((0.3 * act) ** 2).sum())
    return float(np.sqrt(var))


# ------------------------------------------------------------------ 期待リターンの係数


def test_shrink_known_uses_only_past() -> None:
    """判断月 t の係数は、t より後のリターンの月の傾きを変えても動かない。"""
    idx = pd.date_range("2010-01-31", periods=12, freq=ME)
    s = pd.Series(np.linspace(-0.1, 0.2, 12), index=idx)
    disp = pd.Series(np.linspace(0.08, 0.15, 12), index=idx)
    a = round11.shrink_known(s, idx, 0.024, 10.0, disp)
    s2, disp2 = s.copy(), disp.copy()
    s2.iloc[6:], disp2.iloc[6:] = 5.0, 9.0
    b = round11.shrink_known(s2, idx, 0.024, 10.0, disp2)
    assert a.iloc[:6].tolist() == b.iloc[:6].tolist()
    assert b.iloc[6] != a.iloc[6]


def test_shrink_known_weights_noisy_months_less() -> None:
    """ばらつきが 2 倍の月は 1/4 の重み。欠損の月は数えない。"""
    idx = pd.date_range("2010-01-31", periods=4, freq=ME)
    s = pd.Series([0.0, 0.0, 0.4, np.nan], index=idx)
    disp = pd.Series([0.1, 0.1, 0.2, 0.1], index=idx)
    out = round11.shrink_known(s, idx[2:], 0.0, 1.0, disp)
    assert out.iloc[0] == pytest.approx(0.4 * 0.25 / (1.0 + 2.25))
    assert out.iloc[1] == pytest.approx(0.4 * 0.25 / (1.0 + 2.25))
    plain = round11.shrink_known(s, idx[2:3], 0.0, 1.0)
    assert plain.iloc[0] == pytest.approx(0.4 / 4.0)


def test_expected_return_by_size_and_flag() -> None:
    """規模で傾きを変え、国有企業の項を足し、スコアの無い銘柄は z = 0 とする。"""
    i = pd.Index(["big", "small", "psu", "none"])
    out = round11.expected_return(
        pd.Series([1.0, 1.0, -1.0, np.nan], index=i),
        pd.Series({"small": True}),
        pd.Series({"psu": True}),
        pd.Series({"big": 0.03, "small": 0.06, "psu": -0.05}),
    )
    assert out.to_numpy() == pytest.approx([0.03, 0.06, -0.08, 0.0])


def test_slow_er_coefs_do_not_use_future_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2012 年より後のリターンを壊しても、2012 年までの係数は変わらない。"""
    s = _t014()
    a = round11.er_coefs(s)
    cut = pd.Timestamp("2012-12-31")
    broken = a15._returns().copy()
    broken.loc[broken.index > cut] = 0.5 * np.random.default_rng(0).normal(
        size=broken.loc[broken.index > cut].shape
    )
    monkeypatch.setattr(a15, "_returns", lambda: broken)
    round11.return_dispersion.cache_clear()
    try:
        b = round11.er_coefs(s)
    finally:
        round11.return_dispersion.cache_clear()
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
    assert not np.allclose(a.iloc[-1], b.iloc[-1])


# ------------------------------------------------------------------ 制約付きの最適化


def test_solver_respects_te_floor_and_no_buy() -> None:
    """推定 TE の上限・合計の下限・買わない銘柄の制約を守る。"""
    p = _toy()
    w0 = round10.solve_impact(**p, te_max=0.12)
    assert _te(w0, p) == pytest.approx(0.12, rel=1e-3)
    worst = p["alpha"].nsmallest(5).index
    best = p["alpha"].nlargest(3).index
    w = round10.solve_impact(**p, te_max=0.12, floor=(worst, 0.1), no_buy=best)
    assert _te(w, p) <= 0.12 * 1.001
    assert w0[worst].sum() < 0.05
    assert w[worst].sum() == pytest.approx(0.1, abs=1e-5)
    assert w[best].max() < 1e-6
    assert w.sum() == pytest.approx(1.0)


def test_no_buy_equals_never_worth_buying() -> None:
    """買わない銘柄が多くてもインパクト入りで解けて、期待リターンを極端に低くした解と一致する。

    買いを = 0 と縛る書き方では、べき錐の端に張り付いて解けない月があった（t063・t064 の診断）。
    """
    p = _toy()
    names = p["alpha"].index
    ban, held = names[::4], names[1::4]
    p["pre"] = pd.Series(1.0 / len(held), index=held)
    p["tax"] = pd.Series(0.02, index=held)
    p["kappa"] = pd.Series(np.geomspace(0.01, 3.0, len(names)), index=names)
    w = round10.solve_impact(**p, te_max=0.1, no_buy=ban)
    low = p["alpha"].copy()
    low[ban] = -10.0
    ref = round10.solve_impact(**{**p, "alpha": low}, te_max=0.1)
    assert w[ban].max() < 1e-6
    assert (w - ref).abs().max() < 1e-4


def test_solve_with_te_does_not_hide_numeric_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """数値の失敗では TE の上限を緩めず、そのまま投げる。

    Args:
        monkeypatch (pytest.MonkeyPatch): 差し替え用。
    """
    tried: list[float] = []

    def stuck(te_max: float, **_: object) -> pd.Series:
        tried.append(te_max)
        raise RuntimeError("数値の失敗")

    monkeypatch.setattr(round11, "solve_impact", stuck)
    with pytest.raises(RuntimeError, match="数値の失敗"):
        round11._solve_with_te(0.1)
    assert tried == [0.1]


def test_solve_with_te_relaxes_when_infeasible() -> None:
    """1 銘柄の上限のせいで TE の上限に届かないときは、解けるまで上限を緩めて、その値を返す。"""
    p = _toy()
    p["bench"] = pd.Series(0.0, index=p["bench"].index)
    p["bench"].iloc[0] = 1.0
    p["cap"] = 0.5
    tightest = _te(
        round10.solve_impact(**{**p, "alpha": p["alpha"] * 0, "lam": 50.0}), p
    )
    w, used = round11._solve_with_te(tightest * 0.9, **p)
    assert used > tightest * 0.9
    assert _te(w, p) <= used * 1.001


def test_slow_er_build_reproduces_t057(monkeypatch: pytest.MonkeyPatch) -> None:
    """t057 の期待リターン・λ = 4・下限なしなら、保存済みの t057 と一致する。"""
    months = _short_months(monkeypatch, 18)
    spec = round11.ErSpec(form="ic", lam=4.0, psu_floor=None)
    w, _ = round11.er_build(_t014(), spec)
    old = _saved("t057").loc[months]
    cols = w.columns.union(old.columns)
    gap = w.reindex(columns=cols).fillna(0) - old.reindex(columns=cols).fillna(0)
    assert float(gap.abs().to_numpy().max()) < 1e-9


def test_slow_er_build_keeps_te_and_psu_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """推定 TE は相手以下、国有企業の合計は BM の半分以上、上限 3% を守る。"""
    months = _short_months(monkeypatch, 18)
    ref = round11.te_path(_saved("t032").loc[months])
    w, log = round11.er_build(_t014(), round11.ErSpec(aum=25e6), ref)
    assert (log["ex_ante_te"] <= log["te_max"] * 1.01).all()
    assert (log["te_max"] <= ref * 1.0001).all()
    assert (log["psu_w"] >= 0.5 * log["psu_bm"] - 1e-3).all()
    assert float(w.max().max()) <= 0.03 + 1e-6
    te = round11.te_path(w)
    assert te.to_numpy() == pytest.approx(log["ex_ante_te"].to_numpy(), rel=0.02)


# ------------------------------------------------------------------ 運用額と判定


def test_slow_scaled_aum_averages_to_target() -> None:
    """売買代金に比例する運用額は、2021 年の平均で指定の額になり、昔は小さい。"""
    a = round11.scaled_aum(250e6)
    assert a.loc["2021"].mean() == pytest.approx(250e6)
    assert a.loc["2009"].mean() < 250e6


def _ev(x: pd.Series) -> Evaluation:
    """月次の超過だけを持つ評価。

    Args:
        x (pd.Series): 税後超過（月次）。

    Returns:
        Evaluation: 指標は最小限。
    """
    m = float(x.loc[config.EVAL_START : config.DEV_END].mean() * 1200)
    keys = ("dev_te", "dev_turnover", "dev_tax_drag_rs")
    metrics = {
        "dev_at_excess_rs": m,
        "dev_at_excess_rs_liq": m - 0.1,
        **{k: 1.0 for k in keys},
    }
    return Evaluation(
        "x", metrics, pd.DataFrame({"at_excess_rs": x}), {}, pd.DataFrame()
    )


def test_paired_slot_subtracts_impact(monkeypatch: pytest.MonkeyPatch) -> None:
    """控除後の差 = 超過の差 − インパクトの差。係数半分・期末の税・5,000 万ドルの扱いも確かめる。"""
    idx = pd.date_range("2009-01-31", "2021-12-31", freq=ME)
    new, base = pd.Series(0.004, index=idx), pd.Series(0.003, index=idx)
    monkeypatch.setattr(
        round11,
        "impact_path",
        lambda w, aum: pd.Series(w.iloc[0, 0] * aum / 50e6, index=idx),
    )
    w_new, w_base = pd.DataFrame([[0.001]]), pd.DataFrame([[0.0005]])
    r = round11.paired_slot(_ev(new), _ev(base), w_new, w_base, 100e6)
    assert r["net"] == pytest.approx((0.004 - 0.002) * 1200)
    assert r["diff"] == pytest.approx((0.001 - 0.001) * 1200, abs=1e-9)
    assert r["diff_cost"] == pytest.approx((0.001 - 0.0005) * 1200)
    assert r["diff_liq"] == pytest.approx(r["diff"], abs=1e-9)
    g = round11.paired_slot(_ev(new), _ev(base), w_new, w_base, None)
    assert g["diff"] == pytest.approx(1.2)
    assert g["diff_cost"] == pytest.approx((0.001 - 0.0005) * 1200)
    assert g["impact"] == pytest.approx(0.0)


def test_diff_stats_after_start_ignores_first_two_months() -> None:
    """2009 年 1〜2 月だけで勝っている差は、``from_2009_03`` では消える。"""
    idx = pd.date_range("2009-01-31", "2021-12-31", freq=ME)
    d = pd.Series(0.0, index=idx)
    d.iloc[:2] = 0.1
    r = round11.diff_stats(d)
    assert r["diff"] > 1.0
    assert r["from_2009_03"] == pytest.approx(0.0)
    assert r["drop_best3"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "change",
    [
        {"diff_t": 0.9},
        {"wins": 1},
        {"diff_liq": -0.1},
        {"diff_cost": -0.1},
        {"from_2009_03_t": 0.9},
    ],
)
def test_decide_e_each_condition_blocks(change: dict[str, float]) -> None:
    """どの条件も、1 つ外れるだけで不採用になる。

    Args:
        change (dict[str, float]): 本命の値のうち、条件を外すもの。
    """
    m = {
        "net": 3.0,
        "net_base": 2.0,
        "diff": 1.0,
        "diff_t": 1.5,
        "wins": 2,
        "diff_liq": 0.5,
        "diff_cost": 0.2,
        "from_2009_03": 0.8,
        "from_2009_03_t": 1.2,
    }
    ok = pd.DataFrame({"diff": [0.5] * 9})
    assert round11.decide_e(m, ok, ok, 0.1)["adopted"]
    assert not round11.decide_e({**m, **change}, ok, ok, 0.1)["adopted"]
    assert not round11.decide_e(m, ok, ok, -0.1)["adopted"]
    one_bad = ok.copy()
    one_bad.iloc[0] = -0.1
    assert round11.decide_e(m, one_bad, ok, None)["adopted"]
    assert not round11.decide_e(m, ok, one_bad, None)["adopted"]
