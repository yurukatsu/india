"""第 10 ラウンドの部品のテスト（置き換え、インパクトの最適化、サイズの局面、コーヒーカン、バギング、族 (d)）。

実行: ``uv run pytest auto_research/tests/test_round10.py``。実データで組み直すものは ``slow_`` で始まる名前に
してあるので、``-k slow_`` と ``-k "not slow_"`` に分けて同時に走らせると速い。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import config, data, ensemble, round8, round10
from auto_research.common.evaluate import impact_series
from auto_research.common.taxbuild import SwapRule, swap_entries, tax_build

ME = pd.offsets.MonthEnd()
RULE = SwapRule(pd.DataFrame(), pd.DataFrame())


def _t014() -> pd.DataFrame:
    """t014 の本命スコア（キャッシュ済み）。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア。
    """
    from auto_research.t014_linear_tree_blend.run import scores

    return scores()["main"]


def _short_months(monkeypatch: pytest.MonkeyPatch, n: int = 18) -> pd.DatetimeIndex:
    """組む月を最初の ``n`` か月に絞る（実データのテストを速くする）。

    Args:
        monkeypatch (pytest.MonkeyPatch): 差し替え用。
        n (int): 月数。

    Returns:
        pd.DatetimeIndex: 絞った月。
    """
    months = data.score_months()[:n]
    monkeypatch.setattr(data, "score_months", lambda start=None: months)
    return months


# ------------------------------------------------------------------ 置き換え


def test_swap_only_same_group_and_not_held() -> None:
    """代わりは同じ業種・印なし・未保有・下限以上のうち、順位の最も高い 1 社。"""
    pct = pd.Series({"p": 0.95, "a": 0.92, "b": 0.8, "c": 0.4, "d": 0.99})
    grp = pd.Series({"p": 1, "a": 1, "b": 1, "c": 1, "d": 2})
    flag = pd.Series({"p": True})
    held = pd.Index(["a"])
    out, log = swap_entries(
        pct, pd.Index(["p", "a", "d"]), held, flag, grp, set(), RULE, 0.7, 1
    )
    assert log == [("p", "b")]
    assert sorted(out) == ["a", "b", "d"]


def test_swap_once_per_slot() -> None:
    """同じ組入では 1 回しか置き換えず、順位が売りの基準を割ったら次の組入で置き換えられる。"""
    grp = pd.Series({"p": 1, "a": 1, "b": 1})
    flag = pd.Series({"p": True})
    slots: set[str] = set()
    pct = pd.Series({"p": 0.95, "a": 0.8, "b": 0.75})
    none = pd.Index([])
    _, log1 = swap_entries(pct, pd.Index(["p"]), none, flag, grp, slots, RULE, 0.7, 0)
    held = pd.Index(["a"])
    _, log2 = swap_entries(pct, pd.Index(["p"]), held, flag, grp, slots, RULE, 0.7, 0)
    low = pd.Series({"p": 0.6, "a": 0.8, "b": 0.75})
    swap_entries(low, none, held, flag, grp, slots, RULE, 0.7, 0)
    _, log3 = swap_entries(pct, pd.Index(["p"]), held, flag, grp, slots, RULE, 0.7, 0)
    assert (log1, log2, log3) == ([("p", "a")], [], [("p", "b")])


def test_swap_keeps_held_flagged_and_fills_unflagged() -> None:
    """保有中の印付きは残し、足りない分は印の無い銘柄だけで埋める。``replace=False`` は買わないだけ。"""
    pct = pd.Series({"p": 0.95, "q": 0.9, "a": 0.6, "b": 0.55})
    grp = pd.Series({"p": 1, "q": 1, "a": 2, "b": 2})
    flag = pd.Series({"p": True, "q": True})
    rule = SwapRule(pd.DataFrame(), pd.DataFrame(), replace=False)
    out, log = swap_entries(
        pct, pd.Index(["p", "q"]), pd.Index(["q"]), flag, grp, set(), rule, 0.7, 2
    )
    assert log == []
    assert sorted(out) == ["a", "q"]


def test_slow_swap_without_flags_is_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """印が 1 つも無ければ、置き換えの規則を付けても元の組み方と一致する。"""
    _short_months(monkeypatch, 24)
    s = _t014()
    empty = pd.DataFrame(False, index=s.index, columns=s.columns)
    a, _ = tax_build(s)
    b, log = tax_build(s, swap=SwapRule(empty, empty.astype(float)))
    pd.testing.assert_frame_equal(a, b)
    assert float(log["swapped"].sum()) == 0.0


# ------------------------------------------------------------------ インパクトの最適化


def test_calibrated_ic_uses_only_known_months() -> None:
    """判断月 t の IC は、形成月 t 以降の傾きを変えても動かない。"""
    idx = pd.date_range("2010-01-31", periods=12, freq=ME)
    s = pd.Series(np.linspace(0.0, 0.2, 12), index=idx)
    a = round10.calibrated_ic(s, idx)
    s2 = s.copy()
    s2.iloc[6:] = 5.0
    b = round10.calibrated_ic(s2, idx)
    assert a.iloc[:7].tolist() == b.iloc[:7].tolist()
    assert b.iloc[7] > a.iloc[7]
    assert a.iloc[0] == pytest.approx(0.08)


def test_realized_slopes_recovers_ic(monkeypatch: pytest.MonkeyPatch) -> None:
    """リターンが ``IC × ω × z / 12`` ちょうどなら、傾きは IC に一致する。"""
    months = pd.date_range("2010-01-31", periods=3, freq=ME)
    names = [f"n{i}" for i in range(60)]
    rng = np.random.default_rng(0)
    pct = pd.DataFrame(rng.random((3, 60)), index=months, columns=names)
    vol = pd.DataFrame(0.2 + 0.3 * rng.random((3, 60)), index=months, columns=names)
    rtn = pd.DataFrame(0.0, index=months, columns=names)
    for s in months[:2]:
        om = round10._shrunk_omega(vol.loc[s])
        x = round8.alpha_from_pct(pct.loc[s], om, 0.12) / 12.0
        rtn.loc[s + ME] = 0.01 + x
    monkeypatch.setattr(round10, "cs_pct", lambda x: x)
    monkeypatch.setattr(round10, "resid_vol", lambda: vol)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": rtn)
    monkeypatch.setattr(data, "score_months", lambda start=None: months)
    out = round10.realized_slopes(pct)
    assert list(out.index) == list(months[:2])
    assert out.to_numpy() == pytest.approx([0.12, 0.12])


def test_impact_coef_matches_evaluation() -> None:
    """係数 × 売買ウェイト^1.5 が、評価のインパクト（上限に当たらない売買）と一致する。"""
    t = pd.Timestamp("2015-06-30")
    names = data.members().columns[data.members().loc[t].to_numpy()][:40]
    w = pd.DataFrame(
        [np.zeros(40), np.full(40, 0.0002)], index=[t - ME, t], columns=names
    )
    pre = pd.DataFrame(0.0, index=w.index, columns=names)
    got = impact_series(w, pre, aum_usd=250e6)["impact"].loc[t]
    k = round10.impact_coef(t, names, 250e6)
    cost = k * 0.0002**1.5
    assert (cost / 0.0002 < config.IMPACT_CAP).all()
    assert float(cost.sum()) == pytest.approx(float(got), rel=1e-9)


def _toy(seed: int = 0, n: int = 60) -> dict[str, object]:
    """最適化の小さい問題を作る。

    Args:
        seed (int): 乱数種。
        n (int): 銘柄数。

    Returns:
        dict[str, object]: :func:`round10.solve_impact` の引数（``kappa``・``lam``・``cap`` 以外）。
    """
    rng = np.random.default_rng(seed)
    names = pd.Index([f"n{i:02d}" for i in range(n)])
    a = rng.normal(size=(5, 5))
    pre = pd.Series(1.0 / 40, index=names[:40])
    return {
        "alpha": pd.Series(rng.normal(size=n) * 0.05, index=names),
        "omega": pd.Series(0.2 + 0.2 * rng.random(n), index=names),
        "expo": pd.DataFrame(rng.normal(size=(n, 5)), index=names, columns=range(5)),
        "fcov": pd.DataFrame(a @ a.T * 1e-3, index=range(5), columns=range(5)),
        "bench": pd.Series(rng.dirichlet(np.ones(n)), index=names),
        "pre": pre,
        "tax": pd.Series(0.05 * rng.random(40), index=names[:40]),
    }


def test_solver_matches_t043_without_impact() -> None:
    """インパクトを入れず、損のロットが無ければ、t043 の最適化と同じ解になる。"""
    p = _toy()
    new = round10.solve_impact(**p, kappa=None, lam=8.0, cap=0.05)  # type: ignore[arg-type]
    old = round8.optimize_weights(**p, spec=round8.OptSpec(lam=8.0, cap=0.05))  # type: ignore[arg-type]
    assert (new - old).abs().max() < 1e-4


def _objective(
    w: pd.Series, p: dict[str, object], kappa: pd.Series, lam: float
) -> float:
    """目的関数の値（小数の単位）を、売買を差し引きで数えて直接計算する。

    Args:
        w (pd.Series): ウェイト。
        p (dict[str, object]): :func:`_toy` の結果。
        kappa (pd.Series): インパクトの係数。
        lam (float): 能動分散の重み。

    Returns:
        float: 目的関数の値。
    """
    names = p["alpha"].index  # type: ignore[union-attr]
    pre = p["pre"].reindex(names).fillna(0.0)  # type: ignore[union-attr]
    tax = p["tax"].reindex(names).fillna(0.0)  # type: ignore[union-attr]
    act = w - p["bench"]  # type: ignore[operator]
    f = p["expo"].to_numpy().T @ act.to_numpy()  # type: ignore[union-attr]
    risk = float(f @ p["fcov"].to_numpy() @ f + ((p["omega"] * act) ** 2).sum())  # type: ignore[union-attr,operator]
    d = w - pre
    buy, sell = d.clip(lower=0), (-d).clip(lower=0)
    cost = 0.0015 * buy.sum() + ((0.0025 + tax) * sell).sum()
    cost += float((kappa * (buy**1.5 + sell**1.5)).sum())
    return float((p["alpha"] * w).sum()) - lam * risk - float(cost)  # type: ignore[operator]


def test_solver_is_optimal_with_impact() -> None:
    """解の目的関数の値が、動かした候補（実行可能な点）のどれよりも高い。"""
    p = _toy(1)
    names = p["alpha"].index  # type: ignore[union-attr]
    rng = np.random.default_rng(2)
    kappa = pd.Series(rng.lognormal(-1.0, 1.0, len(names)), index=names)
    w = round10.solve_impact(**p, kappa=kappa, lam=4.0, cap=0.05)  # type: ignore[arg-type]
    best = _objective(w, p, kappa, 4.0)
    pre = p["pre"].reindex(names).fillna(0.0)  # type: ignore[union-attr]
    for _ in range(300):
        other = pd.Series(rng.dirichlet(np.ones(len(names)) * 0.5), index=names)
        target = other if rng.random() < 0.5 else pre
        x = w + rng.choice([1e-3, 1e-2, 0.1]) * (target - w)
        if x.max() <= 0.05 and x.min() >= 0:
            assert _objective(x, p, kappa, 4.0) <= best + 1e-7
    free = round10.solve_impact(**p, kappa=None, lam=4.0, cap=0.05)  # type: ignore[arg-type]
    assert (w - pre).abs().sum() < (free - pre).abs().sum()


def test_loss_tax_floor_stops_wash_trades() -> None:
    """大きな含み損があっても、売って買い直す見かけの得で保有を減らさない（税 −0.4% と同じ解になる）。"""
    p = _toy(3)
    small = {**p, "tax": pd.Series(-0.004, index=p["pre"].index)}  # type: ignore[union-attr]
    big = {**p, "tax": pd.Series(-0.10, index=p["pre"].index)}  # type: ignore[union-attr]
    a = round10.solve_impact(**small, kappa=None, lam=8.0, cap=0.05)  # type: ignore[arg-type]
    b = round10.solve_impact(**big, kappa=None, lam=8.0, cap=0.05)  # type: ignore[arg-type]
    assert (a - b).abs().max() < 1e-5


def test_slow_impact_build_no_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    """判断月より後のリターンを変えても、その月までのウェイトは変わらない。"""
    months = _short_months(monkeypatch, 14)
    s = _t014()
    w1, _ = round10.impact_build(s)
    orig = data.returns("rtn")
    cut = months[9]
    changed = orig.copy()
    late = changed.index > cut
    changed.loc[late] = changed.loc[late] * -1.0 + 0.05
    monkeypatch.setattr(
        data, "returns", lambda kind="rtn": changed if kind == "rtn" else orig
    )
    w2, _ = round10.impact_build(s)
    cols = w1.columns.union(w2.columns)
    a = w1.reindex(columns=cols).fillna(0.0)
    b = w2.reindex(columns=cols).fillna(0.0)
    assert (a.loc[:cut] - b.loc[:cut]).abs().to_numpy().max() < 1e-9
    assert (a.loc[months[-1]] - b.loc[months[-1]]).abs().max() > 1e-6


# ------------------------------------------------------------------ サイズの局面


def test_slow_regime_without_headwind_is_t014(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """逆風の月が無ければ、t014 の組み方と一致する。"""
    months = _short_months(monkeypatch, 36)
    s = _t014()
    a, _ = tax_build(s)
    b, log = round10.regime_build(s, pd.Series(False, index=months))
    pd.testing.assert_frame_equal(a, b)
    c, log_c = round10.regime_build(s, pd.Series(True, index=months))
    size = data.monthly("size")
    first = c.iloc[0][c.iloc[0] > 0].index
    big = size.loc[months[0]].reindex(first) <= 2
    assert float(log["n_big_slot"].max()) == 0.0
    # 逆風なら最初の月は大型・中型から埋める（足りない分だけ小型）
    assert int(big.sum()) >= min(30, int((size.loc[months[0]] <= 2).sum()) // 6)
    assert log_c["small_w"].iloc[-1] < log["small_w"].iloc[-1]


def test_size_headwind_no_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    """ある月より後のリターンを変えても、その月までの局面は変わらない。"""
    round10.size_headwind.cache_clear()
    a = round10.size_headwind(12)
    orig = data.returns("rtn")
    cut = pd.Timestamp("2014-06-30")
    rng = np.random.default_rng(0)
    changed = orig.copy()
    late = changed.index > cut
    changed.loc[late] = rng.normal(0, 0.1, changed.loc[late].shape)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": changed)
    round10.size_headwind.cache_clear()
    b = round10.size_headwind(12)
    round10.size_headwind.cache_clear()
    assert a.loc[:cut].equals(b.loc[:cut])
    assert not a.loc[cut:].equals(b.loc[cut:])


# ------------------------------------------------------------------ コーヒーカン


def test_coffee_share_counts_only_available_years() -> None:
    """データの無い回は分母に入れない。どちらかの条件が欠けた回も数えない。"""
    idx = pd.date_range("2010-01-31", periods=25, freq=ME)
    q = pd.DataFrame({"a": 0.2, "b": 0.2, "c": np.nan}, index=idx)
    g = pd.DataFrame({"a": 12.0, "b": 12.0, "c": 12.0}, index=idx)
    g.loc[idx[12], "a"] = 5.0
    g.loc[idx[0], "b"] = np.nan
    share, n = round10.coffee_share(q, g)
    last = idx[-1]
    assert n.loc[last].tolist() == [3.0, 2.0, 0.0]
    assert share.loc[last, "a"] == pytest.approx(2 / 3)
    assert share.loc[last, "b"] == 1.0
    assert np.isnan(share.loc[last, "c"])


# ------------------------------------------------------------------ 多数のモデル


def test_block_weights_keep_whole_blocks() -> None:
    """抽出回数は塊の中で同じで、合計は（端数の無いとき）月数に等しい。"""
    m = pd.date_range("2004-01-31", periods=60, freq=ME)
    w = ensemble.block_weights(m, np.random.default_rng(1), 6)
    by_block = w.to_numpy().reshape(10, 6)
    assert (by_block == by_block[:, :1]).all()
    assert w.sum() == 60
    assert (w == 0).any() and (w >= 2).any()


def test_forecast_stats_flags_disagreement() -> None:
    """モデルの意見が割れる銘柄ほど標準偏差が大きい。"""
    i = pd.MultiIndex.from_product(
        [[pd.Timestamp("2020-01-31")], list("abcd")], names=["month", "bid"]
    )
    p = pd.DataFrame({0: [0.0, 1.0, 2.0, 3.0], 1: [0.0, 1.0, 3.0, 2.0]}, index=i)
    mean, sd = ensemble.forecast_stats(p)
    assert sd.iloc[0]["a"] == pytest.approx(0.0)
    assert sd.iloc[0]["c"] > 0.5
    assert mean.iloc[0]["c"] == pytest.approx(mean.iloc[0]["d"])


# ------------------------------------------------------------------ 族 (d) の判定


@pytest.mark.parametrize(
    ("change", "adopted"),
    [
        ({}, True),
        ({"diff_t": 0.9}, False),
        ({"wins": 1.0}, False),
        ({"diff_liq": -0.1}, False),
        ({"diff_half": -0.1}, False),
    ],
)
def test_decide_d_needs_every_condition(
    change: dict[str, float], adopted: bool
) -> None:
    """4 つの条件のどれか 1 つでも欠ければ不採用。"""
    m = {
        "net": 3.0,
        "net_base": 1.6,
        "diff": 1.4,
        "diff_t": 2.0,
        "wins": 3.0,
        "diff_liq": 1.0,
        "diff_half": 0.5,
        **change,
    }
    rob = pd.DataFrame({"diff": [1.0] * 7 + [-0.1] * 2})
    assert round10.decide_d(m, rob, 7)["adopted"] is adopted
    assert round10.decide_d(m, rob, 8)["adopted"] is False


def test_solver_falls_back_when_default_fails(monkeypatch) -> None:
    """既定の設定が数値の失敗で止まっても、次の設定で同じ解になる。"""
    import cvxpy as cp

    names = pd.Index(list("abcdef"))
    rng = np.random.default_rng(1)
    alpha = pd.Series(rng.normal(0, 0.05, 6), index=names)
    omega = pd.Series(0.3, index=names)
    expo = pd.DataFrame(rng.normal(0, 1, (6, 2)), index=names, columns=["f", "g"])
    fcov = pd.DataFrame(np.eye(2) * 0.01, index=["f", "g"], columns=["f", "g"])
    bench = pd.Series(1 / 6, index=names)
    pre = pd.Series({"a": 0.5, "b": 0.5})
    tax = pd.Series({"a": 0.02, "b": -0.01})
    kappa = pd.Series(0.5, index=names)
    args = (alpha, omega, expo, fcov, bench, pre, tax, kappa, 4.0, 0.4)
    want = round10.solve_impact(*args)
    real, calls = cp.Problem.solve, []

    def flaky(self: cp.Problem, *a: object, **k: object) -> float:
        calls.append(k)
        if len(calls) == 1:
            raise cp.error.SolverError("数値の失敗")
        return real(self, *a, **k)

    monkeypatch.setattr(cp.Problem, "solve", flaky)
    got = round10.solve_impact(*args)
    assert len(calls) == 2
    pd.testing.assert_series_equal(got, want, atol=1e-6)
