"""第 8 ラウンドの部品のテスト（最適化、ボラティリティでの大きさ、学習の重み、単調性の符号、新規上場の拒否）。

実行: ``uv run pytest auto_research/tests/test_round8.py``（合成データだけなので数秒）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import round8

ME = pd.offsets.MonthEnd()


def _problem(n: int = 40, k: int = 3, seed: int = 0) -> dict[str, object]:
    """小さな最適化の問題を作る。

    Args:
        n (int): 銘柄数。
        k (int): 因子数。
        seed (int): 乱数の種。

    Returns:
        dict[str, object]: :func:`round8.optimize_weights` の引数。
    """
    rng = np.random.default_rng(seed)
    names = pd.Index([f"s{i:02d}" for i in range(n)])
    return {
        "alpha": pd.Series(rng.normal(0.0, 0.02, n), index=names),
        "omega": pd.Series(0.3, index=names),
        "expo": pd.DataFrame(rng.normal(0.0, 1.0, (n, k)), index=names),
        "fcov": pd.DataFrame(np.eye(k) * 0.01),
        "bench": pd.Series(1.0 / n, index=names),
        "pre": pd.Series(dtype=float),
        "tax": pd.Series(dtype=float),
    }


def test_optimizer_constraints() -> None:
    """解は非負・合計 1・上限以下で、α の高い銘柄ほど重い。"""
    p = _problem()
    w = round8.optimize_weights(**p, spec=round8.OptSpec(lam=2.0, cap=0.05))
    assert w.min() >= -1e-9
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.05 + 1e-6
    a = p["alpha"]
    assert w[a.nlargest(5).index].mean() > w[a.nsmallest(5).index].mean()


def test_optimizer_tax_keeps_winner() -> None:
    """含み益の大きい保有は、税の項があると売られにくい。"""
    p = _problem(seed=1)
    a = p["alpha"].copy()
    loser = a.idxmin()
    a[loser] = -0.01
    p["alpha"] = a
    p["pre"] = pd.Series({loser: 0.03, a.idxmax(): 0.97})
    p["tax"] = pd.Series({loser: 0.2, a.idxmax(): 0.0})
    spec_tax = round8.OptSpec(lam=2.0, cap=1.0, tax=True)
    spec_no = round8.OptSpec(lam=2.0, cap=1.0, tax=False)
    w_tax = round8.optimize_weights(**p, spec=spec_tax)
    w_no = round8.optimize_weights(**p, spec=spec_no)
    assert w_tax[loser] > w_no[loser] + 1e-4


def test_alpha_from_pct_monotone() -> None:
    """パーセンタイルが高いほど α が大きく、平均はほぼ 0。"""
    pct = pd.Series(np.linspace(0.01, 0.99, 50))
    a = round8.alpha_from_pct(pct, pd.Series(0.3, index=pct.index), 0.08)
    assert a.is_monotonic_increasing
    assert abs(a.mean()) < 1e-9


def test_recency_weight_half_life() -> None:
    """最後の形成月が 1、半減期だけ前が 0.5。"""
    idx = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2010-01-31"), "a"),
            (pd.Timestamp("2012-01-31"), "a"),
            (pd.Timestamp("2015-01-31"), "b"),
        ],
        names=["month", "bid"],
    )
    w = round8.recency_weight(60)(pd.Series([0.1, 0.2, 0.3], index=idx))
    assert w.tolist() == pytest.approx([0.5, 0.5 ** (36 / 60), 1.0])


def test_monotone_signs_planted() -> None:
    """目的変数と正・負に相関する特徴量に符号が付き、雑音には付かない。"""
    rng = np.random.default_rng(0)
    months = pd.date_range("2005-01-31", periods=60, freq=ME)
    rows = []
    for m in months:
        for i in range(50):
            rows.append((m, f"s{i}"))
    idx = pd.MultiIndex.from_tuples(rows, names=["month", "bid"])
    n = len(idx)
    y = pd.Series(rng.normal(size=n), index=idx)
    X = pd.DataFrame(
        {
            "pos": y.to_numpy() + rng.normal(scale=1.0, size=n),
            "neg": -y.to_numpy() + rng.normal(scale=1.0, size=n),
            "noise": rng.normal(size=n),
        },
        index=idx,
    )
    assert round8.monotone_signs(X, y, 3, 3.0) == [1, -1, 0]


def test_listing_veto_caps_young(monkeypatch: pytest.MonkeyPatch) -> None:
    """上場 24 か月未満だけが 0.85 に抑えられる。"""
    idx = pd.date_range("2015-01-31", periods=2, freq=ME)
    score = pd.DataFrame(
        {"old": [1.0, 1.0], "young": [2.0, 2.0], "mid": [0.0, 0.0]}, index=idx
    )
    age = pd.DataFrame(
        {"old": [999.0, 999.0], "young": [5.0, 6.0], "mid": [3.0, 4.0]}, index=idx
    )
    monkeypatch.setattr(round8, "listing_age", lambda: age)
    monkeypatch.setattr(round8, "cs_pct", lambda s: s.rank(axis=1, pct=True))
    out = round8.listing_veto(score, 24)
    assert out["young"].tolist() == [0.85, 0.85]
    assert out["old"].tolist() == pytest.approx([2 / 3, 2 / 3])
    assert out["mid"].tolist() == pytest.approx([1 / 3, 1 / 3])


def test_inverse_vol_sizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """ボラティリティの低い銘柄ほど大きく、合計 1、欠損は中央値で埋める。"""
    t = pd.Timestamp("2015-01-31")
    vol = pd.DataFrame({"a": [0.2], "b": [0.4], "c": [np.nan]}, index=[t])
    monkeypatch.setattr(round8, "total_vol", lambda: vol)
    w = round8.inverse_vol_sizer(1.0)(pd.Index(["a", "b", "c"]), t)
    assert w.sum() == pytest.approx(1.0)
    assert w["a"] == pytest.approx(2 * w["b"])
    assert w["c"] == pytest.approx(w["a"] * 0.2 / 0.3)


def test_optimizer_te_cap() -> None:
    """TE の上限を付けると、事前の TE が上限以下に収まり、上限が緩いほど α が高い。"""
    p = _problem(seed=2)
    out = {}
    for te in (0.02, 0.05):
        w = round8.optimize_weights(**p, spec=round8.OptSpec(cap=0.2, te_max=te))
        act = (w - p["bench"]).to_numpy()
        X = p["expo"].to_numpy()
        fv = X.T @ act
        te2 = (
            fv @ p["fcov"].to_numpy() @ fv + ((p["omega"].to_numpy() * act) ** 2).sum()
        )
        assert np.sqrt(te2) <= te + 1e-4
        out[te] = float((p["alpha"] * w).sum())
    assert out[0.05] > out[0.02]
