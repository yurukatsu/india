"""第 5 ラウンドで加えた組み方の部品のテスト（資金の作り方、組み直す頻度、袖の合成）。

実行: ``uv run pytest auto_research/tests/test_round5.py``（合成データだけなので数秒）。
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd
import pytest

from auto_research.common import data
from auto_research.common.portfolio import (
    LotBook,
    _Lot,
    enforce_cap,
    hysteresis_portfolio,
    select_hysteresis,
)
from auto_research.common.taxbuild import (
    RATE_LONG,
    RATE_SHORT,
    combine_sleeves,
    first_lot_cost,
    fund,
    select_with_keep,
    tax_build,
)

ME = pd.offsets.MonthEnd()


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    n_months: int = 30,
    n_names: int = 120,
    seed: int = 0,
    noise: float = 0.6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """合成のスコア・リターン・ユニバースに差し替える。

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest の差し替え。
        n_months (int): 月数。
        n_names (int): 銘柄数。
        seed (int): 乱数の種。
        noise (float): 月ごとのスコアの揺れの大きさ（持続する部分は 1）。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: スコアとリターン（月末 × 銘柄）。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-31", periods=n_months, freq=ME)
    cols = [f"s{i:03d}" for i in range(n_names)]
    base = rng.normal(size=n_names)
    score = pd.DataFrame(
        base + noise * rng.normal(size=(n_months, n_names)), index=idx, columns=cols
    )
    rtn = pd.DataFrame(
        rng.normal(0.01, 0.08, (n_months, n_names)), index=idx, columns=cols
    )
    mem = pd.DataFrame(True, index=idx, columns=cols)
    mem.iloc[10:, :5] = False  # 途中でユニバースから外れる銘柄
    monkeypatch.setattr(data, "score_months", lambda start=None: idx)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": rtn)
    monkeypatch.setattr(data, "members", lambda: mem)
    return score, rtn


def test_default_matches_hysteresis(monkeypatch: pytest.MonkeyPatch) -> None:
    """規則を使わない設定は、t014 の組み方（0.90 / 0.70、ドリフト）と完全に一致する。"""
    score, _ = _patch(monkeypatch)
    a = hysteresis_portfolio(score, enter=0.9, exit=0.7, rebalance="drift")
    b, log = tax_build(score)
    pd.testing.assert_frame_equal(a, b.reindex(columns=a.columns).fillna(0.0))
    assert log["short"].sum() == 0 and log["off"].sum() == 0


def test_select_with_keep_empty_matches() -> None:
    """残す銘柄が無ければ select_hysteresis と同じで、残す銘柄は順位が低くても残る。"""
    rng = np.random.default_rng(1)
    pct = pd.Series(rng.random(80), index=[f"x{i}" for i in range(80)])
    held = pd.Index(pct.index[::3])
    a = select_hysteresis(pct, held, 0.9, 0.7, min_n=30)
    b = select_with_keep(pct, held, 0.9, 0.7, pd.Index([]), min_n=30)
    assert a.equals(b)
    low = pct[held][pct[held] < 0.3].index[:2]
    c = select_with_keep(pct, held, 0.9, 0.7, low, min_n=30)
    assert set(low) <= set(c)


def test_fund_trims_in_order_down_to_floor() -> None:
    """足りない分を鍵の小さい順に、目標の 50% まで切り詰めて作る。"""
    tgt = pd.Series(0.2, index=list("abcde"))
    pre = pd.Series({"a": 0.5, "b": 0.25, "c": 0.25})  # 売却で空いた分は 0
    order = pd.Series({"a": 0.05, "b": -0.02, "c": 0.01})
    w, short = fund(tgt, pre, order)
    # 新規 2 銘柄 × 目標 0.2 × 0.25 = 0.10 が足りない。b（損）→ c → a の順、下限は 0.10
    assert short == pytest.approx(0.10)
    assert w["b"] == pytest.approx(0.15) and w["c"] == pytest.approx(0.25)
    assert w["d"] == pytest.approx(0.05) and w["e"] == pytest.approx(0.05)
    assert w.sum() == pytest.approx(1.0)
    w2, _ = fund(tgt, pre, pd.Series({"a": 0.0, "b": 1.0, "c": 2.0}))
    assert w2["a"] == pytest.approx(0.4) and w2["b"] == pytest.approx(0.25)


def test_fund_no_shortage_or_no_room() -> None:
    """資金が足りている月は None、切り詰められる量が足りない月は (None, nan)。"""
    tgt = pd.Series(0.25, index=list("abcd"))
    w, s = fund(tgt, pd.Series({"a": 0.3, "b": 0.3, "c": 0.3}), pd.Series(dtype=float))
    assert w is None and s == 0.0  # 空いた 0.1 ≥ 0.25 × 0.25
    w, s = fund(
        tgt,
        pd.Series({"a": 0.34, "b": 0.33, "c": 0.33}),
        pd.Series(dtype=float),
        floor=1.4,
    )
    assert w is None and np.isnan(s)


def test_first_lot_cost_rates() -> None:
    """先頭のロットの税: 12 か月以内は短期税率、超えれば長期税率、損なら負。"""
    t = pd.Timestamp("2015-12-31")
    book = LotBook(
        price=pd.Series({"a": 2.0, "b": 2.0, "c": 0.5}),
        lots={
            "a": deque([_Lot(pd.Timestamp("2015-06-30"), 1.0, 1.0)]),
            "b": deque([_Lot(pd.Timestamp("2014-06-30"), 1.0, 1.0), _Lot(t, 1.0, 2.0)]),
            "c": deque([_Lot(pd.Timestamp("2015-06-30"), 1.0, 1.0)]),
        },
    )
    c = first_lot_cost(book, t, pd.Index(["a", "b", "c"]))
    assert c["a"] == pytest.approx(RATE_SHORT * 0.5)
    assert c["b"] == pytest.approx(RATE_LONG * 0.5)
    assert c["c"] == pytest.approx(RATE_SHORT * -1.0)


def test_off_months_are_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """3 か月に 1 回組み直すとき、組み直さない月は前月のドリフト（ユニバースから外れた銘柄を除き、5% の上限をかける）。"""
    score, rtn = _patch(monkeypatch)
    w, log = tax_build(score, every=3, offset=1)
    mem = data.members()
    for k in range(1, len(w)):
        t = w.index[k]
        if log.loc[t, "off"] != 1.0:
            continue
        prev = w.iloc[k - 1]
        prev = prev[prev > 0]
        grown = prev * (1.0 + rtn.loc[t].reindex(prev.index).fillna(0.0))
        grown = grown[mem.loc[t].reindex(grown.index).to_numpy()]
        exp = enforce_cap(grown)
        got = w.loc[t][w.loc[t] > 0]
        pd.testing.assert_series_equal(
            got.sort_index(), exp.sort_index(), check_names=False, atol=1e-12
        )
    assert log["off"].sum() > 0
    rebal = log.index[log["off"] == 0]
    pos = {t: k for k, t in enumerate(w.index)}
    assert all((pos[t] - 1) % 3 == 0 or pos[t] == 0 for t in rebal)


def test_combine_sleeves_no_trading_between(monkeypatch: pytest.MonkeyPatch) -> None:
    """どの袖も売買しない（ドリフトだけの）とき、合わせたウェイトも前月のドリフトになる。"""
    _, rtn = _patch(monkeypatch, n_months=12, n_names=10)
    idx = rtn.index
    rng = np.random.default_rng(3)
    sleeves = []
    for _ in range(3):
        w0 = pd.Series(rng.random(10), index=rtn.columns)
        rows = [w0 / w0.sum()]
        for k in range(1, len(idx)):
            g = rows[-1] * (1.0 + rtn.iloc[k])
            rows.append(g / g.sum())
        sleeves.append(pd.DataFrame(rows, index=idx))
    agg = combine_sleeves(sleeves)
    for k in range(1, len(idx)):
        g = agg.iloc[k - 1] * (1.0 + rtn.iloc[k])
        np.testing.assert_allclose(
            agg.iloc[k].to_numpy(), (g / g.sum()).to_numpy(), atol=1e-12
        )


def test_fast_exit_sells_low_ranks_in_off_months(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """速い売り: 組み直さない月に順位が基準未満の保有を売り、残りはドリフトのまま比例で配る。"""
    from auto_research.common.portfolio import cs_pct

    score, rtn = _patch(monkeypatch, n_names=600, noise=1.5)
    w, log = tax_build(score, every=3, offset=1, fast_exit=0.5)
    pct = cs_pct(score)
    mem = data.members()
    sold_any = False
    for k in range(1, len(w)):
        t = w.index[k]
        if log.loc[t, "off"] != 1.0:
            continue
        prev = w.iloc[k - 1]
        prev = prev[prev > 0]
        grown = prev * (1.0 + rtn.loc[t].reindex(prev.index).fillna(0.0))
        grown = grown[mem.loc[t].reindex(grown.index).to_numpy()]
        low = pct.loc[t].reindex(grown.index) < 0.5
        sold_any |= bool(low.any())
        exp = enforce_cap(grown[~low.to_numpy()])
        got = w.loc[t][w.loc[t] > 0]
        pd.testing.assert_series_equal(
            got.sort_index(), exp.sort_index(), check_names=False, atol=1e-12
        )
        assert log.loc[t, "fast_sold"] == float(low.sum())
    assert sold_any
