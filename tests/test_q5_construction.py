"""``scripts/q5_construction.py`` のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from q5_construction import (
    TaxAwareRule,
    build_weights,
    evaluate,
    summary,
    summary_frame,
)

from alphaeval import compute_alpha_report, constant_tax_schedule
from alphaeval.dates import add_months
from alphaeval.quantile import turnover
from alphaeval.tax.ledger import price_index_from_returns

ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = ROOT / "input" / "msci_india_imi"


def _panel(n_dates: int = 48, n_codes: int = 60, seed: int = 0) -> pd.DataFrame:
    """ある程度持続するランダムなスコア（ランダムウォーク）。

    Args:
        n_dates (int): 月数。
        n_codes (int): 銘柄数。
        seed (int): 乱数シード。

    Returns:
        pd.DataFrame: 月末 × 銘柄。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-31", periods=n_dates, freq="M")
    x = np.cumsum(rng.normal(size=(n_dates, n_codes)), axis=0)
    return pd.DataFrame(x, index=idx, columns=[f"S{i:02d}" for i in range(n_codes)])


@pytest.fixture
def setup() -> dict[str, pd.DataFrame]:
    """スコア・ユニバース（一部欠損）・リターン・ベンチマーク・サイズ区分。"""
    score = _panel()
    univ = pd.DataFrame(1.0, index=score.index, columns=score.columns)
    univ.iloc[5:9, :3] = np.nan  # 一時的にユニバースから外れる銘柄
    univ.iloc[20:, 10] = np.nan  # 途中でユニバースから外れる銘柄
    score.iloc[12, 20] = np.nan  # スコア欠損
    rng = np.random.default_rng(1)
    ret = pd.DataFrame(
        rng.normal(0.01, 0.08, size=score.shape),
        index=score.index,
        columns=score.columns,
    )
    ret.iloc[7, 5] = np.nan  # リターン欠損
    bm = univ.div(univ.sum(axis=1), axis=0)
    size = pd.DataFrame(
        np.tile(np.r_[np.ones(15), 2 * np.ones(15), 3 * np.ones(30)], (len(score), 1)),
        index=score.index,
        columns=score.columns,
    )
    return {"score": score, "univ": univ, "ret": ret, "bm": bm, "size": size}


SCHED = constant_tax_schedule(0.2, 0.125)
COSTS = {"cost_buy": 0.0015, "cost_sell": 0.0025}


@pytest.mark.parametrize("buffer", [0.0, 0.1, 0.2])
def test_reproduces_compute_alpha_report(
    setup: dict[str, pd.DataFrame], buffer: float
) -> None:
    """等ウェイト・毎月リセットで enter=0.8, exit=0.8−buffer は compute_alpha_report と完全に一致する。"""
    s, u, r, bm = setup["score"], setup["univ"], setup["ret"], setup["bm"]
    returns = {"drtn": r, "srtn": r * 0.5}
    rep = compute_alpha_report(
        "x",
        s,
        u,
        bm,
        returns,
        n_quantiles=5,
        buffer=buffer,
        tax_schedule=SCHED,
        burn_in=3,
        tax_kind="drtn",
        **COSTS,
    )
    w, _ = build_weights(s, u, enter=0.8, exit=0.8 - buffer)
    res = evaluate(w, u, bm, returns, SCHED, burn_in=3, **COSTS)
    for got, exp in (
        (res["ew_excess"], rep.series["ew_excess"]["drtn"]),
        (res["excess_srtn"], rep.series["ew_excess"]["srtn"]),
        (res["after_tax_excess"], rep.series["after_tax_excess"]["drtn"]),
        (res["turnover"], rep.turnover),
    ):
        pd.testing.assert_series_equal(got, exp, check_names=False, rtol=0, atol=0)


def test_no_tax_schedule(setup: dict[str, pd.DataFrame]) -> None:
    """税スケジュールが無ければ税控除後 = 税控除前、負担は 0。"""
    s, u, r, bm = setup["score"], setup["univ"], setup["ret"], setup["bm"]
    w, _ = build_weights(s, u)
    res = evaluate(w, u, bm, {"drtn": r}, None, burn_in=3)
    pd.testing.assert_series_equal(res["after_tax_excess"], res["ew_excess"])
    assert float(res["tax_drag"].abs().sum()) == 0.0
    assert res["tax"] is None


def test_drag_decomposition(setup: dict[str, pd.DataFrame]) -> None:
    """税控除前 − 税控除後 = コスト負担 + 税負担。"""
    s, u, r, bm = setup["score"], setup["univ"], setup["ret"], setup["bm"]
    w, _ = build_weights(s, u, exit=0.6)
    res = evaluate(w, u, bm, {"drtn": r}, SCHED, burn_in=3, **COSTS)
    diff = res["ew_excess"] - res["after_tax_excess"]
    np.testing.assert_allclose(diff, res["cost_drag"] + res["tax_drag"], atol=1e-14)
    assert float(res["cost_drag"].sum()) > 0


def test_n_holdings_aligned_to_return_month(setup: dict[str, pd.DataFrame]) -> None:
    """リターン月 t の保有数は前月末（スコア月）に組んだ銘柄数（スコア月に戻すと counts と一致）。"""
    s, u, r, bm = setup["score"], setup["univ"], setup["ret"], setup["bm"]
    w, diag = build_weights(s, u, exit=0.6)
    res = evaluate(w, u, bm, {"drtn": r}, None, burn_in=3)
    n = res["n_holdings"]
    assert n.notna().all()
    formed = diag["counts"]["n_holdings"].astype(float)
    score_month = pd.DatetimeIndex(n.index) - pd.offsets.MonthEnd(1)
    np.testing.assert_array_equal(n.to_numpy(), formed.reindex(score_month).to_numpy())


def test_universe_exit_is_sold(setup: dict[str, pd.DataFrame]) -> None:
    """ユニバース外・スコア欠損の銘柄は持たない（評価もユニバース外のウェイトを受け付けない）。"""
    s, u, r = setup["score"], setup["univ"], setup["ret"]
    w, _ = build_weights(s, u, exit=0.3, tax_aware={"defer_floor": 0.0}, returns=r)
    assert not (w.notna() & u.isna()).to_numpy().any()
    assert np.isnan(w.iloc[12, 20])
    bad = w.copy()
    bad.iloc[20, 10] = 0.01
    with pytest.raises(ValueError):
        evaluate(bad, u, setup["bm"], {"drtn": r}, None)


@pytest.mark.parametrize("rebalance", ["drift", "drift_band"])
def test_drift_weights(setup: dict[str, pd.DataFrame], rebalance: str) -> None:
    """ドリフト: 合計 1、入替の無い月は売買なし、入替のある月も継続銘柄の相対ウェイトは変わらない（drift）。"""
    s, u, r = setup["score"], setup["univ"], setup["ret"]
    w, diag = build_weights(
        s, u, enter=0.85, exit=0.5, rebalance=rebalance, drift_band=0.5, returns=r
    )
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-12)
    member = diag["member"].to_numpy()
    price = price_index_from_returns(r, w.index, w.columns).to_numpy()
    wv = w.fillna(0.0).to_numpy()
    to = turnover(w, r).to_numpy()
    n_same = n_change = 0
    for t in range(1, len(w)):
        grown = wv[t - 1] * price[t] / price[t - 1]
        drifted = grown / grown.sum()
        cont = member[t] & member[t - 1]
        new = member[t] & ~member[t - 1]
        if (member[t] == member[t - 1]).all() and rebalance == "drift":
            n_same += 1
            np.testing.assert_allclose(wv[t], drifted, atol=1e-12)
            assert to[t - 1] < 1e-12
        elif rebalance == "drift" and new.any() and cont.sum() >= 2:
            n_change += 1
            np.testing.assert_allclose(wv[t, new], 1.0 / member[t].sum(), atol=1e-12)
            ratio = wv[t, cont] / drifted[cont]
            np.testing.assert_allclose(ratio, ratio[0], rtol=1e-10)
        if rebalance == "drift_band":
            target = 1.0 / member[t].sum()
            reset = cont & (np.abs(drifted - target) > 0.5 * target)
            np.testing.assert_allclose(wv[t, reset], target, atol=1e-12)
    if rebalance == "drift":
        assert n_same > 0 and n_change > 0


def test_drift_band_limits(setup: dict[str, pd.DataFrame]) -> None:
    """帯 0 は毎月リセット、十分広い帯はドリフトと同じ。"""
    s, u, r = setup["score"], setup["univ"], setup["ret"]
    kw = {"enter": 0.85, "exit": 0.5, "returns": r}
    full, _ = build_weights(s, u, **kw)
    drift, _ = build_weights(s, u, rebalance="drift", **kw)
    b0, _ = build_weights(s, u, rebalance="drift_band", drift_band=0.0, **kw)
    binf, _ = build_weights(s, u, rebalance="drift_band", drift_band=1e9, **kw)
    pd.testing.assert_frame_equal(b0, full, atol=1e-12)
    pd.testing.assert_frame_equal(binf, drift, atol=1e-12)


def _long_now(dates: pd.DatetimeIndex, entry_pos: int, t: int) -> bool:
    """開始位置 ``entry_pos`` の保有を ``t`` で売ると長期になるか（税シミュレーションと同じ判定）。"""
    return bool(dates[t] > add_months(dates[entry_pos], 12))


def test_tax_aware_deferral(setup: dict[str, pd.DataFrame]) -> None:
    """先送りは含み益・短期・保有月数の条件を満たす銘柄だけで、長期になる月を越えて持たない。"""
    s, u, r = setup["score"], setup["univ"], setup["ret"]
    r = r + 0.01  # 含み益の銘柄を増やす
    w, diag = build_weights(
        s,
        u,
        tax_aware={"defer_from_months": 3, "defer_floor": 0.2},
        returns=r,
    )
    deferred = diag["deferred"].to_numpy()
    assert deferred.sum() > 0
    member = diag["member"].to_numpy()
    pct = diag["percentile"].to_numpy()
    hm = diag["holding_months"].to_numpy()
    price = price_index_from_returns(r, w.index, w.columns).to_numpy()
    dates = w.index
    for t, i in zip(*np.nonzero(deferred)):
        assert member[t - 1, i] and member[t, i]
        assert pct[t, i] < 0.8 and pct[t, i] >= 0.2
        e = t - int(hm[t, i])
        assert hm[t, i] >= 3
        assert price[t, i] / price[e, i] > 1.0  # 含み益
        assert not _long_now(dates, e, t)  # いま売ると短期
        assert hm[t, i] <= 12
    # 売却閾値を下回って持っている銘柄は、全て先送りの銘柄
    held_below = member & (np.nan_to_num(pct, nan=-1) < 0.8)
    np.testing.assert_array_equal(held_below, deferred)


def test_tax_aware_harvest(setup: dict[str, pd.DataFrame]) -> None:
    """損出しは含み損・短期・p < harvest_below の保有銘柄だけを売る。"""
    s, u, r = setup["score"], setup["univ"], setup["ret"]
    w, diag = build_weights(
        s,
        u,
        exit=0.5,
        tax_aware={"defer_ltcg": False, "harvest": True, "harvest_below": 0.9},
        returns=r,
    )
    harvested = diag["harvested"].to_numpy()
    assert harvested.sum() > 0
    member = diag["member"].to_numpy()
    pct = diag["percentile"].to_numpy()
    hm = diag["holding_months"].to_numpy()
    price = price_index_from_returns(r, w.index, w.columns).to_numpy()
    for t, i in zip(*np.nonzero(harvested)):
        assert member[t - 1, i] and not member[t, i]
        assert 0.5 <= pct[t, i] < 0.9
        e = t - 1 - int(hm[t - 1, i])
        assert price[t, i] / price[e, i] < 1.0  # 含み損
        assert not _long_now(w.index, e, t)
    assert int(diag["counts"]["n_harvested"].sum()) == int(harvested.sum())


def test_rank_weighting(setup: dict[str, pd.DataFrame]) -> None:
    """順位比例は p について単調で、上限を守り、指数 0 なら等ウェイト。"""
    s, u = setup["score"], setup["univ"]
    w, diag = build_weights(s, u, exit=0.6, weighting="rank", weight_power=2.0)
    pct = diag["percentile"]
    for t in range(len(w)):
        row = w.iloc[t].dropna()
        p = pct.iloc[t][row.index]
        order = np.argsort(p.to_numpy())
        assert (np.diff(row.to_numpy()[order]) >= -1e-15).all()
    cap = 0.1
    capped, _ = build_weights(
        s, u, exit=0.6, weighting="rank", weight_power=2.0, max_weight=cap
    )
    # cap < 1/N の月は cap_weights の規約どおり 1/N（等ウェイト）まで緩む
    limit = np.maximum(cap, 1.0 / capped.notna().sum(axis=1))
    assert (capped.max(axis=1) <= limit + 1e-12).all()
    assert (w.max(axis=1) > limit + 1e-6).any()  # 上限が実際に効いている
    np.testing.assert_allclose(capped.sum(axis=1), 1.0, atol=1e-12)
    eq, _ = build_weights(s, u, exit=0.6)
    r0, _ = build_weights(s, u, exit=0.6, weighting="rank", weight_power=0.0)
    pd.testing.assert_frame_equal(r0, eq, atol=1e-12)


def test_enter_by_size(setup: dict[str, pd.DataFrame]) -> None:
    """サイズ区分別の組入閾値: 新規の大型は p >= 0.95 でだけ入る。"""
    s, u, size = setup["score"], setup["univ"], setup["size"]
    _, diag = build_weights(
        s, u, enter=0.8, exit=0.7, size=size, enter_by_size={1: 0.95}
    )
    member = diag["member"].to_numpy()
    pct = diag["percentile"].to_numpy()
    new = member[1:] & ~member[:-1]
    large = size.to_numpy()[1:] == 1
    assert (pct[1:][new & large] >= 0.95).all()
    assert (pct[1:][new & ~large] >= 0.8).all()
    with pytest.raises(ValueError):
        build_weights(s, u, exit=0.7, enter_by_size={1: 0.9})  # size が無い
    with pytest.raises(ValueError):
        build_weights(s, u, exit=0.7, size=size, enter_by_size={3: 0.6})


def test_target_count(setup: dict[str, pd.DataFrame]) -> None:
    """保有数の固定: 候補が足りる月は常に target_count 銘柄。"""
    s, u = setup["score"], setup["univ"]
    w, diag = build_weights(s, u, enter=0.9, exit=0.5, target_count=10)
    n = w.notna().sum(axis=1)
    assert (n == 10).all()
    c = diag["counts"]
    assert int(c["n_trimmed"].sum()) + int(c["n_filled"].sum()) > 0


def test_invalid_arguments(setup: dict[str, pd.DataFrame]) -> None:
    """不正な引数は ValueError。"""
    s, u = setup["score"], setup["univ"]
    with pytest.raises(ValueError):
        build_weights(s, u, enter=0.7, exit=0.8)
    with pytest.raises(ValueError):
        build_weights(s, u, rebalance="drift")
    with pytest.raises(ValueError):
        build_weights(s, u, tax_aware={})
    with pytest.raises(ValueError):
        build_weights(s, u, weighting="cap")
    with pytest.raises(ValueError):
        TaxAwareRule.from_mapping({"defer_months": 9})


def test_summary(setup: dict[str, pd.DataFrame]) -> None:
    """summary: 期間の切り方・差の t 値・表の形。"""
    s, u, r, bm = setup["score"], setup["univ"], setup["ret"], setup["bm"]
    returns = {"drtn": r}
    base = evaluate(build_weights(s, u)[0], u, bm, returns, SCHED, burn_in=3, **COSTS)
    alt = evaluate(
        build_weights(s, u, exit=0.6)[0], u, bm, returns, SCHED, burn_in=3, **COSTS
    )
    out = summary(alt, base, is_end="2016-12-31")
    n_all = len(alt["after_tax_excess"])
    assert out["n_months_IS"] + out["n_months_OOS"] == out["n_months"] == n_all
    d = (alt["after_tax_excess"] - base["after_tax_excess"]) * 1200
    assert out["d_after_tax"] == pytest.approx(float(d.mean()))
    assert np.isfinite(out["d_after_tax_t"])
    assert out["maxdd_after_tax"] <= 0
    same = summary(base, base)
    assert same["d_after_tax"] == 0.0
    df = summary_frame({"base": base, "alt": alt}, {"b0": base})
    assert df.shape[0] == 2 and "b0:d_after_tax_OOS_t" in df.columns


@pytest.mark.skipif(
    not (INPUT_ROOT / "alpha" / "composite" / "comp_ew").exists(),
    reason="実データ（input/msci_india_imi）が無い",
)
@pytest.mark.parametrize("buffer", [0.0, 0.1])
def test_real_comp_ew_reproduction(buffer: float) -> None:
    """実データの comp_ew で compute_alpha_report の buffer 0 / 0.1 と完全に一致する。"""
    from alphaeval import InputStore, india_tax_schedule

    store = InputStore(INPUT_ROOT)
    start, end, ret_end = 200801, 202606, 202607
    univ = store.universe(start, end)
    bm = store.benchmark("msci_india", start, end)
    returns = {"drtn": store.returns("GEMLT", "rtn", start, ret_end)}
    comp = (
        store.alpha("composite/comp_ew", start, end)
        .reindex(index=univ.index, columns=univ.columns)
        .where(univ.notna())
    )
    sched = india_tax_schedule("trust")
    rep = compute_alpha_report(
        "comp_ew",
        comp,
        univ,
        bm,
        returns,
        n_quantiles=5,
        buffer=buffer,
        cw_max_weight=0.05,
        tax_schedule=sched,
        burn_in=12,
        tax_kind="drtn",
        **COSTS,
    )
    w, _ = build_weights(comp, univ, enter=0.8, exit=0.8 - buffer)
    res = evaluate(w, univ, bm, returns, sched, burn_in=12, **COSTS)
    for got, exp in (
        (res["ew_excess"], rep.series["ew_excess"]["drtn"]),
        (res["after_tax_excess"], rep.series["after_tax_excess"]["drtn"]),
        (res["turnover"], rep.turnover),
    ):
        pd.testing.assert_series_equal(got, exp, check_names=False, rtol=0, atol=0)
