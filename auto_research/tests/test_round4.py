"""第 4 ラウンドで加えた部品のテスト（拡張した税台帳: 税の履歴の切り捨て・損出し、2 つの台帳での比較）。

実行: ``uv run pytest auto_research/tests/test_round4.py``（合成データだけなので数秒）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaeval.tax.ledger import simulate_after_tax
from alphaeval.tax.schedule import constant_tax_schedule
from auto_research.common.evaluate import _reset_metrics, compare_monthly
from auto_research.common.ledger import HarvestRule, simulate_after_tax_ext

ME = pd.offsets.MonthEnd()


def _frames(
    rets: dict[str, list[float]], weights: dict[str, list[float]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """月次のリターン（月末ラベル）と、同じ月末のウェイトを作る。"""
    n = len(next(iter(weights.values())))
    idx = pd.date_range("2010-01-31", periods=n, freq=ME)
    w = pd.DataFrame(weights, index=idx)
    r = pd.DataFrame(rets, index=idx)
    return w, r


def test_no_rule_matches_original() -> None:
    """規則なしなら元の台帳と完全に一致する（乱数のウェイトとリターン）。"""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2010-01-31", periods=30, freq=ME)
    cols = list("abcdef")
    r = pd.DataFrame(rng.normal(0, 0.08, (30, 6)), index=idx, columns=cols)
    w = pd.DataFrame(rng.random((30, 6)), index=idx, columns=cols)
    w = w.where(w > 0.4, 0.0)
    w = w.div(w.sum(axis=1), axis=0).fillna(0.0)
    sched = constant_tax_schedule(0.2392, 0.1495)
    a = simulate_after_tax(w, r, sched, 0.0015, 0.0025)
    b = simulate_after_tax_ext(w, r, sched, 0.0015, 0.0025, rule=None)
    pd.testing.assert_frame_equal(a.monthly, b.monthly[a.monthly.columns])
    pd.testing.assert_frame_equal(a.realized, b.realized[a.realized.columns])
    pd.testing.assert_frame_equal(a.annual, b.annual)


def test_harvest_realizes_short_loss_and_rebuys() -> None:
    """取得から 1 か月で −20% のロットを損出しし、同じ数量を買い戻す。"""
    # 2 銘柄を半分ずつ持ち続ける。a は 2 か月目に −20%、b は横ばい
    w, r = _frames(
        {"a": [0.0, -0.20, 0.0], "b": [0.0, 0.0, 0.0]},
        {"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5]},
    )
    sched = constant_tax_schedule(0.2392, 0.1495)
    base = simulate_after_tax(w, r, sched, 0.0015, 0.0025)
    res = simulate_after_tax_ext(w, r, sched, 0.0015, 0.0025, HarvestRule(0.10))
    m = res.monthly
    d1 = w.index[1]
    h = res.realized[res.realized["harvest"]]
    assert list(h["code"]) == ["a"]
    assert h["date"].iloc[0] == d1
    assert h["class"].iloc[0] == "S"
    # 実現損失 = (0.8 − 1.0) × 数量
    qty = h["qty"].iloc[0]
    assert h["gain"].iloc[0] == pytest.approx(-0.2 * qty)
    assert m.loc[d1, "harvest_loss"] == pytest.approx(-0.2 * qty)
    assert m.loc[d1, "harvest_value"] == pytest.approx(0.8 * qty)
    assert m.loc[d1, "harvest_cost"] == pytest.approx(0.004 * 0.8 * qty)
    # 損出しの売買は記録に残り、保有数量（グロスリターン）は変わらない
    tr = res.trades[res.trades["harvest"]]
    assert sorted(tr["side"]) == ["buy", "sell"]
    pd.testing.assert_series_equal(base.monthly["r_gross"], m["r_gross"])
    # 損失は実現したが、同じ年度に益が無いので税は 0 のまま（繰越へ）
    assert m.loc[d1, "tax"] == pytest.approx(0.0)


def test_harvest_offsets_gain_in_same_year() -> None:
    """同じ年度の短期の益があれば、損出しの損で税が戻る（コスト分だけ小さく）。"""
    # 1 か月目: a +30% の後で a を半分売る（短期の益）。2 か月目: b が −20% で損出し
    w, r = _frames(
        {"a": [0.0, 0.30, 0.0, 0.0], "b": [0.0, 0.0, -0.20, 0.0]},
        {"a": [0.5, 0.25, 0.25, 0.25], "b": [0.5, 0.75, 0.75, 0.75]},
    )
    sched = constant_tax_schedule(0.2392, 0.1495)
    base = simulate_after_tax(w, r, sched, 0.0, 0.0)
    res = simulate_after_tax_ext(w, r, sched, 0.0, 0.0, HarvestRule(0.10))
    d2 = w.index[2]
    assert res.monthly.loc[d2, "harvest_loss"] < 0
    # 損出しのある月は、税が負（年度内の還付）
    assert res.monthly.loc[d2, "tax"] < base.monthly.loc[d2, "tax"]
    assert res.monthly["tax"].sum() < base.monthly["tax"].sum()


def test_front_gain_lot_blocks_harvest() -> None:
    """FIFO の先頭が含み益のロットなら、後ろの含み損のロットは売れない。"""
    # a を 0.4 で買い、+50% の後に 0.6 へ買い増し（2 つ目のロット）、その後 −30%
    w, r = _frames(
        {"a": [0.0, 0.50, -0.30], "b": [0.0, 0.0, 0.0]},
        {"a": [0.4, 0.6, 0.6], "b": [0.6, 0.4, 0.4]},
    )
    sched = constant_tax_schedule(0.2392, 0.1495)
    res = simulate_after_tax_ext(w, r, sched, 0.0, 0.0, HarvestRule(0.10))
    # 先頭のロットは 1.0 → 1.05（含み益）、2 つ目は 1.5 → 1.05（−30%）。先頭で止まる
    assert not res.realized["harvest"].any()


def test_long_lot_only_when_included() -> None:
    """長期（12 か月超）の含み損のロットは、``include_long`` のときだけ損出しする。"""
    n = 15
    ra = [0.0] * n
    ra[14] = -0.30
    w, r = _frames(
        {"a": ra, "b": [0.0] * n},
        {"a": [0.5] * n, "b": [0.5] * n},
    )
    sched = constant_tax_schedule(0.2392, 0.1495)
    short_only = simulate_after_tax_ext(w, r, sched, 0.0, 0.0, HarvestRule(0.10))
    both = simulate_after_tax_ext(w, r, sched, 0.0, 0.0, HarvestRule(0.10, True))
    assert not short_only.realized["harvest"].any()
    hv = both.realized[both.realized["harvest"]]
    assert list(hv["class"]) == ["L"]


def test_reset_noop_cases() -> None:
    """切り捨ての日が最初の日（まだロットが無い）か最後の日より後なら、何も変わらない。"""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-31", periods=24, freq=ME)
    cols = list("abcd")
    r = pd.DataFrame(rng.normal(0, 0.1, (24, 4)), index=idx, columns=cols)
    w = pd.DataFrame(rng.random((24, 4)), index=idx, columns=cols)
    w = w.div(w.sum(axis=1), axis=0)
    sched = constant_tax_schedule(0.2392, 0.1495)
    a = simulate_after_tax_ext(w, r, sched, 0.0015, 0.0025)
    for at in (idx[0], idx[-1] + ME):
        b = simulate_after_tax_ext(w, r, sched, 0.0015, 0.0025, reset_at=at)
        pd.testing.assert_frame_equal(a.monthly, b.monthly)


def test_reset_drops_carried_losses_and_marks_basis() -> None:
    """損の後に切り捨てると、繰越損失が消え、それ以降の益に税がかかる。基準は切り捨ての日の価格。"""
    # a: 1 か月目に −50%（2 か月目に全部売って損を実現）、b: その後 +20% で売る
    w, r = _frames(
        {"a": [0.0, -0.50, 0.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0, 0.20, 0.0]},
        {"a": [0.5, 0.0, 0.0, 0.0, 0.0], "b": [0.5, 1.0, 1.0, 0.0, 0.0]},
    )
    w["c"] = [0.0, 0.0, 0.0, 1.0, 1.0]
    r["c"] = 0.0
    sched = constant_tax_schedule(0.2392, 0.1495)
    keep = simulate_after_tax_ext(w, r, sched, 0.0, 0.0)
    cut = simulate_after_tax_ext(w, r, sched, 0.0, 0.0, reset_at=w.index[2])
    d3 = w.index[3]
    # 切り捨てなし: a の損が b の益を消して税は 0。切り捨てあり: b の益（基準は 2 か月目の価格）に課税
    assert keep.monthly.loc[d3, "tax"] == pytest.approx(0.0)
    assert cut.monthly.loc[d3, "tax"] > 0
    g = cut.realized[(cut.realized["date"] == d3) & (cut.realized["code"] == "b")]
    assert g["unit_cost"].iloc[0] == pytest.approx(1.0)
    assert g["gain"].iloc[0] == pytest.approx(0.2 * g["qty"].iloc[0])


def test_compare_monthly_on_reset_column() -> None:
    """``col="at_excess_rs"`` では、切り捨てた台帳の列を比べ、キーの末尾に ``_rs`` が付く。"""
    idx = pd.date_range("2009-01-31", periods=156, freq=ME)
    rng = np.random.default_rng(3)
    base = pd.DataFrame(
        {
            "at_excess": rng.normal(0.005, 0.02, len(idx)),
            "at_excess_rs": rng.normal(0.004, 0.02, len(idx)),
        },
        index=idx,
    )
    new = base + 0.001
    out = compare_monthly(new, base, "at_excess_rs")
    assert set(out) == {"dev_diff_parent_rs", "dev_diff_parent_rs_t", "dev_sub_wins_rs"}
    assert out["dev_diff_parent_rs"] == pytest.approx(1.2)
    assert out["dev_sub_wins_rs"] == 3
    # 列が無い古い系列とは比べない
    assert compare_monthly(new, base[["at_excess"]], "at_excess_rs") == {}


def test_reset_metrics_only_when_columns_exist() -> None:
    """切り捨てた台帳の指標は、列があるときだけ出す（%/年）。"""
    idx = pd.date_range("2009-01-31", periods=24, freq=ME)
    m = pd.DataFrame(
        {
            "at_excess_rs": 0.01,
            "tax_drag_rs": 0.002,
            "liq_tax_rs": 0.0,
            "harvest_turnover": 0.01,
        },
        index=idx,
    )
    out = _reset_metrics(m, years=2.0)
    assert out["at_excess_rs"] == pytest.approx(12.0)
    assert out["tax_drag_rs"] == pytest.approx(2.4)
    assert out["at_excess_rs_liq"] == pytest.approx(12.0)
    assert out["harvest_turnover"] == pytest.approx(0.12)
    assert _reset_metrics(m.drop(columns="at_excess_rs"), years=2.0) == {}


def test_next_day_rebuy_sets_basis_and_charges_gap() -> None:
    """翌営業日に買い戻すと、取得単価は翌日の価格になり、1 日の値動きの分をコストとして払う。"""
    w, r = _frames(
        {"a": [0.0, -0.20, 0.0], "b": [0.0, 0.0, 0.0]},
        {"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5]},
    )
    gap = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    gap.loc[w.index[1], "a"] = 0.05
    sched = constant_tax_schedule(0.2392, 0.1495)
    same = simulate_after_tax_ext(w, r, sched, 0.0, 0.0, HarvestRule(0.10))
    nxt = simulate_after_tax_ext(
        w, r, sched, 0.0, 0.0, HarvestRule(0.10, rebuy_gap=gap)
    )
    d1 = w.index[1]
    qty = nxt.realized.loc[nxt.realized["harvest"], "qty"].iloc[0]
    # 1 日で 5% 上がった分を逃す: 数量 × 0.8 × 0.05
    assert nxt.monthly.loc[d1, "harvest_gap"] == pytest.approx(qty * 0.8 * 0.05)
    assert nxt.monthly.loc[d1, "cost"] - same.monthly.loc[d1, "cost"] == pytest.approx(
        qty * 0.8 * 0.05
    )
    buy = nxt.trades[nxt.trades["harvest"] & (nxt.trades["side"] == "buy")]
    assert buy["price"].iloc[0] == pytest.approx(0.8 * 1.05)
    # 実現した損失は売った日の価格で決まり、変わらない
    assert nxt.monthly.loc[d1, "harvest_loss"] == pytest.approx(
        same.monthly.loc[d1, "harvest_loss"]
    )


def test_zero_gap_matches_same_day() -> None:
    """翌営業日の値動きがすべて 0 なら、同じ日に買い戻す版と完全に一致する（乱数のウェイトとリターン）。"""
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-31", periods=30, freq=ME)
    cols = list("abcdef")
    r = pd.DataFrame(rng.normal(0, 0.10, (30, 6)), index=idx, columns=cols)
    w = pd.DataFrame(rng.random((30, 6)), index=idx, columns=cols)
    w = w.where(w > 0.4, 0.0)
    w = w.div(w.sum(axis=1), axis=0).fillna(0.0)
    sched = constant_tax_schedule(0.2392, 0.1495)
    zero = pd.DataFrame(0.0, index=idx, columns=cols)
    a = simulate_after_tax_ext(w, r, sched, 0.0015, 0.0025, HarvestRule(0.10))
    b = simulate_after_tax_ext(
        w, r, sched, 0.0015, 0.0025, HarvestRule(0.10, rebuy_gap=zero)
    )
    assert a.monthly["harvest_value"].sum() > 0
    pd.testing.assert_frame_equal(a.monthly, b.monthly)
    pd.testing.assert_frame_equal(a.realized, b.realized)


def test_missing_gap_skips_harvest() -> None:
    """翌営業日のリターンが無い銘柄・日は損出ししない（封印の外の最後の月など）。"""
    w, r = _frames(
        {"a": [0.0, -0.20, 0.0], "b": [0.0, -0.20, 0.0]},
        {"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5]},
    )
    gap = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    gap.loc[w.index[1], "a"] = np.nan
    sched = constant_tax_schedule(0.2392, 0.1495)
    res = simulate_after_tax_ext(
        w, r, sched, 0.0, 0.0, HarvestRule(0.10, rebuy_gap=gap)
    )
    h = res.realized[res.realized["harvest"]]
    # 2 か月目は b だけ（a は翌営業日のリターンが無い）。3 か月目は a も損出しする
    assert list(h.loc[h["date"] == w.index[1], "code"]) == ["b"]
    assert list(h.loc[h["date"] == w.index[2], "code"]) == ["a"]


def test_rebuy_date_delays_long_term() -> None:
    """買い戻したロットの取得日を翌営業日にすると、長期になるのがその分遅れる。

    2015-02-28 に損出しして、翌営業日 2015-03-02 に買い戻す。2016-02-29 に売ると、取得日が判断日
    （2015-02-28）なら 12 か月超で長期、翌営業日なら 12 か月以内で短期。
    """
    idx = pd.DatetimeIndex(["2015-01-31", "2015-02-28", "2016-02-29"])
    # 2 か月目は値動き後のウェイトのまま（a を買い足さず、損出しで買い戻したロットだけが残る）
    w = pd.DataFrame(
        {"a": [0.5, 0.4 / 0.9, 0.0], "b": [0.5, 0.5 / 0.9, 1.0]}, index=idx
    )
    r = pd.DataFrame({"a": [0.0, -0.20, 0.30], "b": [0.0, 0.0, 0.0]}, index=idx)
    gap = pd.DataFrame(0.0, index=idx, columns=w.columns)
    d1 = pd.Series(
        pd.to_datetime(["2015-02-02", "2015-03-02", "2016-03-01"]), index=idx
    )
    sched = constant_tax_schedule(0.2392, 0.1495)
    late = simulate_after_tax_ext(
        w, r, sched, 0.0, 0.0, HarvestRule(0.10, rebuy_gap=gap, rebuy_date=d1)
    )
    early = simulate_after_tax_ext(
        w, r, sched, 0.0, 0.0, HarvestRule(0.10, rebuy_gap=gap)
    )
    sale = idx[2]
    for res, cls, acq in ((late, "S", "2015-03-02"), (early, "L", "2015-02-28")):
        row = res.realized[
            (res.realized["date"] == sale)
            & (res.realized["code"] == "a")
            & (res.realized["qty"] > 1e-9)
        ]
        assert list(row["class"]) == [cls]
        assert row["acq_date"].iloc[0] == pd.Timestamp(acq)
