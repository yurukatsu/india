"""auto_research.common のテスト（封印・構築・評価の整合性）。

実行: ``uv run pytest auto_research/tests``（実データを読むテストは 1 分ほど）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaeval.quantile import quantile_analysis
from auto_research.common import config, data
from auto_research.common.evaluate import (
    build_monthly,
    check_weights,
    drifted_weights,
    window_metrics,
)
from auto_research.common.portfolio import (
    LotBook,
    band_rebalance,
    combine,
    enforce_cap,
    hysteresis_portfolio,
    select_hysteresis,
)


def test_seal_cuts_data() -> None:
    """封印中はスコア月 2021-12、リターン 2022-01 より後を読まない。"""
    assert not config.unsealed()
    assert data.universe().index.max() == config.DEV_END
    assert data.benchmark().index.max() == config.DEV_END
    assert data.returns().index.max() == config.DEV_END + pd.offsets.MonthEnd(1)
    assert data.core("roe_act").index.max() <= config.DEV_END
    assert data.daily("ret").index.max() <= config.DEV_END
    with pytest.raises(ValueError):
        data.returns("fwd_rtn_1m")


def test_enforce_cap_and_hysteresis() -> None:
    """上限と正規化、入りと出の閾値、最小銘柄数。"""
    w = enforce_cap(pd.Series({"a": 5.0, "b": 1.0, "c": 1.0, "d": 1.0}), cap=0.3)
    assert abs(w.sum() - 1) < 1e-12 and w.max() <= 0.3 + 1e-12
    pct = pd.Series({"a": 0.95, "b": 0.75, "c": 0.5, "d": 0.85, "e": 0.65})
    chosen = select_hysteresis(pct, pd.Index(["b", "e"]), enter=0.8, exit=0.7, min_n=1)
    assert sorted(chosen) == ["a", "b", "d"]
    chosen = select_hysteresis(pct, pd.Index([]), enter=0.9, exit=0.9, min_n=3)
    assert sorted(chosen) == ["a", "b", "d"]


def test_band_rebalance_keeps_fixed_names() -> None:
    """バンド内の継続保有は売買しない。売却で空いた分は新規に配る。"""
    tgt = pd.Series(0.25, index=["a", "b", "c", "new"])
    pre = pd.Series({"a": 0.27, "b": 0.24, "c": 0.23, "old": 0.26})
    w = band_rebalance(tgt, pre, band=0.5)
    assert abs(w.sum() - 1) < 1e-12
    assert w["a"] == pre["a"] and w["b"] == pre["b"] and w["c"] == pre["c"]
    assert abs(w["new"] - 0.26) < 1e-12


def test_combine_flips_negative_weights() -> None:
    """負の重みは 1 − パーセンタイルにしてから平均する。"""
    idx = pd.to_datetime(["2020-01-31"])
    a = pd.DataFrame({"x": [0.9], "y": [0.1]}, index=idx)
    out = combine({"a": a}, {"a": -1.0})
    assert out.iloc[0].round(6).tolist() == [0.1, 0.9]


def test_drifted_weights() -> None:
    """ドリフトの計算。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    w = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=idx)
    r = pd.DataFrame({"A": [0.0, 1.0], "B": [0.0, -0.5]}, index=idx)
    pre = drifted_weights(w, r)
    assert np.allclose(pre.iloc[1].to_numpy(), [0.8, 0.2])


def test_lotbook_fifo_and_long_term() -> None:
    """近似ロット台帳: FIFO の売りと 12 か月超の長期判定。"""
    book = LotBook()
    t0 = pd.Timestamp("2020-01-31")
    book.rebalance(t0, pd.Series({"a": 0.5, "b": 0.5}))
    book.advance(pd.Series({"a": 1.0, "b": 0.0}))  # a が 2 倍
    t1 = pd.Timestamp("2020-02-29")
    prof = book.gain_profile(t1)
    assert abs(prof.loc["a", "gain_pct"] - 1.0) < 1e-12
    assert prof.loc["a", "lt_gain"] == 0.0 and prof.loc["a", "st_gain"] > 0
    later = book.gain_profile(t1, horizon=12)  # 2021-02 は取得 2020-01 から 12 か月超
    assert later.loc["a", "lt_gain"] > 0 and later.loc["a", "st_gain"] == 0.0


@pytest.mark.slow
def test_gross_matches_alphaeval_quantile() -> None:
    """閾値 0.8 の等ウェイトは alphaeval の Q5 等ウェイト（バッファ 0）と税控除前で一致する。"""
    score = data.core("roe_act")
    w = hysteresis_portfolio(score, enter=0.8, exit=0.8, min_n=1)
    months = data.score_months()
    q = quantile_analysis(
        score.loc[months],
        data.returns(),
        data.universe().loc[months],
        n_quantiles=5,
        buffer=0.0,
    )
    ref = q.returns[q.top]
    monthly, _ = build_monthly(check_weights(w, min_holdings=1))
    mine = monthly["port"].copy()
    mine.index = mine.index + pd.offsets.MonthEnd(1)
    both = pd.concat([mine, ref], axis=1, keys=["mine", "ref"]).dropna()
    assert len(both) >= 160
    assert np.allclose(both["mine"], both["ref"], atol=1e-10)


@pytest.mark.slow
def test_window_metrics_identity() -> None:
    """税後超過 = 税控除前超過 − コスト − 税（現行税率）。"""
    months = data.score_months()
    mem = data.members().loc[months]
    ew = mem.astype(float).div(mem.sum(axis=1), axis=0)
    monthly, _ = build_monthly(check_weights(ew))
    m = window_metrics(monthly, config.EVAL_START, config.DEV_END)
    assert (
        abs(m["at_excess"] - (m["pretax_excess"] - m["cost_drag"] - m["tax_drag"]))
        < 1e-9
    )
    assert m["n_months"] == 156


@pytest.mark.slow
def test_tax_aware_off_equals_hysteresis_drift() -> None:
    """``tax_aware_portfolio`` は閾値の変更を無効にすると ``hysteresis_portfolio`` のドリフト版と一致する。"""
    from auto_research.common.portfolio import hysteresis_portfolio, tax_aware_portfolio
    from auto_research.t001_textbook_mf.run import build_score

    score = build_score()
    a = tax_aware_portfolio(score, enter=0.9, exit=0.7, exit_loss=None, exit_defer=None)
    b = hysteresis_portfolio(score, enter=0.9, exit=0.7, rebalance="drift")
    pd.testing.assert_frame_equal(a.sort_index(axis=1), b.sort_index(axis=1))
