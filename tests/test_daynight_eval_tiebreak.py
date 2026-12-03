"""``scripts/daynight_eval_tiebreak.py`` のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from daynight_eval_tiebreak import (
    persistent_random_score,
    segment_flag,
    swap_spread,
    tiebreak_membership,
    top_leg,
)

from alphaeval import compute_alpha_report, constant_tax_schedule
from alphaeval.quantile import quantile_membership, rank_percentile


def _panel(n_dates: int = 30, n_codes: int = 40, seed: int = 0) -> pd.DataFrame:
    """ランダムなスコア（ある程度持続する）を作る。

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
    """スコア・ユニバース（一部欠損）・リターン・ベンチマーク。"""
    score = _panel()
    univ = pd.DataFrame(1.0, index=score.index, columns=score.columns)
    univ.iloc[5:9, :3] = np.nan  # 一時的にユニバースから外れる銘柄
    rng = np.random.default_rng(1)
    ret = pd.DataFrame(
        rng.normal(0.01, 0.08, size=score.shape),
        index=score.index,
        columns=score.columns,
    )
    bm = univ.div(univ.sum(axis=1), axis=0)
    return {"score": score, "univ": univ, "ret": ret, "bm": bm}


@pytest.mark.parametrize("buffer", [0.0, 0.1, 0.2])
def test_no_flag_matches_alphaeval(
    setup: dict[str, pd.DataFrame], buffer: float
) -> None:
    """印が無ければ alphaeval の分位の組入と一致する。"""
    s, u = setup["score"], setup["univ"]
    no = pd.DataFrame(False, index=s.index, columns=s.columns)
    got = tiebreak_membership(s, no, u, buffer=buffer)
    exp = quantile_membership(rank_percentile(s, u), 5, 1, buffer=buffer)
    pd.testing.assert_frame_equal(got, exp)


def test_top_leg_matches_compute_alpha_report(setup: dict[str, pd.DataFrame]) -> None:
    """同じ組入なら top_leg の超過・税控除後・回転率は compute_alpha_report と一致する。"""
    s, u, r, bm = setup["score"], setup["univ"], setup["ret"], setup["bm"]
    sched = constant_tax_schedule(0.2, 0.125)
    kw = {"tax_schedule": sched, "cost_buy": 0.001, "cost_sell": 0.002, "burn_in": 3}
    rep = compute_alpha_report(
        "x", s, u, bm, {"drtn": r}, buffer=0.1, tax_kind="drtn", **kw
    )
    no = pd.DataFrame(False, index=s.index, columns=s.columns)
    leg = top_leg(tiebreak_membership(s, no, u, buffer=0.1), u, bm, {"drtn": r}, **kw)
    pd.testing.assert_series_equal(
        leg["ew_excess_drtn"], rep.series["ew_excess"]["drtn"], check_names=False
    )
    pd.testing.assert_series_equal(
        leg["after_tax_excess"],
        rep.series["after_tax_excess"]["drtn"],
        check_names=False,
    )
    pd.testing.assert_series_equal(leg["turnover"], rep.turnover, check_names=False)


def test_flag_only_blocks_new_buys(setup: dict[str, pd.DataFrame]) -> None:
    """印は新規の買いだけを止め、保有は残す。保有数は補充で保たれる。"""
    s, u = setup["score"], setup["univ"]
    no = pd.DataFrame(False, index=s.index, columns=s.columns)
    base = tiebreak_membership(s, no, u)
    flag = pd.DataFrame(
        np.random.default_rng(2).random(s.shape) < 0.3,
        index=s.index,
        columns=s.columns,
    )
    alt = tiebreak_membership(s, flag, u)
    prev = alt.shift(1, fill_value=False)
    new_buys = alt & ~prev
    assert not (new_buys & flag).to_numpy().any()
    pd.testing.assert_series_equal(alt.sum(axis=1), base.sum(axis=1))
    held_kept = prev & alt
    assert held_kept.to_numpy().sum() > 0


def test_flagged_holdings_are_kept_unless_exclude_held() -> None:
    """保有中の銘柄に印が付いても、exclude_held=False なら売らない。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    s = pd.DataFrame(
        {c: [float(v)] * 2 for c, v in zip("ABCDEFGHIJ", range(10, 0, -1))}, index=idx
    )
    u = pd.DataFrame(1.0, index=idx, columns=s.columns)
    f = pd.DataFrame(False, index=idx, columns=s.columns)
    f.loc[idx[1], "A"] = True
    keep = tiebreak_membership(s, f, u)
    assert sorted(keep.columns[keep.iloc[1]]) == ["A", "B"]
    sell = tiebreak_membership(s, f, u, exclude_held=True)
    assert sorted(sell.columns[sell.iloc[1]]) == ["B", "C"]
    sell_no_fill = tiebreak_membership(s, f, u, exclude_held=True, replace=False)
    assert sorted(sell_no_fill.columns[sell_no_fill.iloc[1]]) == ["B"]


def test_segment_flag_within_segment_only() -> None:
    """印は区分内の順位で付き、区分外・ユニバース外には付かない。"""
    idx = pd.to_datetime(["2020-01-31"])
    sig = pd.DataFrame(
        {"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0], "E": [100.0]}, index=idx
    )
    seg = pd.DataFrame(
        {"A": [True], "B": [True], "C": [True], "D": [True], "E": [False]}, index=idx
    )
    u = pd.DataFrame(1.0, index=idx, columns=sig.columns)
    assert segment_flag(sig, seg, u, 0.5).iloc[0].to_dict() == {
        "A": False,
        "B": False,
        "C": True,
        "D": True,
        "E": False,
    }
    u.loc[idx[0], "D"] = np.nan
    got = segment_flag(sig, seg, u, 1 / 3).iloc[0]
    assert got["C"] and not got["D"] and not got["E"]
    with pytest.raises(ValueError):
        segment_flag(sig, seg, u, 0.0)


def test_swap_spread_counts_and_spread() -> None:
    """入れ替えの件数と、in − out の平均差。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    base = pd.DataFrame(
        {"A": [True, True], "B": [True, False], "C": [False, False]}, index=idx
    )
    alt = pd.DataFrame(
        {"A": [True, True], "B": [False, False], "C": [True, False]}, index=idx
    )
    fwd = pd.DataFrame(
        {"A": [0.0, 0.0], "B": [-0.02, 0.0], "C": [0.03, 0.0]}, index=idx
    )
    res = swap_spread(base, alt, fwd)
    assert res.loc[idx[0], "in−out"] == pytest.approx(0.05)
    assert res.loc[idx[1], ["n_out", "n_in"]].tolist() == [0.0, 0.0]
    assert np.isnan(res.loc[idx[1], "in−out"])


def test_swap_spread_pooled_and_missing_as_zero() -> None:
    """合計の列で銘柄加重の差が出せ、翌月リターンの欠損は 0 とみなす。"""
    idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
    base = pd.DataFrame({"A": [True, True], "B": [False, False]}, index=idx)
    alt = pd.DataFrame({"A": [False, False], "B": [True, True]}, index=idx)
    fwd = pd.DataFrame({"A": [0.01, np.nan], "B": [0.03, 0.05]}, index=idx)
    res = swap_spread(base, alt, fwd)
    assert res["out"].tolist() == pytest.approx([0.01, 0.0])
    pooled = res["sum_in"].sum() / res["n_in"].sum() - (
        res["sum_out"].sum() / res["n_out"].sum()
    )
    assert pooled == pytest.approx(0.035)


def test_persistent_random_score_autocorrelation() -> None:
    """AR(1) の自己相関が rho に近く、rho の範囲外はエラー。"""
    like = pd.DataFrame(
        index=pd.date_range("2010-01-31", periods=240, freq="M"), columns=range(200)
    )
    z = persistent_random_score(like, rho=0.95, seed=3)
    ac = np.mean(
        [np.corrcoef(z[c].to_numpy()[1:], z[c].to_numpy()[:-1])[0, 1] for c in z]
    )
    assert 0.90 < ac < 0.97
    assert abs(float(z.to_numpy().std()) - 1.0) < 0.15
    with pytest.raises(ValueError):
        persistent_random_score(like, rho=1.0)
