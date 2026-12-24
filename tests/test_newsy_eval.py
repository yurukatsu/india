"""``scripts/newsy_eval.py`` のテスト。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from newsy_eval import (
    block_returns,
    industry_returns,
    is_newsy,
    lagged_blocks,
    newsy_regression,
    newsy_signal,
    panel_newsy_regression,
    position_sum,
    score_month_signal,
    split_month_returns,
    to_stocks,
)


def _months(n: int = 24, start: str = "2020-01-31") -> pd.DatetimeIndex:
    """月末の日付を作る。

    Args:
        n (int): 月数。
        start (str): 最初の月末。

    Returns:
        pd.DatetimeIndex: 月末の日付。
    """
    return pd.date_range(start, periods=n, freq="M")


def test_block_returns_two_month_blocks_compound() -> None:
    """第 1・2 月のブロックは 2 か月の複利で、日付は第 2 月の月末になる。"""
    idx = _months(6)
    r = pd.Series([0.1, -0.1, 0.5, 0.2, 0.2, 0.0], index=idx)
    b = block_returns(r, (1, 2))
    assert list(b.index) == [pd.Timestamp("2020-02-29"), pd.Timestamp("2020-05-31")]
    assert b.iloc[0] == pytest.approx(1.1 * 0.9 - 1)
    assert b.iloc[1] == pytest.approx(1.2 * 1.2 - 1)


def test_wrapping_block_spans_quarters() -> None:
    """``(3, 1)`` のブロックは 12 月と翌 1 月をまとめる。"""
    idx = _months(5, "2019-11-30")  # 11, 12, 1, 2, 3 月
    r = pd.Series([0.0, 0.1, 0.1, 0.0, 0.3], index=idx)
    b = block_returns(r, (3, 1))
    assert b.index[0] == pd.Timestamp("2020-01-31")
    assert b.iloc[0] == pytest.approx(1.1 * 1.1 - 1)
    assert len(b) == 1  # 3 月だけのブロックは未完


def test_lag_uses_only_completed_blocks() -> None:
    """第 2 月の予測では同じ四半期の第 1 月を使わず、前の四半期のブロックを使う。"""
    idx = _months(12)
    r = pd.Series(np.arange(1, 13) / 100, index=idx)
    lag = lagged_blocks(r, (1, 2), n_lags=2)
    feb = pd.Timestamp("2020-02-29")
    assert np.isnan(lag[1].loc[feb])
    may = pd.Timestamp("2020-05-31")
    assert lag[1].loc[may] == pytest.approx(1.01 * 1.02 - 1)  # 1〜2 月
    jun = pd.Timestamp("2020-06-30")
    assert lag[1].loc[jun] == pytest.approx(1.04 * 1.05 - 1)  # 4〜5 月
    assert lag[2].loc[jun] == pytest.approx(1.01 * 1.02 - 1)


def test_signal_has_no_lookahead() -> None:
    """月 t 以降のリターンを変えても、行 t のシグナルは変わらない。"""
    idx = _months(36)
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(size=36) / 10, index=idx)
    base = newsy_signal(r, (1, 2), 4)
    for t in idx[15:20]:
        r2 = r.copy()
        r2.loc[t:] = 9.0
        assert newsy_signal(r2, (1, 2), 4).loc[t] == pytest.approx(base.loc[t])


def test_score_month_signal_is_known_at_month_end() -> None:
    """スコア月 t のシグナルは t までのリターンだけで決まり、予測月が newsy なら符号が反転する。"""
    idx = _months(36)
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(size=(36, 3)) / 10, index=idx, columns=list("abc"))
    s = score_month_signal(r, (1, 2), 4, flip=True)
    raw = score_month_signal(r, (1, 2), 4, flip=False)
    for t in idx[14:24]:
        r2 = r.copy()
        r2.loc[r2.index > t] = 9.0
        pd.testing.assert_series_equal(
            score_month_signal(r2, (1, 2), 4).loc[t], s.loc[t]
        )
        nxt_newsy = is_newsy([t + pd.offsets.MonthEnd(1)], (1, 2)).iloc[0] == 1
        sign = -1.0 if nxt_newsy else 1.0
        np.testing.assert_allclose(s.loc[t].to_numpy(), sign * raw.loc[t].to_numpy())


def test_newsy_regression_recovers_sign_switch() -> None:
    """newsy 月で負、non-newsy 月で正の係数を作ると、差の列に負の係数が出る。"""
    idx = _months(900, "1930-01-31")
    rng = np.random.default_rng(2)
    f = is_newsy(idx, (1, 2))
    x = pd.Series(rng.normal(size=900), index=idx, name="s")
    y = pd.Series(
        np.where(f == 1, -0.3, 0.4) * x + rng.normal(scale=0.2, size=900), index=idx
    )
    tab = newsy_regression(y, x, f)
    assert tab.loc[("s", "coef"), "nm"] == pytest.approx(-0.3, abs=0.05)
    assert tab.loc[("s", "coef"), "non_nm"] == pytest.approx(0.4, abs=0.05)
    assert tab.loc[("s", "coef"), "diff"] == pytest.approx(-0.7, abs=0.07)
    assert tab.loc[("n", ""), "nm"] == 600


def test_industry_returns_use_previous_weights_and_labels() -> None:
    """月 t の業種リターンは t−1 の構成・ラベル・ウェイトで加重し、少ない業種は NaN にする。"""
    idx = _months(3)
    w = pd.DataFrame(
        [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.2, 0.3, 0.5]],
        index=idx,
        columns=list("abc"),
    )
    lab = pd.DataFrame(
        [[1, 1, 2], [1, 2, 2], [1, 2, 2]], index=idx, columns=list("abc"), dtype=float
    )
    r = pd.DataFrame(
        [[0, 0, 0], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], index=idx, columns=list("abc")
    )
    out = industry_returns(w, r, lab, min_stocks=1)
    feb = idx[1]
    assert out["ret"].loc[feb, 1.0] == pytest.approx((0.5 * 0.1 + 0.3 * 0.2) / 0.8)
    assert out["ret"].loc[feb, 2.0] == pytest.approx(0.3)
    assert out["mkt"].loc[feb, "mkt"] == pytest.approx(0.05 + 0.06 + 0.06)
    assert out["share"].loc[feb].sum() == pytest.approx(1.0)
    out2 = industry_returns(w, r, lab, min_stocks=2)
    assert np.isnan(out2["ret"].loc[feb, 2.0])
    assert out2["ret"].loc[idx[2], 2.0] == pytest.approx((0.3 * 0.2 + 0.5 * 0.3) / 0.8)


def test_panel_regression_and_to_stocks() -> None:
    """パネル回帰の差の係数と、業種の値の配布。"""
    idx = _months(300, "1990-01-31")
    rng = np.random.default_rng(3)
    f = is_newsy(idx, (1, 2))
    x = pd.DataFrame(rng.normal(size=(300, 15)), index=idx)
    y = x.mul(np.where(f == 1, -0.2, 0.2), axis=0) + rng.normal(
        scale=0.3, size=(300, 15)
    )
    tab = panel_newsy_regression(y, x, f)
    assert tab.loc["coef", "diff"] == pytest.approx(-0.4, abs=0.05)
    assert tab.loc["t", "diff"] < -10
    lab = pd.DataFrame({"s1": [0.0], "s2": [3.0]}, index=idx[:1])
    np.testing.assert_allclose(
        to_stocks(x.iloc[:1], lab).iloc[0].to_numpy(), x.iloc[0, [0, 3]].to_numpy()
    )


def test_position_sum_updates_quarterly() -> None:
    """第 1 月の和は 1・4・7・10 月末にだけ変わり、窓の外の月は入らない。"""
    idx = _months(30)
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(size=30), index=idx)
    s = position_sum(r, (1,)).dropna()
    changed = s.index[s.diff().fillna(1.0).abs() > 0]
    assert set(changed.month) <= {
        1,
        4,
        7,
        10,
        12,
    }  # 最初の値（12 月末）を除けば 1・4・7・10 月
    t = pd.Timestamp("2021-05-31")
    want = r.loc[["2020-07-31", "2020-10-31", "2021-01-31", "2021-04-30"]].sum()
    assert s.loc[t] == pytest.approx(want)


def test_split_month_returns_compounds_to_total() -> None:
    """最初の k 営業日と残りの複利は、月全体の複利に一致する。"""
    days = pd.bdate_range("2020-01-01", "2020-03-31")
    rng = np.random.default_rng(5)
    d = pd.DataFrame(rng.normal(scale=0.01, size=(len(days), 3)), index=days)
    ps, rest, tot = split_month_returns(d, 5)
    np.testing.assert_allclose(((1 + ps) * (1 + rest) - 1).to_numpy(), tot.to_numpy())
    jan = d.loc["2020-01"].iloc[:5]
    np.testing.assert_allclose(ps.iloc[0].to_numpy(), (1 + jan).prod().to_numpy() - 1)
    assert ps.index[0] == pd.Timestamp("2020-01-31")


def test_month_sum_matches_position_sum_for_quarter_first_months() -> None:
    """1・4・7・10 月の暦月版は ``position_sum((1,))`` と一致し、既定は 1・7・10 月。"""
    from newsy_eval import MAIN_MONTHS, month_sum

    idx = _months(30)
    rng = np.random.default_rng(6)
    r = pd.DataFrame(rng.normal(size=(30, 2)), index=idx)
    pd.testing.assert_frame_equal(month_sum(r, {1, 4, 7, 10}), position_sum(r, (1,)))
    assert set(MAIN_MONTHS) == {1, 7, 10}
    t = pd.Timestamp("2021-05-31")
    want = r.loc[["2020-07-31", "2020-10-31", "2021-01-31"]].sum()
    np.testing.assert_allclose(month_sum(r).loc[t].to_numpy(), want.to_numpy())
