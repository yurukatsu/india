"""季節のシグナル（:mod:`auto_research_india.common.sig_season`）のテスト（小さな合成データだけ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research_india.common import sig_season as ss
from auto_research_india.common import standalone as sa


def _months(start: str, n: int) -> pd.DatetimeIndex:
    """``start`` から ``n`` か月の月末。"""
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


def _pf_from_returns(r: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """月次リターンから ``price_features`` と同じ定義の ``mom_12_1``・``rev_1m`` を作る。"""
    p = (1.0 + r).cumprod()
    return {"mom_12_1": p.shift(1) / p.shift(12) - 1.0, "rev_1m": p / p.shift(1) - 1.0}


def test_trailing_12m_is_april_to_march() -> None:
    """3 月の値は 4 月〜3 月の 12 か月の複利。窓の外（t−12 以前・t+1 以後）を変えても変わらない。"""
    idx = _months("2009-01-31", 30)
    rng = np.random.default_rng(1)
    r = pd.DataFrame({"a": rng.normal(0.01, 0.08, 30)}, index=idx)
    t = pd.Timestamp("2011-03-31")
    out = ss.trailing_12m(_pf_from_returns(r))
    win = r.loc["2010-04-30":"2011-03-31", "a"]
    assert len(win) == 12
    assert out.loc[t, "a"] == pytest.approx(float((1.0 + win).prod() - 1.0))
    # 窓の外を動かす
    r2 = r.copy()
    r2.loc["2010-03-31", "a"] += 0.5  # t−12 の月（4 月の前）
    r2.loc["2011-04-30", "a"] -= 0.5  # t+1 の月
    assert ss.trailing_12m(_pf_from_returns(r2)).loc[t, "a"] == pytest.approx(
        out.loc[t, "a"]
    )
    # 窓の中（最初の 4 月）を動かすと変わる
    r3 = r.copy()
    r3.loc["2010-04-30", "a"] += 0.5
    assert ss.trailing_12m(_pf_from_returns(r3)).loc[t, "a"] != pytest.approx(
        out.loc[t, "a"]
    )


def test_only_month_keeps_target_month() -> None:
    """順位のシグナルは対象の月だけ値を残す。"""
    idx = _months("2010-01-31", 24)
    p = pd.DataFrame({"a": np.arange(24.0), "b": np.arange(24.0)}, index=idx)
    out = ss.only_month(p, 3)
    assert out.notna().all(axis=1).tolist() == list(idx.month == 3)
    assert out.loc["2011-03-31", "a"] == 14.0


def test_only_month_flag_is_false_elsewhere() -> None:
    """フラグは対象の月だけ残し、ほかの月は全部 False（欠損も False）。"""
    idx = _months("2010-01-31", 13)
    f = pd.DataFrame({"a": [True] * 13, "b": [np.nan] * 13}, index=idx)
    out = ss.only_month_flag(f, 1)
    assert out.dtypes.unique().tolist() == [np.dtype(bool)]
    assert out["a"].tolist() == list(idx.month == 1)
    assert not out["b"].any()


def test_signal_constants_follow_plan() -> None:
    """計画どおりの名前・種類・向き・有効な月と、季節性の判定の下限。"""
    assert [(n, k, s, m) for n, k, s, m, _ in ss.SIGNALS] == [
        ("sea:fy_loser", "rank", 1, 3),
        ("sea:budget_psu", "flag", -1, 1),
    ]
    assert (ss.MIN_ACTIVE, ss.MIN_SUB) == (10, 3)


@pytest.fixture
def fake_base(monkeypatch: pytest.MonkeyPatch) -> tuple[pd.DatetimeIndex, list[str]]:
    """評価の部品の共通データ（構成銘柄・翌月リターン・セクター・規模）を合成データに差し替える。"""
    idx = _months("2010-01-31", 24)
    cols = [f"s{i}" for i in range(80)]
    rng = np.random.default_rng(0)
    mem = pd.DataFrame(True, index=idx, columns=cols)
    nxt = pd.DataFrame(rng.normal(0, 0.05, (24, 80)), index=idx, columns=cols)
    sec = pd.DataFrame(
        np.tile(np.arange(80) % 2 + 10.0, (24, 1)), index=idx, columns=cols
    )
    size = pd.DataFrame(
        np.tile(np.arange(80) % 3 + 1.0, (24, 1)), index=idx, columns=cols
    )
    monkeypatch.setattr(sa, "_base", lambda: (mem, nxt))
    monkeypatch.setattr(sa, "sector_groups", lambda: sec)
    monkeypatch.setattr(sa, "size_groups", lambda: size)
    monkeypatch.setattr(sa, "_demeaned_cached", lambda kind: np.zeros((24, 80)))
    return idx, cols


def test_harness_treats_off_season_as_inactive(
    fake_base: tuple[pd.DatetimeIndex, list[str]],
) -> None:
    """季節の月以外は、順位（有効な銘柄 0）もフラグ（フラグ銘柄 0）も指標から外れる。"""
    idx, cols = fake_base
    rng = np.random.default_rng(2)
    score = ss.only_month(
        pd.DataFrame(rng.normal(size=(24, 80)), index=idx, columns=cols), 3
    )
    rf = sa.rank_frame(score)
    assert rf["q5_ew"].notna().tolist() == list(idx.month == 3)
    flag = ss.only_month_flag(
        pd.DataFrame(rng.random((24, 80)) < 0.2, index=idx, columns=cols), 1
    )
    ff = sa.flag_frame(flag, -1)
    assert ff["q5_ew"].notna().tolist() == list(idx.month == 1)
    assert (ff.loc[idx.month != 1, "n_flag"] == 0).all()


def test_by_calendar_month_target_and_other() -> None:
    """暦の月ごとの要約と、対象の月・ほかの月の行。"""
    idx = _months("2010-01-31", 36)
    s = pd.Series(
        np.where(idx.month == 3, 0.03, 0.0) + 0.001 * (np.arange(36) % 4), index=idx
    )
    out = ss.by_calendar_month(s, 3)
    assert int(out.loc["target", "n"]) == 3
    assert int(out.loc["other", "n"]) == 33
    assert out.loc["target", "mean_pct"] == pytest.approx(out.loc[3, "mean_pct"])
    assert out.loc["target", "mean_pct"] > out.loc["other", "mean_pct"]
