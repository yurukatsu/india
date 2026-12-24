"""第 3 ラウンドで加えた部品のテスト（親との差、シグナルの変換、過剰適合の診断、組み方の格子）。

実行: ``uv run pytest auto_research/tests/test_round3.py``（実データを読むテストは数十秒）。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from auto_research.analysis.a05_overfit.run import (
    deflated_sharpe,
    expected_max_sr,
    pbo_cscv,
)
from auto_research.common import config, data, signals
from auto_research.common.evaluate import compare_monthly
from auto_research.t020_construction_grid.run import frozen, plateau
from auto_research.t021_group_balance.run import balance, theme


def _months(n: int, start: str = "2009-01-31") -> pd.DatetimeIndex:
    """``start`` から ``n`` か月の月末。"""
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


def test_compare_monthly_mean_t_and_wins() -> None:
    """差の平均は %/年、勝ち数はサブ期間ごとの差の符号の数。"""
    idx = _months(156)
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"at_excess": rng.normal(0.005, 0.02, len(idx))}, index=idx)
    new = base.copy()
    bump = np.where(idx < pd.Timestamp("2018-01-31"), 0.001, -0.002)
    new["at_excess"] = base["at_excess"] + bump
    out = compare_monthly(new, base)
    expected = float(np.mean(bump)) * 1200
    assert out["dev_diff_parent"] == pytest.approx(expected)
    assert out["dev_sub_wins"] == 2.0  # 2009–13 と 2014–17 は正、2018–21 は負
    assert np.isinf(out["dev_diff_parent_t"]) or abs(out["dev_diff_parent_t"]) > 0


def test_compare_monthly_ignores_months_outside_dev() -> None:
    """開発期間の外の月の差は数えない。"""
    idx = _months(200, "2008-01-31")
    base = pd.DataFrame({"at_excess": 0.0}, index=idx)
    new = base.copy()
    new.loc[idx < config.EVAL_START, "at_excess"] = 1.0
    new.loc[idx > config.DEV_END, "at_excess"] = 1.0
    out = compare_monthly(new, base)
    assert out["dev_diff_parent"] == 0.0
    assert out["dev_sub_wins"] == 0.0


def test_changes_are_percentile_differences(monkeypatch: pytest.MonkeyPatch) -> None:
    """``changes`` は構成銘柄の中のパーセンタイルの ``lag`` か月の差。"""
    idx = _months(3)
    mem = pd.DataFrame(True, index=idx, columns=["a", "b", "c", "d"])
    monkeypatch.setattr(data, "members", lambda: mem)
    panel = pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, np.nan]],
        index=idx,
        columns=mem.columns,
    )
    d = signals.changes({"x": panel}, lag=1)["d1:x"]
    assert d.iloc[0].isna().all()
    # 1 か月目のパーセンタイル (0.125, 0.375, 0.625, 0.875) → 2 か月目は逆順
    assert d.iloc[1].tolist() == pytest.approx([0.75, 0.25, -0.25, -0.75])
    assert np.isnan(d.iloc[2]["d"])


def test_peer_ranks_against_whole_sector_on_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """大きい産業グループはその中で、小さい産業グループの銘柄はセクター全体（大きいグループの銘柄も含む）、
    セクターも小さければユニバース全体と比べる。"""
    idx = _months(1)
    cols = list("abcdefghij")
    mem = pd.DataFrame(True, index=idx, columns=cols)
    monkeypatch.setattr(data, "members", lambda: mem)
    # a〜h: 産業グループ 1010（8 銘柄）、i: 1020（1 銘柄、セクター 10 は 9 銘柄）、j: 2010（セクター 20 は 1 銘柄）
    codes = [10101010] * 8 + [10201010, 20101010]
    monkeypatch.setattr(
        signals, "gics", lambda: pd.DataFrame([codes], index=idx, columns=cols)
    )
    scope = signals.peer_scope(level=4, min_n=8).iloc[0]
    assert scope[list("abcdefgh")].eq(4.0).all()
    assert scope["i"] == 2.0 and scope["j"] == 0.0
    values = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 4.5, 100.0]
    panel = pd.DataFrame([values], index=idx, columns=cols)
    p = signals.peer({"x": panel})["peer:x"].iloc[0]
    assert p["h"] == pytest.approx(0.5 / 8) and p["a"] == pytest.approx(7.5 / 8)
    # i（4.5）はセクター 10 の 9 銘柄の中で 5 位（下から）
    assert p["i"] == pytest.approx(4.5 / 9)
    # j（100）は全 10 銘柄の中で最上位
    assert p["j"] == pytest.approx(9.5 / 10)


def test_peer_scope_on_real_data() -> None:
    """実データで、比べる範囲の構成銘柄が下限以上ある。"""
    month = pd.Timestamp("2015-06-30")
    scope = signals.peer_scope(level=4, min_n=8).loc[month].dropna()
    code = signals.gics().loc[month].reindex(scope.index)
    assert set(scope.unique()) <= {4.0, 2.0, 0.0}
    ig_size = (code // 10_000).map((code // 10_000).value_counts())
    sec_size = (code // 1_000_000).map((code // 1_000_000).value_counts())
    assert (ig_size[scope == 4.0] >= 8).all()
    assert (sec_size[scope == 2.0] >= 8).all()
    assert (ig_size[scope == 2.0] < 8).all()
    assert scope.eq(4.0).mean() > 0.8


def test_fundamentals_excludes_price_based() -> None:
    """企業データの選別で価格・売買由来の core と予想改訂を落とす。"""
    idx = _months(1)
    p = pd.DataFrame([[1.0]], index=idx, columns=["a"])
    sig = {
        "core:roe_act": p,
        "core:mom12": p,
        "core:rev3p": p,
        "hc:hc_all": p,
        "px:vol_3m": p,
    }
    assert sorted(signals.fundamentals(sig)) == ["core:roe_act", "hc:hc_all"]


def test_theme_mapping_and_balance() -> None:
    """テーマの割り当てと、テーマの本数に応じた尺度。"""
    assert theme("core:bp_act") == "value"
    assert theme("core:rev3p") == "analyst"
    assert theme("core:mv") == "size"
    assert theme("px:lcap") == "size"
    assert theme("dn:id_12_2") == "daynight"
    X = pd.DataFrame(
        {"core:bp_act": [1.0, 0.0], "core:ep_act": [1.0, 0.0], "rep:rri": [1.0, 0.0]}
    )
    Xb, counts = balance(X)
    assert counts["value"] == 2 and counts["esg"] == 1
    assert Xb["core:bp_act"].tolist() == pytest.approx(
        [0.5 + 0.5 / math.sqrt(2), 0.5 - 0.5 / math.sqrt(2)]
    )
    assert Xb["rep:rri"].tolist() == pytest.approx([1.0, 0.0])


def test_plateau_and_frozen_score() -> None:
    """台地の高さは上下左右との平均。据え置きのスコアは判断月の値を使う。"""
    grid = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    assert plateau(grid).round(2).values.tolist() == [[2.0, 2.33], [2.67, 3.0]]
    months = data.score_months()[:6]
    score = pd.DataFrame(
        np.arange(6 * 2, dtype=float).reshape(6, 2), index=months, columns=["a", "b"]
    )
    f = frozen(score, 3)
    assert f.loc[months[1]].tolist() == score.loc[months[0]].tolist()
    assert f.loc[months[3]].tolist() == score.loc[months[3]].tolist()


def test_pbo_detects_dominant_and_random_strategies() -> None:
    """常に勝つ戦略があれば PBO は 0、ランダムな戦略だけなら平均して 0.5 前後。"""
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 0.02, (120, 10)))
    dominant = noise.copy()
    dominant[0] = noise[0] + 0.05
    pbo, _ = pbo_cscv(dominant, n_blocks=8)
    assert pbo == 0.0
    _, detail = pbo_cscv(noise, n_blocks=8)
    assert len(detail) == math.comb(8, 4)
    # 1 回の乱数では 0.2〜0.8 とばらつくので、20 回の平均で見る
    draws = [
        pbo_cscv(
            pd.DataFrame(np.random.default_rng(s).normal(0, 0.02, (120, 10))),
            n_blocks=8,
        )[0]
        for s in range(20)
    ]
    assert 0.35 < float(np.mean(draws)) < 0.65


def test_deflated_sharpe_monotone() -> None:
    """試した数が多いほど基準の SR は高く、DSR は低い。"""
    assert expected_max_sr(100, 0.01) == pytest.approx(0.2531, abs=1e-3)
    assert expected_max_sr(1000, 0.01) > expected_max_sr(10, 0.01)
    x = pd.Series(np.random.default_rng(2).normal(0.006, 0.02, 156))
    assert deflated_sharpe(x, expected_max_sr(10, 0.01)) > deflated_sharpe(
        x, expected_max_sr(1000, 0.01)
    )
