"""a16（期待リターン → 最適化の、TE と運用額ごとの成績）のテスト。

実行: ``uv run pytest auto_research/tests/test_a16_er_frontier.py``。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.analysis.a15_expected_return.run import calibrate
from auto_research.analysis.a16_er_frontier import by_size, calibration
from auto_research.analysis.a16_er_frontier.run import nearest_parts, saved_weights
from auto_research.common import config, data, round11


def test_nearest_parts_is_clipped() -> None:
    """戦略に置く割合は 5% 刻みで、100% を超えない。"""
    assert nearest_parts(5.0, 10.0) == 10
    assert nearest_parts(12.0, 10.0) == 20
    assert nearest_parts(0.01, 10.0) == 1


def test_split_excess_adds_up_and_uses_whole_universe() -> None:
    """3 つの寄与の和は超過に等しい。小型の平均は、戦略が持った銘柄だけでなくユニバース全体で取る。"""
    w = saved_weights("t063")
    x = by_size.split_excess(w)
    parts = x[list(by_size.PARTS)].sum(axis=1)
    assert float((parts - x["excess"]).abs().max()) < 1e-12
    # 一度も持たなかった銘柄の列（ウェイト 0）を足しても、答えは変わらない
    wide = w.reindex(columns=w.columns.union(data.members().columns)).fillna(0.0)
    pd.testing.assert_frame_equal(x, by_size.split_excess(wide))
    # 全部を小型の等ウェイトで持てば、小型の銘柄選択の寄与は 0
    size = data.mask_universe(by_size.size_bucket())
    small = (size == 3).loc[config.EVAL_START : config.DEV_END]
    ew = small.div(small.sum(axis=1), axis=0).astype(float)
    y = by_size.split_excess(ew)
    assert float(y["small_pick"].abs().max()) < 2e-3
    assert float(y["lm_pick"].abs().max()) < 1e-12


def test_calibrate_slope_is_one_for_true_forecast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """期待リターンが正しければ傾きは 1、2 倍に見積もれば 0.5。銘柄が足りない月は数えない。

    Args:
        monkeypatch (pytest.MonkeyPatch): 差し替え用。
    """
    from auto_research.analysis.a15_expected_return import run as a15

    rng = np.random.default_rng(3)
    idx = pd.date_range("2012-01-31", periods=60, freq=pd.offsets.MonthEnd())
    cols = [f"n{i}" for i in range(80)]
    mu = pd.DataFrame(rng.normal(0, 0.1, (60, 80)), index=idx, columns=cols)
    noise = pd.DataFrame(rng.normal(0, 0.01, (60, 80)), index=idx, columns=cols)
    ret = mu.shift(1).fillna(0.0) / 12.0 + noise
    monkeypatch.setattr(a15, "_returns", lambda: ret)
    start = idx[0]
    assert calibrate(mu, (1,), start, min_n=40)["slope"] == pytest.approx(1.0, abs=0.1)
    half = calibrate(2.0 * mu, (1,), start, min_n=40)["slope"]
    assert half == pytest.approx(0.5, abs=0.05)
    # 80 銘柄しか無いので、既定の 100 銘柄では数える月が 1 つも残らない
    with np.errstate(all="ignore"):
        assert np.isnan(calibrate(mu, (1,), start)["slope"])


def test_er_panel_matches_build_inputs() -> None:
    """診断の期待リターンは、最適化に入れたものと同じ式・同じ係数で作られている。"""
    from auto_research.common.features import size_bucket
    from auto_research.common.round5 import load_scores
    from auto_research.common.round10 import psu_flag

    score = load_scores()["t014"]
    mu = calibration.er_panel(score)
    t = pd.Timestamp("2016-06-30")
    coef = round11.er_coefs(score).loc[t]
    z = round11.z_panel(score).loc[t].dropna()
    small = (data.mask_universe(size_bucket()).loc[t] == 3).reindex(z.index)
    want = np.where(small, coef["small"], coef["big"]) * z
    want = want + coef["psu"] * psu_flag().loc[t].reindex(z.index).fillna(False)
    assert np.allclose(mu.loc[t].dropna().reindex(z.index), want)
