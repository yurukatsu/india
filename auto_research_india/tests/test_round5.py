"""第 5 ラウンド（構造のシグナルの期待リターン化）の部品のテスト（小さな合成データだけ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from auto_research_india.common import expret


def _months(start: str, n: int) -> pd.DatetimeIndex:
    """``start`` から ``n`` か月の月末。"""
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


def test_fm_coefs_recovers_joint_flag_and_rank_premia() -> None:
    """フラグ 1 本と連続値 1 本を同時に入れると、それぞれの真の係数が戻る（セクターの差も吸収する）。"""
    rng = np.random.default_rng(1)
    idx = _months("2015-01-31", 4)
    n = 300
    flag = pd.DataFrame(rng.random((4, n)) < 0.1, index=idx).astype(float)
    rank = pd.DataFrame(rng.normal(size=(4, n)), index=idx)
    sec = pd.DataFrame(np.tile(np.arange(n) % 3, (4, 1)), index=idx).astype(float)
    noise = pd.DataFrame(rng.normal(scale=1e-4, size=(4, n)), index=idx)
    y = -0.05 * flag + 0.01 * rank + 0.02 * sec + noise
    c = expret.fm_coefs(y, {"f": flag, "r": rank}, sec)
    assert np.allclose(c["f"], -0.05, atol=1e-3)
    assert np.allclose(c["r"], 0.01, atol=1e-3)


def test_fm_coefs_drops_rare_flags_in_a_month() -> None:
    """その月に 3 銘柄未満のフラグは、その月の係数を NaN にする（ほかの係数は推定する）。"""
    rng = np.random.default_rng(2)
    idx = _months("2015-01-31", 2)
    n = 100
    flag = pd.DataFrame(0.0, index=idx, columns=range(n))
    flag.iloc[0, :2] = 1.0
    flag.iloc[1, :10] = 1.0
    rank = pd.DataFrame(rng.normal(size=(2, n)), index=idx)
    y = 0.01 * rank + pd.DataFrame(rng.normal(scale=1e-4, size=(2, n)), index=idx)
    c = expret.fm_coefs(y, {"f": flag, "r": rank})
    assert np.isnan(c.loc[idx[0], "f"]) and np.isfinite(c.loc[idx[1], "f"])
    assert np.allclose(c["r"], 0.01, atol=1e-3)


def test_pit_betas_use_only_past_coefficients() -> None:
    """スコア月 t の係数は、スコア月 t 以降の係数を変えても変わらない。"""
    idx = _months("2010-01-31", 48)
    rng = np.random.default_rng(3)
    a = pd.DataFrame({"x": 0.01 + 0.002 * rng.normal(size=48)}, index=idx)
    b = a.copy()
    b.iloc[40:, 0] = 10.0
    pa = expret.pit_betas(a)
    pb = expret.pit_betas(b)
    pd.testing.assert_frame_equal(pa.iloc[:41], pb.iloc[:41])
    assert pa["x"].iloc[:36].isna().all() and pa["x"].iloc[36:].notna().all()


def test_pit_betas_shrink_weak_coefficients_to_zero() -> None:
    """|t| ≤ 1 の係数は 0 に縮む。強い係数はほとんど縮まない。"""
    idx = _months("2010-01-31", 60)
    rng = np.random.default_rng(4)
    noise = rng.normal(size=60)
    c = pd.DataFrame(
        {"weak": 0.001 * (noise - noise.mean()), "strong": 0.01 + 0.0001 * noise},
        index=idx,
    )
    p = expret.pit_betas(c).iloc[-1]
    assert p["weak"] == 0.0 or abs(p["weak"]) < 1e-4
    assert abs(p["strong"] - c["strong"].iloc[:-1].mean()) < 1e-4


def test_uniform_exposure_has_unit_variance_and_zero_for_missing() -> None:
    """連続値の露出は分散 1 程度で、値の無い構成銘柄は 0、構成外は NaN。"""
    idx = _months("2015-01-31", 1)
    x = pd.DataFrame([list(np.arange(1000.0)) + [np.nan, np.nan]], index=idx)
    valid = pd.DataFrame([[True] * 1001 + [False]], index=idx)
    e = expret.uniform_exposure(x, valid).iloc[0]
    assert abs(float(e.iloc[:1000].var()) - 1.0) < 0.01
    assert e.iloc[1000] == 0.0 and np.isnan(e.iloc[1001])


def test_expected_return_is_nan_before_any_beta() -> None:
    """どの係数も無い月の期待リターンは NaN、係数の NaN は 0 とみなす。"""
    idx = _months("2015-01-31", 2)
    b = pd.DataFrame({"x": [np.nan, 0.02], "y": [np.nan, np.nan]}, index=idx)
    e = {
        "x": pd.DataFrame([[1.0, 0.0], [1.0, 0.0]], index=idx),
        "y": pd.DataFrame([[1.0, 1.0], [1.0, 1.0]], index=idx),
    }
    out = expret.expected_return(b, e)
    assert out.iloc[0].isna().all()
    assert out.iloc[1].tolist() == [0.02, 0.0]
