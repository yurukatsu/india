"""a15（期待リターンの傾き）のテスト: 時点の合わせ方、値の無い列の扱い、仕分けの基準。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from auto_research.analysis.a15_expected_return import run as a15


def _panel(rng: np.random.Generator, months: int, names: int) -> pd.DataFrame:
    idx = pd.date_range("2009-01-31", periods=months, freq=pd.offsets.MonthEnd())
    return pd.DataFrame(
        rng.standard_normal((months, names)), index=idx, columns=range(names)
    )


def test_slopes_use_the_signal_k_months_before_the_return() -> None:
    rng = np.random.default_rng(0)
    z = _panel(rng, 60, 200)
    # 月 τ のリターンは、2 か月前の値だけで決まる
    ret = 0.02 * z.shift(2).fillna(0.0) + 0.001 * _panel(rng, 60, 200)
    b = a15.slopes([z], ks=(1, 2, 3), ret=ret)[0].iloc[3:]
    assert abs(b[2].mean() - 0.02) < 5e-4
    assert abs(b[1].mean()) < 5e-4
    assert abs(b[3].mean()) < 5e-4


def test_slopes_never_read_the_same_month() -> None:
    rng = np.random.default_rng(1)
    z = _panel(rng, 40, 100)
    ret = 0.02 * z  # 同じ月にしか効かない（使えば先読み）
    b = a15.slopes([z], ks=(1, 2), ret=ret)[0]
    assert b.abs().mean().max() < 5e-3


def test_mask_is_taken_at_formation() -> None:
    rng = np.random.default_rng(2)
    z = _panel(rng, 40, 200)
    big = pd.DataFrame(
        np.arange(40)[:, None] % 2 == np.arange(200)[None, :] % 2,
        index=z.index,
        columns=z.columns,
    )
    # 形成月に印のある銘柄だけ効く
    ret = (0.03 * z.where(big, 0.0)).shift(1).fillna(0.0)
    on = a15.slopes([z], mask=big, ks=(1,), ret=ret)[0].iloc[1:]
    off = a15.slopes([z], mask=~big, ks=(1,), ret=ret)[0].iloc[1:]
    assert np.allclose(on[1], 0.03)
    assert np.allclose(off[1], 0.0)


def test_ols_drops_only_the_constant_column() -> None:
    x = np.arange(40.0)
    b = a15.ols(3 * x + 1, [x, np.zeros(40)])
    assert abs(b[0] - 3) < 1e-9
    assert np.isnan(b[1])
    assert np.isnan(a15.ols(x[:5], [x[:5]])).all()


def test_judge() -> None:
    good = {"m1_3_t": 2.5, "m1_12_t": 1.0}
    assert a15.judge("score", good, [1.0, 1.0, -1.0], 0.5) == "足せる"
    assert a15.judge("score", good, [1.0, -1.0, -1.0], 0.5) == "弱い"
    assert a15.judge("score", good, [1.0, 1.0, 1.0], -0.5) == "弱い"
    assert a15.judge("flag", good, [1.0, 1.0, 1.0], 0.5) == "足さない"
