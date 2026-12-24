"""第 9 ラウンドの部品のテスト（MLP、相場の状態、出来事の拒否、時価総額の重み、合意、損切り）。

実行: ``uv run pytest auto_research/tests/test_round9.py``（損切りの再現の確認だけ実データで 1〜2 分）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import round9, taxbuild

ME = pd.offsets.MonthEnd()


def _rank(s: pd.DataFrame) -> pd.DataFrame:
    """ユニバースで絞らない、テスト用のパーセンタイル。

    Args:
        s (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        pd.DataFrame: 月ごとの順位のパーセンタイル。
    """
    return s.rank(axis=1, pct=True)


def test_upper_lock_days() -> None:
    """帯に近く終値 = 高値の日だけが印になる（下落・高値より下の終値・帯から遠い上昇は外れる）。"""
    i = pd.bdate_range("2020-01-01", periods=4)
    ret = pd.DataFrame({"a": [0.0499, 0.0499, -0.05, 0.07]}, index=i)
    close = pd.DataFrame({"a": [105.0, 105.0, 95.0, 107.0]}, index=i)
    high = pd.DataFrame({"a": [105.0, 106.0, 100.0, 107.0]}, index=i)
    out = round9.upper_lock_days(ret, close, high)
    assert out["a"].tolist() == [True, False, False, False]


def test_monthly_window_any() -> None:
    """印は 20 営業日で消え、月末の値で拾う。"""
    i = pd.bdate_range("2020-01-01", "2020-03-31")
    f = pd.DataFrame({"a": False}, index=i)
    f.loc[pd.Timestamp("2020-01-20"), "a"] = True
    out = round9._monthly_window_any(f, 20)
    assert out["a"].tolist() == [True, False, False]


def test_event_veto_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """選んだ種類の印のある銘柄だけ 0.85 に抑える。"""
    idx = pd.date_range("2015-01-31", periods=2, freq=ME)
    score = pd.DataFrame({"a": [3.0, 3.0], "b": [2.0, 2.0], "c": [1.0, 1.0]}, index=idx)
    lock = pd.DataFrame({"a": [True, False], "b": [False, False]}, index=idx)
    bonus = pd.DataFrame({"a": [False, False], "b": [False, True]}, index=idx)
    monkeypatch.setattr(round9, "event_flags", lambda: {"lock": lock, "bonus": bonus})
    monkeypatch.setattr(round9, "cs_pct", _rank)
    out = round9.event_veto(score, ("lock",))
    assert out["a"].tolist() == [0.85, 1.0]
    assert out["b"].tolist() == pytest.approx([2 / 3, 2 / 3])
    both = round9.event_veto(score)
    assert both["b"].tolist() == pytest.approx(
        [2 / 3, 2 / 3]
    )  # 2/3 < 0.85 は変わらない
    assert both["a"].tolist() == [0.85, 1.0]


def test_consensus_min_max(monkeypatch: pytest.MonkeyPatch) -> None:
    """min は両方が高い銘柄を上に、max はどちらかが高い銘柄を上にする。片方だけの銘柄はその値。"""
    monkeypatch.setattr(round9, "cs_pct", _rank)
    i = pd.to_datetime(["2020-01-31"])
    a = pd.DataFrame({"x": [1.0], "y": [2.0], "z": [3.0], "w": [np.nan]}, index=i)
    b = pd.DataFrame({"x": [3.0], "y": [2.5], "z": [1.0], "w": [4.0]}, index=i)
    lo = round9.consensus(a, b, "min").iloc[0]
    assert lo["w"] == lo.max()  # 片方だけ（b で最上位）
    assert lo["y"] > lo["x"] and lo["y"] > lo["z"]
    hi = round9.consensus(a, b, "max").iloc[0]
    assert hi["y"] < hi["x"] and hi["y"] < hi["z"]
    with pytest.raises(ValueError):
        round9.consensus(a, b, "mean")


def test_cap_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    """重みは √ 時価総額に比例し、月の平均が 1、欠損は月の中央値。"""
    idx = pd.date_range("2015-01-31", periods=2, freq=ME)
    cap = pd.DataFrame(
        {"a": [100.0, 400.0], "b": [400.0, 400.0], "c": [np.nan, 100.0]}, index=idx
    )
    monkeypatch.setattr(round9.data, "monthly", lambda f: cap)
    tr = pd.Series(
        0.5,
        index=pd.MultiIndex.from_product(
            [idx, ["a", "b", "c"]], names=["month", "bid"]
        ),
    )
    w = pd.Series(round9.cap_weight()(tr), index=tr.index)
    m0 = w.loc[idx[0]]
    assert m0.mean() == pytest.approx(1.0)
    assert m0["b"] == pytest.approx(2 * m0["a"])
    assert m0["c"] == pytest.approx((m0["a"] + m0["b"]) / 2)
    assert w.loc[idx[1]].mean() == pytest.approx(1.0)


def test_return_since() -> None:
    """保有期間の最初の月の末から t の末までの複利。分からない銘柄は NaN。"""
    idx = pd.date_range("2020-01-31", periods=3, freq=ME)
    c = pd.DataFrame(
        {"a": np.log([1.0, 1.2, 0.9]), "b": np.log([1.0, 1.0, 1.1])}, index=idx
    )
    out = taxbuild.return_since(
        c, {"a": idx[1], "b": idx[0]}, idx[2], pd.Index(["a", "b", "z"])
    )
    assert out["a"] == pytest.approx(0.9 / 1.2 - 1)
    assert out["b"] == pytest.approx(0.1)
    assert np.isnan(out["z"])


def test_mlp_learns_signal() -> None:
    """MLP は単純な関係を学べる（予測と真の値の相関が高い）。"""
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.5, 0.5, size=(3000, 5))
    y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.normal(0, 0.02, 3000)
    p = round9._fit_mlp(X[:2500], y[:2500], X[2500:], 0)
    assert np.corrcoef(p, y[2500:])[0, 1] > 0.8


@pytest.mark.slow
def test_stop_never_triggers_matches_base() -> None:
    """損切りの下落率を届かない値にすると、損切りなしと同じウェイトになる（実データ）。"""
    from auto_research.common.round5 import load_scores

    s = load_scores()["t014"]
    base, _ = taxbuild.tax_build(s)
    same, log = taxbuild.tax_build(s, stop=taxbuild.StopRule(loss=50.0, cool=3))
    pd.testing.assert_frame_equal(base, same)
    assert log["stopped"].sum() == 0
