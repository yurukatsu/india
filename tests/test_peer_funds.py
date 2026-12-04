"""``scripts/peer_funds.py`` のテスト。

eVestment の書き出しと同じ形の小さな xlsx を作って読み込みを確かめ、指標の計算を手計算と比べる。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from peer_funds import (
    calendar_excess,
    load_evestment,
    load_peers,
    rolling_rank,
    style_regression,
    summary_stats,
    trailing_table,
    window_table,
)


def _write_evestment(
    path: Path,
    returns: list[float | str],
    bench: list[float],
    fee: str = "Gross of Fees",
    bm_name: str = "MSCI India-ND",
) -> None:
    """eVestment と同じ配置（新しい月が上）の Analysis / Returns シートを書く。

    Args:
        path (Path): 書き出し先。
        returns (list[float | str]): 古い月から順のリターン（``"---"`` を含めてよい）。
        bench (list[float]): 古い月から順のベンチマーク。
        fee (str): 注記に入れる手数料の扱い。
        bm_name (str): ベンチマークの列名。
    """
    n = len(returns)
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")[::-1]
    analysis = pd.DataFrame(
        [
            ["Firm X"],
            ["Product Y"],
            [None],
            [f"Vehicle Type: SA - Composite - Z - {fee}.  Monthly"],
        ]
    )
    rows = [["Firm X", None, None, None, None, None], ["Product Y"] + [None] * 5]
    rows += [[None] * 6, [None] * 6]
    rows.append(
        [
            "Date",
            "Return",
            "Share Class AUM (Million)",
            "Growth of 1000",
            "Cumulative Return",
            bm_name,
        ]
    )
    for d, r, b in zip(dates, returns[::-1], bench[::-1], strict=True):
        rows.append([d, r, "---", None, None, b])
    rows.append(["Vehicle Type: note", None, None, None, None, None])
    with pd.ExcelWriter(path) as w:
        analysis.to_excel(w, sheet_name="Analysis", header=False, index=False)
        pd.DataFrame(rows).to_excel(w, sheet_name="Returns", header=False, index=False)


def test_load_evestment_dates_and_missing(tmp_path: Path) -> None:
    """月初の日付が月末にそろい、古い順に並び、``---`` が NaN になる。"""
    p = tmp_path / "A.xlsx"
    _write_evestment(p, [0.01, "---", 0.03], [0.0, 0.01, 0.02], fee="Net of Fees")
    f = load_evestment(p)
    assert f.fee_basis == "net"
    assert f.benchmark == "MSCI India-ND"
    assert list(f.returns.index) == list(
        pd.date_range("2020-01-31", periods=3, freq="M")
    )
    assert f.returns.iloc[0] == pytest.approx(0.01)
    assert np.isnan(f.returns.iloc[1])
    assert f.benchmark_returns.iloc[2] == pytest.approx(0.02)


def test_load_peers_nd_and_meta(tmp_path: Path) -> None:
    """ND はファイル間の中央値で、GD をベンチマークに持つファイルは ND に使わない。"""
    _write_evestment(tmp_path / "A.xlsx", [0.01, 0.02], [0.005, 0.01])
    _write_evestment(tmp_path / "B.xlsx", [0.0, 0.01], [0.005, 0.01])
    _write_evestment(
        tmp_path / "C.xlsx", [0.0, 0.01], [0.9, 0.9], bm_name="MSCI India-GD"
    )
    ret, meta, nd = load_peers(tmp_path)
    assert list(ret.columns) == ["A", "B", "C"]
    assert nd.tolist() == pytest.approx([0.005, 0.01])
    assert meta.loc["A", "nd_max_abs_diff"] == pytest.approx(0.0)
    assert np.isnan(meta.loc["C", "nd_max_abs_diff"])


def test_summary_stats_by_hand() -> None:
    """年率の幾何超過・TE・捕捉率を手計算と比べる。"""
    r = pd.Series([0.02, -0.01, 0.03, 0.01])
    b = pd.Series([0.01, -0.02, 0.02, 0.0])
    s = summary_stats(r, b)
    ann = np.prod(1 + r) ** 3 - 1
    ann_b = np.prod(1 + b) ** 3 - 1
    assert s["excess"] == pytest.approx(ann - ann_b)
    assert s["te"] == pytest.approx((r - b).std() * np.sqrt(12))
    assert s["down_capture"] == pytest.approx(-0.01 / -0.02)
    assert s["up_capture"] == pytest.approx(
        np.mean([0.02, 0.03]) / np.mean([0.01, 0.02])
    )


def test_window_table_drops_short_history() -> None:
    """期間の途中から始まるファンドは落とし、順位は超過の大きい順。"""
    idx = pd.date_range("2020-01-31", periods=24, freq="M")
    b = pd.Series(0.01, index=idx)
    df = pd.DataFrame(
        {"a": b + 0.001, "b": b + 0.002, "late": (b + 0.01).where(idx > idx[5])}
    )
    t = window_table(df, b, idx[0], idx[-1])
    assert list(t.index) == ["b", "a"]
    assert t["rank_excess"].tolist() == [1.0, 2.0]
    assert t["pct_excess"].tolist() == [0.0, 1.0]


def test_trailing_table_quartiles() -> None:
    """ピアの分布は target を除いて計算する。"""
    idx = pd.date_range("2015-01-31", periods=36, freq="M")
    b = pd.Series(0.0, index=idx)
    df = pd.DataFrame({f"p{i}": pd.Series(i / 1200, index=idx) for i in range(5)})
    df["comp_ew"] = 10 / 1200
    t = trailing_table(df, b, idx[-1], years=(1, 3))
    assert t.loc["3 年", "rank"] == 1.0
    peers = [np.expm1(np.log1p(i / 1200) * 12) for i in range(5)]
    assert t.loc["1 年", "peer_median"] == pytest.approx(np.median(peers))


def test_rolling_rank_uses_only_window() -> None:
    """窓の外の月を変えても、その月の順位は変わらない（先読み・後読みなし）。"""
    idx = pd.date_range("2015-01-31", periods=30, freq="M")
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0.01, 0.05, 30), index=idx)
    df = pd.DataFrame(
        {"comp_ew": b + rng.normal(0, 0.01, 30), "x": b + rng.normal(0, 0.01, 30)}
    )
    base = rolling_rank(df, b, window=12)
    df2 = df.copy()
    df2.iloc[-1] = 1.0
    alt = rolling_rank(df2, b, window=12)
    pd.testing.assert_frame_equal(base.iloc[:-1], alt.iloc[:-1])
    assert base.index[0] == idx[11]


def test_calendar_excess_partial_year() -> None:
    """月数が足りない年は NaN、満たす年は複利の差。"""
    idx = pd.date_range("2020-01-31", periods=18, freq="M")
    b = pd.Series(0.0, index=idx)
    out = calendar_excess(pd.DataFrame({"a": b + 0.01}), b)
    assert out.loc[2020, "a"] == pytest.approx(1.01**12 - 1)
    assert np.isnan(out.loc[2021, "a"])


def test_style_regression_recovers_loadings() -> None:
    """既知の市場ベータ・スタイル感応度・アルファを回帰で取り戻す。"""
    idx = pd.date_range("2010-01-31", periods=240, freq="M")
    rng = np.random.default_rng(2)
    styles = pd.DataFrame(
        {"Size": rng.normal(0, 0.03, 240), "Momentum": rng.normal(0, 0.03, 240)},
        index=idx,
    )
    m = pd.Series(rng.normal(0.01, 0.05, 240), index=idx)
    ex = (
        0.002
        - 0.1 * m
        + 0.3 * styles["Size"]
        + 0.2 * styles["Momentum"]
        + rng.normal(0, 0.002, 240)
    )
    res = style_regression(pd.DataFrame({"f": ex}), m, styles)
    c = res["coef"].loc["f"]
    assert c["alpha"] == pytest.approx(0.024, abs=0.004)
    assert c["market"] == pytest.approx(-0.1, abs=0.01)
    assert c["Size"] == pytest.approx(0.3, abs=0.02)
    assert c["Momentum"] == pytest.approx(0.2, abs=0.02)
    assert res["fit"].loc["f", "r2"] > 0.9
