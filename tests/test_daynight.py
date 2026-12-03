"""``scripts/build_daynight.py`` のテスト（合成データ）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_module(name: str) -> ModuleType:
    """スクリプトをモジュールとして読み込む（``scripts/`` を import パスに足す）。

    Args:
        name (str): スクリプト名（拡張子なし）。

    Returns:
        ModuleType: 読み込んだモジュール。
    """
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dn = _load_module("build_daynight")


def _synthetic(
    n_days: int = 1400, n_stocks: int = 6, seed: int = 0
) -> dict[str, pd.DataFrame]:
    """幾何ブラウン運動の始値・終値と出来高の合成パネルを作る。

    Args:
        n_days (int): 営業日数。
        n_stocks (int): 銘柄数。
        seed (int): 乱数の種。

    Returns:
        dict[str, pd.DataFrame]: ``adj_open``, ``adj_close``, ``unadj_*``, ``unadj_volume`` など。
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    cols = [f"S{i}" for i in range(n_stocks)]
    lon = rng.normal(0.0005, 0.01, (n_days, n_stocks))
    lid = rng.normal(-0.0003, 0.015, (n_days, n_stocks))
    lc = np.cumsum(lon + lid, axis=0) + np.log(100.0)
    lo = lc - lid
    close = pd.DataFrame(np.exp(lc), idx, cols)
    open_ = pd.DataFrame(np.exp(lo), idx, cols)
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = pd.DataFrame(rng.lognormal(10, 1, (n_days, n_stocks)), idx, cols)
    return {
        "adj_open": open_,
        "adj_close": close,
        "adj_high": high,
        "adj_low": low,
        "unadj_open": open_,
        "unadj_close": close,
        "unadj_high": high,
        "unadj_low": low,
        "unadj_volume": vol,
    }


def test_identity_exact_and_on_matches_open() -> None:
    """``lr = lid + lon`` が厳密に成り立ち、``lon`` は ``log(O / C_prev)`` と一致する。"""
    raw = _synthetic()
    d = dn.decompose_daily(raw["adj_open"], raw["adj_close"])
    v = d["valid"]
    resid = (d["lr"] - d["lid"] - d["lon"]).where(v)
    assert np.nanmax(np.abs(resid.to_numpy())) < 1e-12
    on_direct = np.log(raw["adj_open"] / raw["adj_close"].shift(1)).where(v)
    assert np.allclose(d["lon"].where(v), on_direct, equal_nan=True, atol=1e-12)
    # 1 日目は前日終値が無いので無効
    assert not v.iloc[0].any()
    assert v.iloc[1:].all().all()


def test_missing_and_gap_handling() -> None:
    """始値の欠損は無効日、短い空白は前日終値を飛ばし、長い空白の直後は無効。"""
    raw = _synthetic(n_days=30, n_stocks=2)
    o, c = raw["adj_open"].copy(), raw["adj_close"].copy()
    o.iloc[5, 0] = np.nan  # 始値だけ欠損
    o.iloc[10:13, 1] = np.nan  # 3 日の売買停止
    c.iloc[10:13, 1] = np.nan
    o.iloc[20:26, 0] = np.nan  # 6 日の売買停止（MAX_GAP_DAYS 超）
    c.iloc[20:26, 0] = np.nan
    d = dn.decompose_daily(o, c, max_gap=5)
    assert not d["valid"].iloc[5, 0]
    assert d["valid"].iloc[6, 0]  # 前日終値はある
    assert d["valid"].iloc[13, 1]
    assert d["lr"].iloc[13, 1] == pytest.approx(np.log(c.iloc[13, 1] / c.iloc[9, 1]))
    assert not d["valid"].iloc[26, 0]  # 6 日の空白の直後
    assert d["valid"].iloc[27, 0]
    # 0 以下の価格は欠損扱い
    o2 = o.copy()
    o2.iloc[3, 1] = 0.0
    assert not dn.decompose_daily(o2, c)["valid"].iloc[3, 1]


def test_zero_overnight_flag() -> None:
    """始値 = 前日終値の日に ``zero_on`` が立つ。"""
    raw = _synthetic(n_days=10, n_stocks=1)
    o, c = raw["adj_open"].copy(), raw["adj_close"]
    o.iloc[4, 0] = c.iloc[3, 0]
    d = dn.decompose_daily(o, c)
    assert d["zero_on"].iloc[4, 0]
    assert d["zero_on"].sum().sum() == 1
    assert d["lid"].iloc[4, 0] == pytest.approx(d["lr"].iloc[4, 0])


def test_adjusted_volume_handles_split() -> None:
    """分割の前後で調整済み出来高が比べられる。"""
    idx = pd.bdate_range("2020-01-01", periods=4)
    uv = pd.DataFrame({"A": [100.0, 100.0, 200.0, 200.0]}, index=idx)
    uc = pd.DataFrame({"A": [10.0, 10.0, 5.0, 5.0]}, index=idx)
    ac = pd.DataFrame({"A": [5.0, 5.0, 5.0, 5.0]}, index=idx)
    assert dn.adjusted_volume(uv, uc, ac)["A"].tolist() == [200.0] * 4


def test_volume_split_monthly_median() -> None:
    """月ごとに中央値で分け、日数が足りない月は分けない。"""
    idx = pd.bdate_range("2020-01-01", "2020-02-29")
    rng = np.random.default_rng(1)
    v = pd.DataFrame({"A": rng.lognormal(0, 1, len(idx))}, index=idx)
    valid = pd.DataFrame(True, index=idx, columns=["A"])
    valid.loc["2020-02-05":, "A"] = False  # 2 月は 3 日しか有効日が無い
    low, high = dn.volume_split(v, valid, min_days=6)
    jan = idx.month == 1
    med = v.loc[jan, "A"].median()
    assert (low.loc[jan, "A"] == (v.loc[jan, "A"] < med)).all()
    assert (high.loc[jan, "A"] == (v.loc[jan, "A"] > med)).all()
    assert not (low.loc[~jan, "A"] | high.loc[~jan, "A"]).any()
    assert not (low & high).any().any()


def test_circuit_exclusion_next_valid_day() -> None:
    """張り付き日と、その銘柄の次の有効日を除く。"""
    idx = pd.bdate_range("2020-01-01", periods=6)
    hits = pd.DataFrame({"A": [False, True, False, False, False, True]}, index=idx)
    valid = pd.DataFrame({"A": [True, True, False, False, True, True]}, index=idx)
    ex = dn.circuit_exclusion(hits, valid)
    assert ex["A"].tolist() == [False, True, False, False, True, True]


def test_window_sum_alignment() -> None:
    """12-2 は月 t−11..t−1、1 は月 t、60-13 は t−59..t−12。"""
    idx = pd.date_range("2010-01-31", periods=80, freq="M")
    x = pd.DataFrame({"A": np.arange(80, dtype=float)}, index=idx)
    s = dn.window_sum(x, *dn.WINDOWS["12_2"])
    assert s["A"].iloc[20] == sum(range(9, 20))
    assert dn.window_sum(x, *dn.WINDOWS["1"])["A"].iloc[20] == 20
    assert dn.window_sum(x, *dn.WINDOWS["60_13"])["A"].iloc[70] == sum(range(11, 59))
    assert np.isnan(s["A"].iloc[10])


def _build(raw: dict[str, pd.DataFrame]) -> tuple[dict, dict, dict]:
    """値幅制限の検出を省いて :func:`build_all` と同じ流れを回す。"""
    daily = dn.decompose_daily(
        raw["adj_open"], raw["adj_close"], raw["adj_high"], raw["adj_low"]
    )
    valid = daily["valid"]
    vol = dn.adjusted_volume(raw["unadj_volume"], raw["unadj_close"], raw["adj_close"])
    low, high = dn.volume_split(vol, valid)
    circ = pd.DataFrame(False, index=valid.index, columns=valid.columns)
    circ.iloc[100, 0] = True
    excl = dn.circuit_exclusion(circ, valid)
    daily.update({"vol": vol, "low": low, "high": high, "circ": circ, "xc_excl": excl})
    masks = {"all": valid, "low": low, "high": high, "xc": valid & ~excl}
    monthly = dn.monthly_aggregates(daily, masks)
    return daily, monthly, dn.build_signals(monthly)


def test_signals_identity_and_manual_values() -> None:
    """窓のシグナルで ``r = id + on``、手計算と一致、低 + 高 ≤ 全体の日数。"""
    raw = _synthetic()
    daily, monthly, sig = _build(raw)
    assert set(sig) == set(dn.DESCRIPTIONS)
    for w in list(dn.WINDOWS) + ["12_2_xc"]:
        r, i, o = sig[f"r_{w}"], sig[f"id_{w}"], sig[f"on_{w}"]
        both = r.notna()
        assert both.any().any()
        assert np.nanmax(np.abs((r - i - o).to_numpy())) < 1e-10
        assert (i.notna() == both).all().all()
    # 手計算: 月末 t の 12-2 = 月 t−11..t−1 の日次 lr の和
    t = sig["r_12_2"].index[20]
    lo, hi = (t - pd.offsets.MonthEnd(11)), (t - pd.offsets.MonthEnd(1))
    days = daily["lr"].index
    sel = (days > lo - pd.offsets.MonthEnd(1)) & (days <= hi)
    manual = daily["lr"].loc[sel].sum()
    assert np.allclose(sig["r_12_2"].loc[t], manual)
    # 低出来高と高出来高の和は全体以下の日数から（中央値の日を除く）
    nl = monthly["n_low"] + monthly["n_high"]
    assert (nl <= monthly["n_all"]).all().all()
    # xc は張り付き日と翌日の 2 日だけ少ない
    assert (monthly["n_all"] - monthly["n_xc"]).sum().sum() == 2
    # vol ratio: 合成データの日中 / 夜間の標準偏差 1.5 付近
    vr = sig["vr_12_2"].stack()
    assert 1.2 < vr.median() < 1.8
    assert (sig["zon_12_2"].stack() == 0).all()


def test_min_days_rule() -> None:
    """窓の有効日が市場の営業日の半分未満なら欠損。"""
    raw = _synthetic(n_days=600, n_stocks=2)
    raw["adj_open"].iloc[:300, 1] = np.nan  # 銘柄 1 は前半の始値が無い
    _, monthly, sig = _build(raw)
    s = sig["id_12_2"]
    first0 = s["S0"].first_valid_index()
    first1 = s["S1"].first_valid_index()
    assert first1 > first0
    n = dn.window_sum(monthly["n_all"], 1, 11)
    need = dn.window_sum(monthly["mdays"], 1, 11)["__all__"] * dn.MIN_DAY_FRAC
    assert (n.loc[s["S1"].notna(), "S1"] >= need[s["S1"].notna()]).all()
    assert s.loc[(n["S1"] < need).to_numpy(), "S1"].isna().all()


def test_write_scores_and_panels_roundtrip(tmp_path: Path) -> None:
    """ユニバースで絞って書き出し、中間パネルを保存・読み込みできる。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from alphaeval.io import read_score_file

    raw = _synthetic(n_days=500, n_stocks=3)
    daily, monthly, sig = _build(raw)
    idx = sig["r_12_2"].index
    univ = pd.DataFrame(1.0, index=idx, columns=["S0", "S1"])
    summary = dn.write_scores(sig, univ, tmp_path / "alpha")
    t = sig["r_12_2"]["S0"].last_valid_index()
    s = read_score_file(tmp_path / "alpha" / "r_12_2" / f"{t:%Y%m}.dat")
    assert sorted(s.index) == ["S0", "S1"]
    assert s["S0"] == pytest.approx(sig["r_12_2"].loc[t, "S0"])
    assert summary.loc["r_12_2", "coverage"] == pytest.approx(1.0)
    assert (tmp_path / "alpha" / "README.md").exists()
    dn.save_panels(daily, monthly, sig, tmp_path / "panels")
    back = dn.load_panels(tmp_path / "panels")
    assert (back["daily"]["valid"] == daily["valid"]).all().all()
    assert (back["daily"]["circ"] == daily["circ"]).all().all()
    assert np.allclose(back["daily"]["lid"], daily["lid"], equal_nan=True, atol=1e-6)
    assert set(back["signals"]) == set(sig)


def test_range_check_drops_bad_days() -> None:
    """始値・終値が高値〜安値の外にある日は無効にし、その終値を翌日の前日終値にも使わない。"""
    raw = _synthetic(n_days=20, n_stocks=1)
    o, c = raw["adj_open"].copy(), raw["adj_close"]
    h, lo = raw["adj_high"], raw["adj_low"]
    o.iloc[8, 0] = o.iloc[8, 0] / 90.0  # 単位違いの始値
    d = dn.decompose_daily(o, c, h, lo)
    assert not d["valid"].iloc[8, 0]
    assert d["valid"].iloc[9, 0]
    assert d["lr"].iloc[9, 0] == pytest.approx(np.log(c.iloc[9, 0] / c.iloc[7, 0]))
    # 高値・安値を渡さなければ判定しない
    assert dn.decompose_daily(o, c)["valid"].iloc[8, 0]
