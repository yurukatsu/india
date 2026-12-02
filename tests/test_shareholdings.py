"""``scripts/build_shareholdings.py`` と ``scripts/convert_shareholdings.py`` のテスト。"""

from __future__ import annotations

import decimal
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


bs = _load_module("build_shareholdings")
cs = _load_module("convert_shareholdings")


def _rows(**cols: list) -> pd.DataFrame:
    """割合の列をすべて NaN で用意し、指定した列だけ埋めた行を作る。

    Args:
        **cols (list): 列名 → 値のリスト（すべて同じ長さ）。

    Returns:
        pd.DataFrame: テスト用の行。
    """
    n = len(next(iter(cols.values())))
    df = pd.DataFrame({c: [np.nan] * n for c in bs.PCT_COLUMNS})
    for k, v in cols.items():
        df[k] = v
    return df


# ---------------------------------------------------------------------------
# convert_shareholdings
# ---------------------------------------------------------------------------
def test_to_float_handles_decimal_none_and_zero_exponent() -> None:
    """Decimal（0E-19 を含む）・None・数値を float にする。"""
    assert cs.to_float(decimal.Decimal("35.0000000000000000000")) == 35.0
    assert cs.to_float(decimal.Decimal("0E-19")) == 0.0
    assert np.isnan(cs.to_float(None))
    assert np.isnan(cs.to_float(decimal.Decimal("NaN")))
    assert cs.to_float(7) == 7.0


def test_convert_frame_columns_and_values() -> None:
    """列名・型・値・行順が保たれる。"""
    raw = pd.DataFrame(
        {
            "SEDOL": ["6098496", "6014481"],
            "DSQTNAME": ["3M INDIA", "ALFA-LAVAL (INDIA) DEAD - 12/04/12"],
            "INFOCODE": np.array([4994, 5428], dtype="int32"),
            "VALDATE": pd.to_datetime(["2026-07-01", "2012-04-02"]),
            **{c: [decimal.Decimal("75.0"), None] for c in cs.PCT_COLUMNS},
            "LICFLAG": np.array([8, 8], dtype="int8"),
        }
    )
    out = cs.convert_frame(raw)
    assert out.columns.tolist() == cs.OUTPUT_COLUMNS
    assert out["sedol"].tolist() == ["6098496", "6014481"]
    assert out["valdate"].tolist() == [20260701, 20120402]
    assert out["strat_hold_pct"].iloc[0] == 75.0
    assert np.isnan(out["free_float_pct"].iloc[1])
    assert out["licflag"].tolist() == [8, 8]


# ---------------------------------------------------------------------------
# 古さ・クリーニング
# ---------------------------------------------------------------------------
def test_valdate_age_months() -> None:
    """ファイルの月と VALDATE の月の差（年をまたぐ場合を含む）。"""
    age = bs.valdate_age(
        pd.Series([202401, 202401, 202403]), pd.Series([20240102, 20231201, 20230315])
    )
    assert age.tolist() == [0, 1, 12]


def test_clean_rows_staleness_filter() -> None:
    """``max_age`` より古い行だけを捨てる（境界は残す）。"""
    raw = _rows(
        ym=[202406, 202406, 202406],
        valdate=[20240603, 20240301, 20240201],
        free_float_pct=[40.0, 50.0, 60.0],
        strat_hold_pct=[60.0, 50.0, 40.0],
    )
    out = bs.clean_rows(raw, max_age=3)
    assert out["age"].tolist() == [0, 3]
    assert out["free_float_pct"].tolist() == [40.0, 50.0]


def test_clean_rows_flags_placeholders_and_bad_rows() -> None:
    """仮置きは値を触らずに印だけ付け、戦略保有 > 100 は欠損、浮動株の欠損は 100 − 戦略保有で補う。"""
    raw = _rows(
        ym=[202001] * 4,
        valdate=[20200101] * 4,
        free_float_pct=[100.0, 0.0, 30.0, np.nan],
        strat_hold_pct=[np.nan, 143.0, 70.0, 21.0],
        govt_held_pct=[0.0, 10.0, 5.0, np.nan],
        cmpy_held_pct=[0.0, 100.0, 50.0, 21.0],
        emply_held_pct=[0.0, 33.0, 10.0, np.nan],
    )
    out = bs.clean_rows(raw)
    assert out["placeholder"].tolist() == [True, False, False, False]
    assert np.isnan(out.loc[0, "strat_hold_pct"])
    assert out.loc[0, "free_float_pct"] == 100.0
    assert out.loc[1, bs.PCT_COLUMNS].isna().all()
    assert out.loc[2, "free_float_pct"] == 30.0
    assert out.loc[3, "free_float_pct"] == 79.0
    assert out.loc[3, "strat_hold_pct"] == 21.0


def _resolve_input(states: str, real_ff: float = 60.0) -> pd.DataFrame:
    """1 BID の月次の行を状態の文字列から作る（``R`` = 実際の値、``P`` = 仮置き、``-`` = 行なし）。

    Args:
        states (str): 202001 から 1 か月ずつの状態。
        real_ff (float): ``R`` の月の浮動株比率（戦略保有 = 100 − ``real_ff``、すべて事業会社）。

    Returns:
        pd.DataFrame: :func:`build_shareholdings.resolve_placeholders` に渡せる行。
    """
    recs = []
    for i, st in enumerate(states):
        if st == "-":
            continue
        ym = (2020 + i // 12) * 100 + i % 12 + 1
        rec = dict.fromkeys(bs.PCT_COLUMNS, np.nan)
        rec.update(ym=ym, bid="A", infocode=1, placeholder=st == "P")
        if st == "R":
            rec.update(
                {c: 0.0 for c in bs.COMPONENT_COLUMNS},
                free_float_pct=real_ff,
                strat_hold_pct=100.0 - real_ff,
                cmpy_held_pct=100.0 - real_ff,
                foreign_held_pct=0.0,
            )
        else:
            rec.update(free_float_pct=100.0)
        recs.append(rec)
    return pd.DataFrame(recs)


def test_resolve_placeholders_blip_and_listing_are_missing() -> None:
    """系列の途中の抜けと初出（上場直後）の仮置きは欠損、変化スコアにも偽の変化が出ない。"""
    rows = bs.resolve_placeholders(_resolve_input("PRRRRPRRRRRRRRRR"), window=12)
    ff = rows.set_index("ym")["free_float_pct"]
    assert np.isnan(ff.loc[202001])  # 初出の仮置き
    assert np.isnan(ff.loc[202006])  # 途中の抜け
    assert (ff.drop([202001, 202006]) == 60.0).all()
    assert rows.loc[rows["placeholder"], "promoter_pct"].isna().all()
    scores = bs.build_scores(rows, lag=1)
    for name in ["d3_ff", "d12_ff", "d3_promoter", "d12_promoter"]:
        v = scores[name]["A"].dropna()
        assert (v == 0.0).all(), name


def test_resolve_placeholders_long_run_is_widely_held() -> None:
    """過去 window か月に実際の値が無く、window か月前にも行がある仮置きだけ戦略保有 0 とみなす。"""
    rows = bs.resolve_placeholders(_resolve_input("P" * 15), window=12)
    ff = rows.set_index("ym")["free_float_pct"]
    assert ff.iloc[:12].isna().all()
    assert (ff.iloc[12:] == 100.0).all()
    ok = rows.iloc[12:]
    assert (
        (ok[[*bs.COMPONENT_COLUMNS, "strat_hold_pct", "promoter_pct"]] == 0.0)
        .all()
        .all()
    )
    # 実際の値から 12 か月は欠損のまま。初出の行から 12 か月たつまでも欠損
    rows = bs.resolve_placeholders(_resolve_input("R" + "P" * 14), window=12)
    ff = rows.set_index("ym")["free_float_pct"]
    assert ff.iloc[1:13].isna().all()
    assert (ff.iloc[13:] == 100.0).all()
    rows = bs.resolve_placeholders(_resolve_input("-" * 3 + "P" * 13), window=12)
    ff = rows.set_index("ym")["free_float_pct"]
    assert ff.iloc[:12].isna().all() and ff.iloc[12] == 100.0


def test_resolve_placeholders_is_point_in_time() -> None:
    """後の月の状態を変えても、前の月の判定は変わらない。"""
    a = bs.resolve_placeholders(_resolve_input("P" * 14 + "RRR"), window=12)
    b = bs.resolve_placeholders(_resolve_input("P" * 14 + "PPP"), window=12)
    pd.testing.assert_series_equal(
        a["free_float_pct"].iloc[:14], b["free_float_pct"].iloc[:14]
    )


def test_build_scores_no_change_across_placeholder_boundary() -> None:
    """長い仮置き（0 とみなしたもの）の後に実際の値が戻っても、その組の変化は作らない。"""
    rows = bs.resolve_placeholders(_resolve_input("P" * 14 + "R" * 13), window=12)
    scores = bs.build_scores(rows, lag=0)
    d12 = scores["d12_ff"]["A"]
    d3 = scores["d3_ff"]["A"]
    # ファイル 202102（月 14 番目、0 とみなした仮置き）→ 202103（実際の値）: 実際の値と仮置きの組は欠損
    assert d3.loc["2021-03-31":"2021-05-31"].isna().all()
    assert d12.loc["2021-03-31":"2022-02-28"].isna().all()
    assert d12.loc["2022-03-31"] == 0.0


def test_clean_rows_promoter_nan_if_component_missing() -> None:
    """内訳のどれかが欠損なら promoter も欠損（戦略保有がある行）、3 内訳がそろえばその和。"""
    raw = _rows(
        ym=[202001],
        valdate=[20200101],
        free_float_pct=[30.0],
        strat_hold_pct=[70.0],
        cmpy_held_pct=[70.0],
        govt_held_pct=[0.0],
    )
    out = bs.resolve_placeholders(bs.clean_rows(raw).assign(bid="A"))
    assert np.isnan(out.loc[0, "promoter_pct"])
    raw["emply_held_pct"] = 10.0
    out = bs.resolve_placeholders(bs.clean_rows(raw).assign(bid="A"))
    assert out.loc[0, "promoter_pct"] == 80.0


# ---------------------------------------------------------------------------
# SEDOL → BID
# ---------------------------------------------------------------------------
def _mapping() -> pd.DataFrame:
    """SEDOL が途中で付け替わった BID と、SEDOL が別の BID に再利用されたケース。"""
    return pd.DataFrame(
        {
            "sedol": ["OLD", "NEW", "REUSE", "REUSE"],
            "bid": ["B1", "B1", "B2", "B3"],
            "first": [200801, 202101, 200801, 201601],
            "last": [202012, 202607, 201512, 202607],
        }
    )


def test_map_to_bid_prefers_universe_sedol() -> None:
    """同じ BID に 2 行付いたら、その月のユニバースの SEDOL を選ぶ。"""
    univ = pd.DataFrame(
        {"yyyymm": [201901, 202201], "bid": ["B1", "B1"], "sedol": ["OLD", "NEW"]}
    )
    df = pd.DataFrame(
        {
            "ym": [201901, 201901, 202201, 202201],
            "sedol": ["OLD", "NEW", "OLD", "NEW"],
            "age": [0, 0, 0, 0],
            "free_float_pct": [40.0, 41.0, 50.0, 51.0],
        }
    )
    out = bs.map_to_bid(df, _mapping(), univ)
    got = out.set_index("ym")[["bid", "sedol", "free_float_pct"]]
    assert got.loc[201901].tolist() == ["B1", "OLD", 40.0]
    assert got.loc[202201].tolist() == ["B1", "NEW", 51.0]


def test_map_to_bid_falls_back_to_fresher_and_fuller_row() -> None:
    """ユニバースの SEDOL が無ければ、新しい行 → 欠損の少ない行の順。"""
    univ = pd.DataFrame({"yyyymm": [202201], "bid": ["B9"], "sedol": ["X"]})
    df = pd.DataFrame(
        {
            "ym": [202201, 202201],
            "sedol": ["OLD", "NEW"],
            "age": [2, 0],
            "free_float_pct": [40.0, np.nan],
        }
    )
    out = bs.map_to_bid(df, _mapping(), univ)
    assert out["sedol"].tolist() == ["NEW"]
    df["age"] = [0, 0]
    out = bs.map_to_bid(df, _mapping(), univ)
    assert out["sedol"].tolist() == ["OLD"]


def test_map_to_bid_resolves_reused_sedol_by_month() -> None:
    """再利用された SEDOL は月の範囲で BID を使い分け、対応の無い SEDOL は落ちる。"""
    univ = pd.DataFrame(columns=["yyyymm", "bid", "sedol"])
    df = pd.DataFrame(
        {
            "ym": [201001, 202001, 202001],
            "sedol": ["REUSE", "REUSE", "UNKNOWN"],
            "age": [0, 0, 0],
            "free_float_pct": [10.0, 20.0, 30.0],
        }
    )
    out = bs.map_to_bid(df, _mapping(), univ)
    assert out[["ym", "bid"]].values.tolist() == [[201001, "B2"], [202001, "B3"]]


# ---------------------------------------------------------------------------
# パネル・変化・ラグ
# ---------------------------------------------------------------------------
def test_to_panel_fills_missing_months() -> None:
    """ファイルの無い月も行として並べる（変化を月数でずらすため）。"""
    df = pd.DataFrame({"ym": [202001, 202004], "bid": ["A", "A"], "x": [1.0, 4.0]})
    p = bs.to_panel(df, "x")
    assert len(p) == 4
    assert p.index[0] == pd.Timestamp("2020-01-31")


def test_change_is_point_in_time() -> None:
    """変化は f と f − k だけで決まり、後の月の値を変えても変わらない。"""
    idx = pd.date_range("2020-01-31", periods=6, freq="M")
    p = pd.DataFrame({"A": [50.0, 51.0, 53.0, 53.0, 60.0, 70.0]}, index=idx)
    d = bs.change(p, 3)
    assert d["A"].iloc[:3].isna().all()
    assert d["A"].iloc[3:].tolist() == [3.0, 9.0, 17.0]
    p2 = p.copy()
    p2.iloc[5] = -999.0
    pd.testing.assert_series_equal(
        bs.change(p2, 3)["A"].iloc[:5], d["A"].iloc[:5], check_names=False
    )


def test_change_rejects_gaps_and_bad_k() -> None:
    """月が欠けたパネルや k < 1 はエラー。"""
    idx = pd.to_datetime(["2020-01-31", "2020-03-31"])
    with pytest.raises(ValueError):
        bs.change(pd.DataFrame({"A": [1.0, 2.0]}, index=idx), 1)
    full = pd.date_range("2020-01-31", periods=2, freq="M")
    with pytest.raises(ValueError):
        bs.change(pd.DataFrame({"A": [1.0, 2.0]}, index=full), 0)


def test_change_requires_same_entity() -> None:
    """f と f − k で系列（INFOCODE）が違う、または分からない組は欠損。"""
    idx = pd.date_range("2020-01-31", periods=4, freq="M")
    p = pd.DataFrame({"A": [50.0, 52.0, 100.0, 55.0]}, index=idx)
    e = pd.DataFrame({"A": [1.0, 1.0, 2.0, np.nan]}, index=idx)
    d = bs.change(p, 1, e)
    assert d["A"].tolist()[1] == 2.0
    assert d["A"].iloc[[0, 2, 3]].isna().all()
    with pytest.raises(ValueError):
        bs.change(p, 1, e.iloc[:3])


def test_apply_lag_moves_values_forward() -> None:
    """ファイル月 f の値はスコア月 f + lag に出る（先の月にしか動かない）。"""
    idx = pd.date_range("2020-01-31", periods=3, freq="M")
    p = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=idx)
    out = bs.apply_lag(p, 1)
    assert out.index[-1] == pd.Timestamp("2020-04-30")
    assert out["A"].tolist()[1:] == [1.0, 2.0, 3.0]
    assert np.isnan(out["A"].iloc[0])
    pd.testing.assert_frame_equal(bs.apply_lag(p, 0), p, check_freq=False)


def test_build_scores_end_to_end() -> None:
    """小さな縦持ちデータから水準・変化スコアを作り、ラグ 1 で 1 か月後に出る。"""
    yms = [202001 + i for i in range(12)] + [202101, 202102, 202103]
    rows = pd.DataFrame(
        {
            "ym": yms,
            "bid": ["A"] * len(yms),
            "free_float_pct": np.arange(len(yms), dtype=float) + 30.0,
            "promoter_pct": 60.0,
            "govt_held_pct": 0.0,
            "cmpy_held_pct": 60.0,
            "emply_held_pct": 0.0,
            "foreign_held_pct": 0.0,
            "invst_held_pct": 5.0,
        }
    )
    scores = bs.build_scores(rows, lag=1)
    assert set(scores) == set(bs.LEVELS) | set(bs.CHANGES)
    # ファイル 202101（ff = 42）→ スコア 202102
    assert scores["ff_pct"].loc["2021-02-28", "A"] == 42.0
    # 12 か月変化: ファイル 202101 − ファイル 202001 = 12 → スコア 202102
    assert scores["d12_ff"].loc["2021-02-28", "A"] == 12.0
    # ファイル 202012 の 12 か月前（201912）は無いので NaN
    assert np.isnan(scores["d12_ff"].loc["2021-01-31", "A"])
    assert scores["d3_ff"].loc["2020-05-31", "A"] == 3.0


def test_restrict_masks_non_members() -> None:
    """ユニバース外の銘柄・月は NaN、inf も NaN。"""
    idx = pd.date_range("2020-01-31", periods=2, freq="M")
    univ = pd.DataFrame({"A": [1.0, np.nan], "B": [1.0, 1.0]}, index=idx)
    p = pd.DataFrame({"A": [1.0, 2.0], "B": [np.inf, 3.0], "C": [9.0, 9.0]}, index=idx)
    out = bs.restrict(p, univ)
    assert out.columns.tolist() == ["A", "B"]
    assert out["A"].isna().tolist() == [False, True]
    assert out["B"].isna().tolist() == [True, False]
