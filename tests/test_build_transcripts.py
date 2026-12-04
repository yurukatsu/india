"""``scripts/build_transcripts.py`` のテスト。

小さなイベント表・ユニバース・BID ↔ ISIN 対応を作り、利用可能日・有効期限・照合キー・ユニバースの絞り込みを確かめる。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_transcripts import (
    available_dates,
    build_panels,
    latest_events,
    load_key_map,
    rebalance_date,
)


def _events(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """(照合キー, 開催日, V2, nli_fls) の行からイベント表を作る（他のスコアは V2 と同じ値）。

    Args:
        rows (list[tuple[str, str, float, float]]): イベントの行。

    Returns:
        pd.DataFrame: ``load_events`` と同じ列を持つ表。
    """
    df = pd.DataFrame(rows, columns=["match_key", "call_date", "V2", "nli_fls"])
    df["call_date"] = pd.to_datetime(df["call_date"])
    df["call_start_ist"] = df["call_date"] + pd.Timedelta(hours=16)
    df["event_id"] = [f"e{i}" for i in range(len(df))]
    for c in ["V1", "V2s", "V3_pres", "V3_qa", "V4"]:
        df[c] = df["V2"]
    return df


def _write_map(map_dir: Path, yyyymm: int, pairs: dict[str, str]) -> None:
    """``data/map_code`` と同じ形（BID の末尾に空白あり）の pkl を書く。

    Args:
        map_dir (Path): 出力ディレクトリ。
        yyyymm (int): 年月。
        pairs (dict[str, str]): BID → ISIN。
    """
    map_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"bid": [f"{b} " for b in pairs], "isin": list(pairs.values())}
    ).to_pickle(map_dir / f"{yyyymm}.pkl")


def test_available_dates_skip_weekends() -> None:
    """木曜は金曜、金曜と土曜は月曜から使える。"""
    d = pd.Series(pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-06"]))
    out = available_dates(d, 1)
    assert out.dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-05",
        "2024-01-08",
        "2024-01-08",
    ]
    assert available_dates(d, 3).iloc[0] == pd.Timestamp("2024-01-09")


def test_rebalance_date_is_last_weekday() -> None:
    """月末が日曜なら直前の金曜。"""
    assert rebalance_date(pd.Timestamp("2024-03-31")) == pd.Timestamp("2024-03-29")
    assert rebalance_date(pd.Timestamp("2024-04-30")) == pd.Timestamp("2024-04-30")


def test_latest_events_respects_availability_and_age() -> None:
    """リバランス日の当日開催は使わず、120 日を超えたイベントは落とす。"""
    ev = _events(
        [
            ("A", "2024-01-10", 0.1, 0.0),
            ("A", "2024-03-29", 0.9, 0.0),  # リバランス日当日の開催 → まだ使えない
            ("B", "2023-11-29", 0.3, 0.0),  # 121 日前
            ("C", "2023-12-01", 0.4, 0.0),  # 119 日前
        ]
    )
    ev["available"] = available_dates(ev["call_date"], 1)
    cur = latest_events(ev, pd.Timestamp("2024-03-29"), max_age_days=120)
    assert sorted(cur.index) == ["A", "C"]
    assert cur.loc["A", "V2"] == pytest.approx(0.1)
    assert cur.loc["A", "staleness"] == 79
    cur = latest_events(ev, pd.Timestamp("2024-04-01"), max_age_days=120)
    assert cur.loc["A", "V2"] == pytest.approx(0.9)


def test_load_key_map_prefix_and_foreign(tmp_path: Path) -> None:
    """INE は先頭 9 文字、それ以外は ISIN 全体。BID の空白は落とす。"""
    _write_map(
        tmp_path,
        202401,
        {"INDAAA1": "INE009A01021", "INDBBB1": "US1234567890", "INDCCC1": "nan"},
    )
    k = load_key_map(tmp_path, 202401)
    assert k.to_dict() == {"INDAAA1": "INE009A01", "INDBBB1": "US1234567890"}


def test_build_panels_universe_and_split_isin(tmp_path: Path) -> None:
    """株式分割で ISIN の発行番号が変わっても対応し、ユニバース外には値を入れない。"""
    idx = pd.to_datetime(["2024-01-31", "2024-02-29"])
    univ = pd.DataFrame(
        {"INDAAA1": [0.5, 0.5], "INDBBB1": [0.5, np.nan], "INDCCC1": [np.nan, 0.5]},
        index=idx,
    )
    # INDAAA1 は 2 月に分割で ISIN が 01021 → 01039 に変わる
    _write_map(
        tmp_path,
        202401,
        {
            "INDAAA1": "INE009A01021",
            "INDBBB1": "INE111B01011",
            "INDCCC1": "INE222C01011",
        },
    )
    _write_map(
        tmp_path,
        202402,
        {
            "INDAAA1": "INE009A01039",
            "INDBBB1": "INE111B01011",
            "INDCCC1": "INE222C01011",
        },
    )
    ev = _events(
        [
            ("INE009A01", "2024-01-15", 0.2, 1.0),
            ("INE111B01", "2024-01-20", 0.4, -1.0),
            ("INE222C01", "2024-01-25", 0.6, 0.5),
        ]
    )
    p = build_panels(ev, univ, tmp_path, lag=1, max_age_days=120)
    v2 = p["v2"]
    assert v2.loc["2024-01-31", "INDAAA1"] == pytest.approx(0.2)
    assert v2.loc["2024-02-29", "INDAAA1"] == pytest.approx(0.2)  # 分割後も対応
    assert np.isnan(v2.loc["2024-02-29", "INDBBB1"])  # ユニバース外
    assert np.isnan(v2.loc["2024-01-31", "INDCCC1"])  # ユニバース外
    assert p["staleness"].loc["2024-02-29", "INDAAA1"] == 45
    # v2_ens は v2 と nli_fls の正規スコアの平均（1 月: AAA は v2 最下位・nli 最上位 → 0）
    assert p["v2_ens"].loc["2024-01-31", "INDAAA1"] == pytest.approx(0.0)
    assert set(p) == {
        "v1",
        "v2",
        "v2s",
        "nli_fls",
        "v3_pres",
        "v3_qa",
        "v4",
        "v2_ens",
        "staleness",
    }
