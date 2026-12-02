"""``scripts/build_revision.py`` のテスト。"""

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


br = _load_module("build_revision")


def _write_month(root: Path, yyyymm: int, values: dict[str, float]) -> None:
    """``data/revision/YYYYMM.csv`` 形式のファイルを書く。

    Args:
        root (Path): ``data/`` に相当するディレクトリ。
        yyyymm (int): 年月。
        values (dict[str, float]): BID → ``revision_ntm``。
    """
    d = root / "revision"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"bid": list(values), "revision_ntm": list(values.values())}).to_csv(
        d / f"{yyyymm}.csv", index=False
    )


def test_load_revision_fills_missing_months(tmp_path: Path) -> None:
    """欠けた月も行として持ち、0 はそのまま残す。"""
    _write_month(tmp_path, 202001, {"INDAAA1": 0.5, "INDAAB1": 0.0})
    _write_month(tmp_path, 202003, {"INDAAA1": -0.2})
    panel = br.load_revision(tmp_path)
    assert [str(p) for p in panel.index] == ["2020-01", "2020-02", "2020-03"]
    assert panel.loc[pd.Period("2020-01", "M"), "INDAAB1"] == 0.0
    assert panel.loc[pd.Period("2020-02", "M")].isna().all()


def test_load_revision_rejects_duplicate_bid(tmp_path: Path) -> None:
    """同じ月に同じ BID が 2 行あれば例外。"""
    d = tmp_path / "revision"
    d.mkdir()
    pd.DataFrame({"bid": ["INDAAA1", "INDAAA1"], "revision_ntm": [0.1, 0.2]}).to_csv(
        d / "202001.csv", index=False
    )
    with pytest.raises(ValueError):
        br.load_revision(tmp_path)


def test_build_scores_masks_zero_and_lags() -> None:
    """0・センチネルは NaN、ラグ 1 は t に t−1 の値が入り、最終月 + 1 まで伸びる。"""
    idx = pd.period_range("2020-01", periods=3, freq="M")
    raw = pd.DataFrame(
        {"INDAAA1": [0.5, 0.0, -0.3], "INDAAB1": [-1e9, 0.2, 0.4]}, index=idx
    )
    s = br.build_scores(raw)
    t0 = s["revision_ntm_t0"]
    assert t0["INDAAA1"].tolist()[0] == 0.5
    assert np.isnan(t0["INDAAA1"].iloc[1])
    assert np.isnan(t0["INDAAB1"].iloc[0])
    lag = s["revision_ntm"]
    assert str(lag.index[-1]) == "2020-04"
    assert np.isnan(lag["INDAAA1"].iloc[0])
    assert lag.loc[pd.Period("2020-02", "M"), "INDAAA1"] == 0.5
    assert lag.loc[pd.Period("2020-04", "M"), "INDAAB1"] == 0.4


def test_build_scores_rejects_negative_lag() -> None:
    """負のラグ（将来の値を使う）は例外。"""
    raw = pd.DataFrame({"A": [1.0]}, index=pd.period_range("2020-01", periods=1))
    with pytest.raises(ValueError):
        br.build_scores(raw, {"bad": -1})


def test_restrict_to_universe_drops_non_members() -> None:
    """ユニバース外（将来ユニバース入りする銘柄を含む）は NaN になる。"""
    idx = pd.period_range("2020-01", periods=2, freq="M")
    s = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0], "C": [5.0, 6.0]}, index=idx)
    u = pd.DataFrame(
        {"A": [0.5, np.nan], "B": [0.5, 1.0]},
        index=pd.to_datetime(["2020-01-31", "2020-02-29"]),
    )
    out = br.restrict_to_universe(s, u)
    assert list(out.columns) == ["A", "B"]
    assert np.isnan(out.iloc[1, 0])
    assert out.iloc[0].tolist() == [1.0, 3.0]


def test_write_scores_end_to_end(tmp_path: Path) -> None:
    """ラグ版は翌月ファイルに入り、空の月は書かず、古いファイルは消え、README が作られる。"""
    idx = pd.period_range("2020-01", periods=2, freq="M")
    raw = pd.DataFrame({"INDAAA1": [0.5, 0.0], "INDAAB1": [0.1, 0.2]}, index=idx)
    u = pd.DataFrame(
        {"INDAAA1": [0.5, 0.5, 0.5], "INDAAB1": [0.5, 0.5, np.nan]},
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    dest = tmp_path / "revision"
    stale = dest / "revision_ntm" / "201912.dat"
    stale.parent.mkdir(parents=True)
    stale.write_text("#bid revision_ntm\n")
    br.write_scores(br.build_scores(raw), u, dest)
    assert not stale.exists()
    files = sorted(p.name for p in (dest / "revision_ntm").iterdir())
    # 202003 は INDAAA1 が 0（欠損）、INDAAB1 がユニバース外なので書かない
    assert files == ["202002.dat"]
    body = (dest / "revision_ntm" / "202002.dat").read_text().splitlines()
    assert body == ["#bid revision_ntm", "INDAAA1 0.5", "INDAAB1 0.1"]
    assert (dest / "README.md").exists()
