"""bax 用の書き出し（``bax_export``）の部品のテスト（小さな合成データだけ）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.io import read_score_file
from auto_research_india.bax_export import run as bx


def test_blom_keeps_order_and_nan() -> None:
    """Blom 化は月の中の順位を保ち、NaN は NaN のまま、平均はほぼ 0。"""
    idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
    x = pd.DataFrame([[0.1, 0.9, 0.5, np.nan], [0.3, 0.2, 0.1, 0.4]], index=idx)
    z = bx.blom(x)
    assert z.iloc[0, 3] != z.iloc[0, 3]
    assert z.iloc[0, 1] > z.iloc[0, 2] > z.iloc[0, 0]
    assert z.iloc[1].rank().tolist() == x.iloc[1].rank().tolist()
    assert abs(float(z.iloc[1].mean())) < 1e-12


def test_write_names_files_by_score_month_and_clears_old(tmp_path: Path) -> None:
    """ファイル名はスコア月の YYYYMM、値の無い月は書かず、古いファイルは消す。"""
    (tmp_path / "199901.dat").write_text("#bid two_axis_s\nX 1.0\n")
    idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
    x = pd.DataFrame(
        [[0.1, 0.9, 0.5], [np.nan, np.nan, np.nan]],
        index=idx,
        columns=["INDAAA1", "INDAAB1", "INDAAC1"],
    )
    done = bx.write(x, tmp_path)
    assert done == [201501]
    assert sorted(p.name for p in tmp_path.glob("*.dat")) == ["201501.dat"]
    s = read_score_file(tmp_path / "201501.dat")
    assert s.idxmax() == "INDAAB1" and (tmp_path / "201501.dat").read_text().startswith(
        "#bid two_axis_s"
    )
