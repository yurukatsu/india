"""bax 用の書き出し（``bax_export``）の部品のテスト（小さな合成データだけ）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.io import read_score_file
from auto_research_india.bax_export import eval_bax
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


def test_differing_params_ignores_paths() -> None:
    """出力先・入力の置き場所の違いは無視し、条件の違いだけを返す。"""
    a = {"target_omega": "5", "dir_out": "a", "fn_alpha": "a"}
    b = {"target_omega": "4", "dir_out": "b", "fn_alpha": "b"}
    assert eval_bax.differing_params(a, {**b, "target_omega": "5"}) == {}
    assert eval_bax.differing_params(a, b) == {"target_omega": ("5", "4")}


def test_paired_diff_uses_common_months() -> None:
    """片方にしかない月は差に入れない。"""
    i = pd.date_range("2020-01-31", periods=5, freq="M")
    new = pd.Series([0.02, 0.0, 0.01, 0.01, 0.5], i)
    base = pd.Series([0.01, 0.0, 0.0, 0.02], i[:4])
    r = eval_bax.paired_diff(new, base)
    assert r["n"] == 4
    assert abs(r["diff"] - 3.0) < 1e-9
    assert r["win"] == 0.5


def test_attribution_stats_shares_sum_to_one() -> None:
    """実現した分散のシェアは合計 1、寄与の合計は超過に一致する。"""
    rng = np.random.default_rng(0)
    i = pd.date_range("2020-01-31", periods=48, freq="M")
    g = pd.DataFrame(rng.normal(0.001, 0.01, (48, 4)), i, list(eval_bax.GROUPS))
    g["excess_gross"] = g.sum(axis=1)
    share = pd.DataFrame(0.25, i, list(eval_bax.GROUPS))
    r = eval_bax.attribution_stats(g, share, pd.Series(0.05, i))
    parts = r.loc[list(eval_bax.GROUPS)]
    assert abs(parts["realized_share"].sum() - 1) < 1e-9
    assert abs(parts["ann"].sum() - r.loc["excess_gross", "ann"]) < 1e-9
    assert abs(r.loc["specific", "predicted_vol"] - 2.5) < 1e-9
    assert abs(r.loc["excess_gross", "predicted_vol"] - 5.0) < 1e-9
