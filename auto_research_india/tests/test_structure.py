"""auto_research_india.common のテスト（構造のシグナルの部品、記録先の差し替え、PSU の置き換え）。

実行: ``uv run pytest auto_research_india/tests``（``slow`` は実データを読む。1 分ほど）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import config
from auto_research_india.common import record
from auto_research_india.common.structure import _flag, _gics_average, _peer_average


def test_record_redirects_results_csv() -> None:
    """読み込むと results.csv の書き先が auto_research_india に向く。"""
    assert config.RESULTS_CSV == record.RESULTS_CSV
    assert record.RESULTS_CSV.parent.name == "auto_research_india"


def test_flag_keeps_missing() -> None:
    """フラグは 1 / 0 で、保有者構成の欠損は NaN のまま。"""
    cond = pd.DataFrame({"a": [True, False], "b": [False, True]})
    valid = pd.DataFrame({"a": [True, True], "b": [False, True]})
    out = _flag(cond, valid)
    assert out["a"].tolist() == [1.0, 0.0]
    assert np.isnan(out.loc[0, "b"]) and out.loc[1, "b"] == 1.0


def test_peer_average_excludes_self_and_missing() -> None:
    """類似度の加重平均は対角（自社）を含まず、値の欠損した他社を分母から外す。"""
    S = pd.DataFrame(
        [[0.0, 1.0, 0.5], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        index=list("xyz"),
        columns=list("xyz"),
    )
    x = pd.Series({"x": 10.0, "y": 2.0, "z": np.nan})
    out = _peer_average(S, x, min_sim=0.5)
    assert out["x"] == pytest.approx(2.0)  # z は欠損なので y だけ
    assert out["y"] == pytest.approx(10.0)
    assert out["z"] == pytest.approx(10.0)  # 自社の欠損は関係なく、同業 x の値
    # 類似度の合計が min_sim 未満なら欠損
    out2 = _peer_average(S, x, min_sim=0.8)
    assert np.isnan(out2["z"]) and out2["y"] == pytest.approx(10.0)


def test_gics_average_excludes_self() -> None:
    """GICS の同業平均は自社を除き、他社が足りなければ欠損。"""
    code = pd.Series({"a": 1, "b": 1, "c": 1, "d": 2})
    x = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    out = _gics_average(code, x, min_n=2)
    assert out["a"] == pytest.approx(2.5)
    assert out["c"] == pytest.approx(1.5)
    assert np.isnan(out["d"])


@pytest.mark.slow
def test_substitute_never_buys_new_psu() -> None:
    """i003 の組み方は、保有していなかった PSU を新しく買わない（開発期間の実データ）。"""
    from auto_research.t014_linear_tree_blend.run import scores
    from auto_research_india.common.structure import ownership_signals
    from auto_research_india.i003_psu_substitute.run import substitute_portfolio

    base = scores()["main"]
    psu = (ownership_signals()["own:psu"] == 1).reindex_like(base).fillna(False)
    w, log = substitute_portfolio(base, psu)
    held = w > 0
    new = held & ~held.shift(1, fill_value=False)
    new_psu = new & psu.reindex_like(new).fillna(False)
    assert int(new_psu.iloc[1:].sum().sum()) == 0
    # 置き換えは PSU 1 社の組入 1 回につき 1 回まで（同じ月に同じ PSU を 2 回置き換えない）
    assert not log.duplicated(["month", "psu"]).any()
