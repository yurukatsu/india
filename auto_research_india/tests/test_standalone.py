"""単独評価の部品（:mod:`auto_research_india.common.standalone`）のテスト（データを読まない純粋な関数だけ）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from auto_research_india.common import standalone as sa


def test_pct_ranks_within_month() -> None:
    """中央順位パーセンタイルが各月で 0〜1 に並び、欠損は欠損のまま。"""
    x = pd.DataFrame([[3.0, 1.0, np.nan, 2.0], [1.0, 1.0, 1.0, 1.0]])
    p = sa._pct(x)
    assert p.iloc[0].round(4).tolist()[:2] == [0.8333, 0.1667]
    assert np.isnan(p.iloc[0, 2])
    # 全部同順位なら全員 0.5（Q5 は空になる = n_q5 で検出する）
    assert p.iloc[1].tolist() == [0.5, 0.5, 0.5, 0.5]


def test_pct_within_groups() -> None:
    """グループの中で別々に順位を付ける。"""
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]])
    g = pd.DataFrame([[1, 1, 2, 2, np.nan]])
    p = sa._pct_within(x, g)
    assert p.iloc[0, :4].tolist() == [0.25, 0.75, 0.25, 0.75]
    assert np.isnan(p.iloc[0, 4])


def test_group_mean_handles_empty_rows() -> None:
    """真の要素が無い行は NaN。"""
    r = np.array([[0.1, 0.3], [0.2, 0.4]])
    m = np.array([[True, False], [False, False]])
    out = sa._group_mean(r, m)
    assert out[0] == 0.1
    assert np.isnan(out[1])


def test_ols_alpha_recovers_intercept() -> None:
    """切片（%/年）を取り出せ、説明変数で消える部分は切片に残らない。"""
    rng = np.random.default_rng(0)
    n = 240
    f = pd.Series(rng.normal(0, 0.05, n))
    y = 0.002 + 0.8 * f + pd.Series(rng.normal(0, 0.001, n))
    a, t = sa.ols_alpha(y, pd.DataFrame({"f": f}))
    assert abs(a - 2.4) < 0.2
    assert t > 10
    # y が説明変数の線形結合（既存の軸そのものを既存の軸で回帰した場合）なら、t は浮動小数点の誤差だけで
    # 決まるので NaN を返す
    a2, t2 = sa.ols_alpha(0.8 * f, pd.DataFrame({"f": f}))
    assert np.isnan(a2) and np.isnan(t2)
    # ほぼ線形結合でも、残差がわずかにあれば推定する
    a3, t3 = sa.ols_alpha(
        0.8 * f + pd.Series(rng.normal(0, 1e-4, n)), pd.DataFrame({"f": f})
    )
    assert np.isfinite(a3) and np.isfinite(t3)
    # 観測が少なすぎれば NaN
    assert np.isnan(sa.ols_alpha(y.iloc[:10], pd.DataFrame({"f": f.iloc[:10]}))[0])


def test_judge_rules() -> None:
    """事前の基準: t、税後、サブ期間、セクター・規模内、strong の追加条件、有効な月の不足。"""
    base = {
        "dev_n_months": 120.0,
        "dev_q5_ew": 3.0,
        "dev_q5_ew_t": 2.5,
        "dev_lo_vs_ew": 0.5,
        "dev_wins": 2.0,
        "dev_n_sub": 3.0,
        "dev_q5_ew_sec": 1.0,
        "dev_q5_ew_size": 0.2,
        "dev_alpha_ref_t": 2.5,
    }
    assert sa.judge(base) == ("pass", "")
    assert sa.judge({**base, "dev_q5_ew_t": 3.2}) == ("strong", "")
    assert sa.judge({**base, "dev_q5_ew_t": 3.2, "dev_alpha_ref_t": 1.0})[0] == "pass"
    assert sa.judge({**base, "dev_lo_vs_ew": -0.1})[0] == "fail"
    # ロングオンリーで組めないフラグ（lo が無い）は税後を問わない
    no_lo = {k: v for k, v in base.items() if k != "dev_lo_vs_ew"}
    assert sa.judge(no_lo)[0] == "pass"
    assert sa.judge({**base, "dev_wins": 1.0})[0] == "fail"
    assert sa.judge({**base, "dev_q5_ew_size": -0.1})[0] == "fail"
    assert sa.judge({**base, "dev_n_months": 20.0})[0] == "n/a"
    # 季節性のシグナルは有効な月の下限を下げられる
    assert sa.judge({**base, "dev_n_months": 13.0, "min_active": 10.0})[0] == "pass"


def _fake_builder(
    months: pd.DatetimeIndex, members: list[pd.Index], pre: list | None = None
):
    """``run_builder`` の代わり（データを読まない）。月ごとに ``decide`` を呼び、正規化したウェイトを返す。

    Args:
        months (pd.DatetimeIndex): 判断月。
        members (list[pd.Index]): 月ごとの構成銘柄。
        pre (list | None): 月ごとに渡す前月の保有（None の要素は直前の結果をそのまま渡す）。

    Returns:
        Callable: ``decide`` を受け取ってウェイトのパネルを返す関数。
    """

    def build(decide):
        out = {}
        last = pd.Series(dtype=float)
        for k, t in enumerate(months):
            given = None if pre is None else pre[k]
            st = sa.BuildState(
                t=t,
                pre=last if given is None else given,
                since={},
                book=None,
                members=members[k],
            )
            w = decide(st)
            w = w[w.index.isin(members[k])]
            out[t] = w / w.sum()
            last = out[t]
        return pd.DataFrame(out).T.fillna(0.0)

    return build


def test_topq_weights_restarts_after_fallback(monkeypatch) -> None:
    """有効な銘柄が足りずユニバース等ウェイトで埋めた月の次の月は、上位 20% から組み直す。

    前月の保有を「持ち続ける」候補にすると、ユニバースが増えた月に上位 40% まで持ってしまう（直した誤り）。
    """
    months = pd.to_datetime(["2015-01-31", "2015-02-28"])
    cols = [f"s{i:03d}" for i in range(200)]
    score = pd.DataFrame(np.nan, index=months, columns=cols)
    score.iloc[1] = np.arange(200.0)  # 2 か月目だけ有効
    mem = [pd.Index(cols[:190]), pd.Index(cols)]  # 2 か月目にユニバースが増える
    monkeypatch.setattr(sa, "cs_pct", sa._pct)
    monkeypatch.setattr(sa, "run_builder", _fake_builder(months, mem))
    w = sa.topq_weights(score, exit=sa.HY_EXIT)
    assert (w.iloc[0] > 0).sum() == 190  # 1 か月目はユニバース等ウェイト
    assert (w.iloc[1] > 0).sum() == 40  # 2 か月目は上位 20% だけ


def test_screen_weights_keeps_stuck_names_at_drifted_weight(monkeypatch) -> None:
    """売れない銘柄は印の有無によらず今のウェイトのまま持ち、残りを印の無い銘柄に等分する（i008）。"""
    from auto_research_india.i008_structure_screen import run as i008

    months = pd.to_datetime(["2015-01-31", "2015-02-28"])
    cols = pd.Index([f"s{i:02d}" for i in range(40)])
    mem = pd.DataFrame(True, index=months, columns=cols)
    monkeypatch.setattr(i008.sa, "_base", lambda: (mem, mem * 0.0))
    flags = pd.DataFrame(False, index=months, columns=cols)
    flags.loc[months[1], ["s00", "s01"]] = True
    locked = pd.DataFrame(False, index=months, columns=cols)
    locked.loc[months[1], ["s00", "s02"]] = True  # s02 は印の無い売れない銘柄
    drifted = pd.Series(1.0, index=cols)
    drifted["s00"] = 2.0
    drifted["s02"] = 3.0
    drifted = drifted / drifted.sum()
    monkeypatch.setattr(
        i008, "run_builder", _fake_builder(months, [cols, cols], [None, drifted])
    )
    log: dict = {}
    w = i008.screen_weights(flags, locked, log=log)
    assert (
        abs(w.loc[months[1], "s00"] - drifted["s00"]) < 1e-12
    )  # 買い増しも一部売りもしない
    assert abs(w.loc[months[1], "s02"] - drifted["s02"]) < 1e-12  # 印が無くても同じ
    assert w.loc[months[1], "s01"] == 0.0  # 売れる印の銘柄は外す
    rest = w.loc[months[1]].drop(["s00", "s01", "s02"])
    assert np.allclose(rest, (1.0 - drifted["s00"] - drifted["s02"]) / 37)
    assert log[months[1]] == 2
