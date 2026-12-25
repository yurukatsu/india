"""bax 用の書き出し（``bax_export``）の部品のテスト（小さな合成データだけ）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphaeval.io import read_score_file
from auto_research_india.bax_export import (
    brinson,
    discretize,
    elements,
    eval_bax,
    eval_final,
    eval_rot,
    eval_rsk,
    eval_te,
    holdings,
)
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


def test_fill_neutral_keeps_values_and_skips_empty_months() -> None:
    """値のある銘柄は変えず、欠けた構成銘柄だけ 0。構成銘柄でない銘柄と、値の無い月は NaN のまま。"""
    idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
    z = pd.DataFrame({"A": [1.2, np.nan], "B": [np.nan, np.nan]}, index=idx)
    m = pd.DataFrame(
        {"A": [True, True], "B": [True, True], "C": [True, True], "D": [False, True]},
        index=idx,
    )
    x = elements.fill_neutral(z, m)
    assert x.iloc[0, :3].tolist() == [1.2, 0.0, 0.0]
    assert np.isnan(x.iloc[0, 3])
    assert x.iloc[1].isna().all()


def test_element_weights_match_two_axis() -> None:
    """B + S の比率は「二軸 + S」の中の比率と同じ。"""
    w = elements.BLENDS["axis_bs_r3"]
    assert w["b"] / w["S"] == bx.WEIGHTS["b"] / bx.WEIGHTS["S"]
    assert set(elements.BLENDS["axis_s_r3"]) == {"S"}


def test_compare_sealed_flags_differences_in_sealed_months_only() -> None:
    """封印中の月の違いだけを数え、その後の月は見ない。"""
    idx = pd.to_datetime(["2021-11-30", "2021-12-31", "2022-01-31"])
    x = pd.DataFrame({"A": [0.1, 0.2, 9.0], "B": [0.5, np.nan, 0.7]}, index=idx)
    y = pd.DataFrame({"A": [0.1, 0.3], "B": [0.5, 0.4]}, index=idx[:2])
    r = bx.compare_sealed(x, y)
    assert r["months"] == 2 and r["last_month"] == 202112
    assert abs(r["max_abs_diff"] - 0.1) < 1e-12
    assert r["n_only_one"] == 1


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


def test_run_dir_has_no_suffix_for_base_cap() -> None:
    """5% の実行は接尾辞なし、ほかは ``_TE_<上限>``。"""
    assert [eval_te.run_dir("comp_ew", t) for t in eval_te.TES] == [
        "comp_ew_TE_3",
        "comp_ew",
        "comp_ew_TE_7",
    ]


def test_summary_row_annualises_and_uses_only_the_period() -> None:
    """期間の外の月は使わず、超過は月平均 × 12、DD は累積の超過から出す。"""
    i = pd.date_range("2020-01-31", periods=5, freq="M")
    t = pd.DataFrame(
        {
            "fund": 0.0,
            "excess": [0.9, 0.02, -0.01, -0.02, 0.05],
            "excess_gross": [0.9, 0.03, 0.0, -0.01, 0.06],
            "omega": 0.05,
            "tr_cost": 0.001,
            "turnover": 0.1,
            "n_hold": 80,
            "active_share": 0.6,
        },
        index=i,
    )
    tax = pd.DataFrame({"excess_after_tax": t["excess"] - 0.002, "tax": 0.002}, i)
    r = eval_bax.summary_row(
        SimpleNamespace(table=t, tax_table=tax), "2020-02", "2020-05"
    )
    assert r["months"] == 4
    assert abs(r["net"] - 12.0) < 1e-9
    assert abs(r["net"] - r["after_tax"] - r["tax"]) < 1e-9
    assert abs(r["maxdd_excess"] + 3.0) < 1e-9
    assert abs(r["turnover_1y"] - 1.2) < 1e-9


def test_style_table_counts_months_at_either_bound() -> None:
    """制約に当たる月は上下どちらも数え、寄与は月平均 × 12。"""
    e = pd.DataFrame({113: [0.2, 1.0, 0.4, 0.4], 116: [-1.0, -0.9, -0.998, -0.5]})
    c = pd.DataFrame({113: [0.01] * 4, 116: [-0.01, 0.0, 0.0, 0.01]})
    t = eval_rsk.style_table(e, c, 1.0)
    assert t["at_bound"].tolist() == [0.25, 0.5]
    assert abs(t.loc[113, "ann"] - 12.0) < 1e-9 and abs(t.loc[116, "ann"]) < 1e-9
    assert t.loc[116, "min"] == -1.0 and t.loc[116, "max"] == -0.5


def test_gain_row_nets_losses_and_annualises_deferred_tax() -> None:
    """短期の割合は損を差し引いた正味で、先送りの税は期間中の増加分を年率にする。"""
    g = pd.DataFrame(
        {
            "gain_short": [30.0, -10.0, 0.0],
            "gain_long": [50.0, 10.0, 0.0],
            "liquidation": [0.02, 0.03, 0.04],
        }
    )
    r = eval_rot.gain_row(g)
    assert abs(r["short_share"] - 0.25) < 1e-9
    assert abs(r["liquidation_end"] - 4.0) < 1e-9
    assert abs(r["liquidation_ann"] - 12.0) < 1e-9


def test_decide_follows_the_rule_written_before_the_results() -> None:
    """7% は 5% を上回ったときだけ、±2σ は 0.1%/年より大きく下回ったときだけ選ぶ。"""
    base = {(1, 5): 6.4, (1, 7): 6.2, (2, 5): 6.45, (2, 7): 6.2}
    assert eval_final.decide(base) == (1, 5)
    assert eval_final.decide({**base, (1, 7): 6.5}) == (1, 7)
    assert eval_final.decide({**base, (1, 7): 6.4}) == (1, 5)
    assert eval_final.decide({**base, (2, 5): 6.6}) == (2, 5)


def test_discretize_gives_five_equal_groups_in_order() -> None:
    """5 分位が同じ数ずつになり、値は決めたとおりで、順序は元と変わらず、NaN は NaN のまま。"""
    rng = np.random.default_rng(0)
    z = pd.DataFrame(rng.normal(size=(2, 101)))
    z.iloc[:, 100] = np.nan
    q = discretize.discretize(z)
    assert q.iloc[:, 100].isna().all()
    for t in z.index:
        x = pd.DataFrame({"z": z.loc[t], "q": q.loc[t]}).dropna()
        assert x["q"].value_counts().to_dict() == dict.fromkeys(discretize.VALUES, 20)
        assert x.sort_values("z")["q"].is_monotonic_increasing


def test_discretize_puts_ties_in_the_same_group() -> None:
    """同じ値の銘柄は同じ分位に入る。"""
    q = discretize.discretize(pd.DataFrame([[1.0, 1.0, 1.0, 2.0, 3.0, 4.0]]))
    assert q.iloc[0, :3].nunique() == 1
    assert q.iloc[0, 5] == 0.5


def test_read_scores_round_trips_written_files(tmp_path: Path) -> None:
    """書き出したファイルを読むと、同じ月・銘柄・値に戻る。"""
    z = pd.DataFrame(
        {"A": [0.5, -0.5], "B": [0.25, np.nan]},
        index=pd.to_datetime(["2015-01-31", "2015-02-28"]),
    )
    bx.write_values(z, tmp_path, "x_q5")
    got = discretize.read_scores(tmp_path)
    pd.testing.assert_frame_equal(got, z, check_freq=False, check_names=False)


def _brinson_case() -> dict[str, pd.Series]:
    """BM に無い区分（小型株）を持つ、乱数の 1 か月分の入力を作る。

    Returns:
        dict[str, pd.Series]: ``wp``・``wb``・``r``・``univ``・``size``・``gics``。
    """
    rng = np.random.default_rng(0)
    n = 90
    size = pd.Series(np.repeat([1, 2, 3], n // 3))
    w = {k: pd.Series(rng.random(n)) for k in ("wp", "wb", "univ")}
    w["wb"] = w["wb"].where(size < 3, 0.0)
    return {
        **{k: v / v.sum() for k, v in w.items()},
        "r": pd.Series(rng.normal(0.01, 0.1, n)),
        "size": size,
        "gics": pd.Series(rng.choice([10, 20, 40], n)),
    }


def test_brinson_effects_add_up_to_the_excess() -> None:
    """配分と銘柄選択の合計は、BM に無い区分があっても超過リターンに一致する。"""
    c = _brinson_case()
    excess = float(((c["wp"] - c["wb"]) * c["r"]).sum())
    args = (c["wp"], c["wb"], c["r"], c["univ"])
    flat = brinson.brinson_effects(*args, c["size"])
    assert flat[["allocation", "selection"]].to_numpy().sum() == pytest.approx(excess)
    nested = brinson.nested_effects(*args, c["size"], c["gics"])
    effects = ["allocation", "inner_allocation", "selection"]
    assert nested[effects].to_numpy().sum() == pytest.approx(excess)
    # 外側の配分は、サイズだけで分けたときと同じ
    pd.testing.assert_series_equal(nested["allocation"], flat["allocation"])


def test_brinson_selection_is_zero_when_holding_the_reference() -> None:
    """区分の中を基準と同じ比率で持てば、銘柄選択は 0 で、超過は配分だけになる。"""
    c = _brinson_case()
    ref = brinson.reference_weights(c["wb"], c["univ"], c["size"])
    assert ref.groupby(c["size"]).sum().tolist() == pytest.approx([1.0, 1.0, 1.0])
    wp = ref * c["size"].map({1: 0.5, 2: 0.1, 3: 0.4})
    e = brinson.brinson_effects(wp, c["wb"], c["r"], c["univ"], c["size"])
    assert e["selection"].abs().max() < 1e-12
    assert e["allocation"].abs().max() > 1e-6


def _held_example() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """2 か月 × 4 銘柄の、保有・セクター・サイズの例。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ウェイト、GICS（2 桁）、サイズ。
    """
    idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
    held = pd.DataFrame(
        [[0.6, 0.3995, 0.0005, np.nan], [0.5, 0.0, 0.00005, 0.49995]],
        index=idx,
        columns=list("ABCD"),
    )
    gics = pd.DataFrame([[40, 40, 45, 10]] * 2, index=idx, columns=held.columns)
    size = pd.DataFrame([[1, 3, 3, 2]] * 2, index=idx, columns=held.columns)
    return held, gics, size


def test_count_holdings_adds_up_and_keeps_empty_groups() -> None:
    """銘柄数の合計は 0.01% を超える保有の数と一致し、保有の無い区分も 0 で残る。"""
    held, gics, size = _held_example()
    c = holdings.count_holdings(held, gics, size)
    assert len(c) == 2 * len(brinson.SECTORS) * len(brinson.SIZES)
    assert c.groupby("date")["n_names"].sum().tolist() == [3, 2]
    assert c.groupby("date")["n_over_10bp"].sum().tolist() == [2, 2]
    assert c.groupby("date")["weight"].sum().tolist() == pytest.approx([1.0, 0.99995])


def test_count_holdings_rejects_names_without_a_group() -> None:
    """保有しているのに区分の無い銘柄があれば、黙って落とさずに止める。"""
    held, gics, size = _held_example()
    with pytest.raises(ValueError, match="区分の無い"):
        holdings.count_holdings(held, gics, size.astype(float).replace(3.0, np.nan))
