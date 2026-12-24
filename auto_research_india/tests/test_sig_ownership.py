"""s04 保有者構成・ガバナンスのシグナル（:mod:`auto_research_india.common.sig_ownership`）のテスト。

データを読まない小さな合成のパネルで、閾値の端、欠損の扱い、横断面の順位（その月の構成銘柄だけ・月をまたがない）、
計画の名前・種類・向きとの一致を確かめる。実行: ``uv run pytest -q auto_research_india/tests/test_sig_ownership.py``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_research_india.analysis.s04_own_standalone import run as s04_run
from auto_research_india.common import sig_ownership as so
from auto_research_india.common import standalone as sa

#: 計画（PLAN_round2.md の s04 の表）の名前 → (種類, 向き)。結果を見る前に決めたもの
PLAN: dict[str, tuple[str, int]] = {
    "own:psu": ("flag", -1),
    "own:govt_minor": ("flag", -1),
    "own:mnc": ("flag", 1),
    "own:mnc_mps": ("flag", 1),
    "own:group": ("flag", -1),
    "own:family": ("flag", 1),
    "own:wide": ("flag", 1),
    "own:promoter_pct": ("rank", 1),
    "own:ff_pct": ("rank", -1),
    "own:invst_any": ("flag", -1),
    "own:mps": ("flag", -1),
    "own:prom_buy": ("flag", 1),
    "own:prom_sell": ("flag", -1),
    "own:prom_buy3": ("flag", 1),
    "own:prom_sell3": ("flag", -1),
    "own:ff_up": ("flag", 1),
    "own:govt_sale": ("flag", -1),
    "own:invst_up": ("flag", -1),
    "own:foreign_up": ("flag", 1),
    "own:churn24": ("rank", -1),
    "gov:reprisk": ("rank", -1),
    "gov:reprisk_ctrl": ("flag", -1),
}
MONTHS = pd.date_range("2015-01-31", periods=3, freq="M")


def _frame(rows: list[list[float]], cols: list[str] | None = None) -> pd.DataFrame:
    """月末のインデックスを付けた小さなパネル。

    Args:
        rows (list[list[float]]): 行 = 月の値。
        cols (list[str] | None): 列名（既定は a, b, c, ...）。

    Returns:
        pd.DataFrame: 月 × 銘柄。
    """
    cols = cols or [chr(ord("a") + i) for i in range(len(rows[0]))]
    return pd.DataFrame(rows, index=MONTHS[: len(rows)], columns=cols, dtype=float)


def test_signals_follow_the_plan() -> None:
    """計画の 22 本が名前・種類・向きのとおりにあり、追加は 3 本以内で「（探索的）」と書いてある。"""
    names = [n for n, *_ in so.SIGNALS]
    assert len(names) == len(set(names))
    meta = {n: (k, s) for n, k, s, _ in so.SIGNALS}
    for name, (kind, sign) in PLAN.items():
        assert meta[name] == (kind, sign), name
    extra = [n for n in names if n not in PLAN]
    assert len(extra) <= 3
    hyp = {n: h for n, _, _, h in so.SIGNALS}
    for n in extra:
        assert hyp[n].startswith(so.EXPLORATORY), n
    for n in PLAN:
        assert not hyp[n].startswith(so.EXPLORATORY), n
        assert hyp[n], n


def test_as_flag_treats_missing_as_false() -> None:
    """第 1 ラウンドの 1 / 0 / NaN のフラグは、1 だけが真。"""
    x = _frame([[1.0, 0.0, np.nan]])
    assert so.as_flag(x).iloc[0].tolist() == [True, False, False]


def test_level_flags_thresholds_and_missing() -> None:
    """政府の少数持分は 0 と 50 を含まず、MNC（MPS 超）は 75 を含み、投資会社は 5 を含む。浮動株の欠損は偽。"""
    lv = {
        "ff_pct": _frame([[40.0, 40.0, 40.0, 40.0, np.nan]]),
        "govt_pct": _frame([[0.0, 1.0, 49.0, 50.0, 10.0]]),
        "foreign_pct": _frame([[75.0, 74.0, np.nan, 100.0, 90.0]]),
        "invst_pct": _frame([[5.0, 4.0, 0.0, np.nan, 7.0]]),
    }
    f = so.level_flags(lv)
    assert f["own:govt_minor"].iloc[0].tolist() == [False, True, True, False, False]
    assert f["own:mnc_mps"].iloc[0].tolist() == [True, False, False, True, False]
    assert f["own:invst_any"].iloc[0].tolist() == [True, False, False, False, False]


def test_change_flags_are_inclusive_and_same_month() -> None:
    """変化の閾値は両端を含み、欠損は偽。フラグは同じ月の変化だけで決まる（月をずらさない）。"""
    x = _frame([[1.0, 0.99, -1.0, -0.99, np.nan], [2.0, 1.9, -2.0, 0.0, 5.0]])
    ch = {
        k: x
        for k in (
            "d12_promoter",
            "d3_promoter",
            "d12_ff",
            "d12_govt",
            "d12_invst",
            "d12_foreign",
        )
    }
    f = so.change_flags(ch)
    assert f["own:prom_buy"].iloc[0].tolist() == [True, False, False, False, False]
    assert f["own:prom_sell"].iloc[0].tolist() == [False, False, True, False, False]
    assert f["own:prom_buy3"].equals(f["own:prom_buy"])
    assert f["own:prom_sell3"].equals(f["own:prom_sell"])
    # 浮動株は +2%pt 以上
    assert f["own:ff_up"].iloc[1].tolist() == [True, False, False, False, True]
    assert not f["own:ff_up"].iloc[0].any()
    assert f["own:govt_sale"].iloc[0].tolist() == [False, False, True, False, False]
    assert f["own:invst_up"].iloc[0].tolist() == [True, False, False, False, False]
    assert f["own:foreign_up"].iloc[1].tolist() == [True, True, False, False, True]
    for v in f.values():
        assert v.index.equals(x.index) and v.columns.equals(x.columns)


def test_top_share_flag_uses_positive_members_only() -> None:
    """上位 1/3 は、その月の構成銘柄で値が正の銘柄だけで決める（0・欠損・構成外は順位に入れない）。"""
    x = _frame([[0.0, 0.0, 5.0, 10.0, 20.0, 99.0, np.nan]])
    m = pd.DataFrame(
        [[True, True, True, True, True, False, True]], index=x.index, columns=x.columns
    )
    out = so.top_share_flag(x, m)
    # 正の構成銘柄は c, d, e の 3 つ → 上位 1/3 は e だけ（構成外の f の 99 は関係ない）
    assert out.iloc[0].tolist() == [False, False, False, False, True, False, False]
    # 構成外の値を変えても結果は変わらない
    x2 = x.copy()
    x2.loc[:, "f"] = 1.0
    assert so.top_share_flag(x2, m).equals(out)


def test_top_share_flag_boundary_and_months_are_independent() -> None:
    """96 銘柄なら上位 1/3 はちょうど 32 銘柄（浮動小数点の端数で落ちない）。翌月の値は当月に影響しない。"""
    cols = [f"s{i}" for i in range(96)]
    x = pd.DataFrame(
        [np.arange(1, 97, dtype=float), np.arange(96, 0, -1, dtype=float)],
        index=MONTHS[:2],
        columns=cols,
    )
    m = pd.DataFrame(True, index=x.index, columns=cols)
    out = so.top_share_flag(x, m)
    assert int(out.iloc[0].sum()) == 32
    assert out.iloc[0, 64:].all() and not out.iloc[0, :64].any()
    # 2 か月目は逆順 → 上位は先頭の 32 銘柄。1 か月目の結果は 2 か月目の値に依らない
    assert out.iloc[1, :32].all() and not out.iloc[1, 32:].any()
    one = so.top_share_flag(x.iloc[:1], m.iloc[:1])
    assert one.iloc[0].equals(out.iloc[0])
    # 同順位は平均順位で、そろって入るか外れる
    tie = pd.DataFrame([[1.0, 2.0, 3.0, 3.0, 3.0, 3.0]], index=MONTHS[:1])
    mt = pd.DataFrame(True, index=tie.index, columns=tie.columns)
    assert so.top_share_flag(tie, mt).iloc[0].tolist() == [False] * 2 + [True] * 4


def test_reprisk_flags_require_controlling_promoter() -> None:
    """支配株主ありはプロモーター 50% 以上（50 を含む）。プロモーターの欠損は偽。"""
    rri = _frame([[1.0, 2.0, 30.0, 40.0, 50.0, 60.0]])
    m = pd.DataFrame(True, index=rri.index, columns=rri.columns)
    prom = _frame([[90.0, 90.0, 90.0, 50.0, 49.0, np.nan]])
    f = so.reprisk_flags(rri, prom, m)
    assert f["gov:reprisk_hi"].iloc[0].tolist() == [False] * 4 + [True, True]
    assert f["gov:reprisk_ctrl"].iloc[0].tolist() == [False] * 6
    prom2 = _frame([[90.0, 90.0, 90.0, 90.0, 50.0, 49.0]])
    f2 = so.reprisk_flags(rri, prom2, m)
    assert f2["gov:reprisk_ctrl"].iloc[0].tolist() == [False] * 4 + [True, False]
    # 支配の掛け合わせは、上位 1/3 の部分集合
    assert not (f2["gov:reprisk_ctrl"] & ~f2["gov:reprisk_hi"]).any().any()


def test_non_financial_excludes_financials_and_unknown_sector() -> None:
    """金融（GICS 40）とセクター不明の銘柄は落とす。"""
    flag = pd.DataFrame(
        [[True, True, True, False]], index=MONTHS[:1], columns=list("abcd")
    )
    sec = _frame([[40.0, 20.0, np.nan, 20.0]], cols=list("abcd"))
    assert so.non_financial(flag, sec).iloc[0].tolist() == [False, True, False, False]


def test_specs_carry_kind_sign_and_hypothesis(monkeypatch: pytest.MonkeyPatch) -> None:
    """``specs`` は :data:`SIGNALS` の順に、種類・向き・仮説・系統を Spec に写す（パネルは差し替え）。"""
    fake = {
        n: (_frame([[1.0]]) > 0 if k == "flag" else _frame([[1.0]]))
        for n, k, _, _ in so.SIGNALS
    }
    monkeypatch.setattr(so, "panels", lambda: fake)
    out = so.specs()
    assert [s.name for s in out] == [n for n, *_ in so.SIGNALS]
    for s, (n, k, sign, hyp) in zip(out, so.SIGNALS):
        assert isinstance(s, sa.Spec)
        assert (s.kind, s.sign, s.hypothesis, s.family) == (k, sign, hyp, so.FAMILY)
        assert s.panel is fake[n]
        assert s.lo


def test_results_markdown_sorts_and_labels() -> None:
    """README の表は判定 → t の順で、探索的なものに印を付け、n はフラグ数 / Q5 の数を使う。"""
    t = pd.DataFrame(
        {
            "kind": ["flag", "rank", "flag"],
            "sign": [-1, 1, -1],
            "verdict": ["fail", "pass", "fail"],
            "hypothesis": ["x", "y", so.EXPLORATORY + "z"],
            "dev_q5_ew": [1.0, 2.0, 3.0],
            "dev_q5_ew_t": [0.5, 2.5, 1.5],
            "dev_n_flag": [20.0, np.nan, 12.0],
            "dev_n_q5": [np.nan, 57.0, np.nan],
        },
        index=["own:a", "own:b", "own:c"],
    )
    md = s04_run.results_markdown(t).splitlines()
    assert md[2].startswith("| `own:b` |") and md[2].endswith("| 57.0 |")
    assert md[3].startswith("| `own:c`（探索的） |") and md[3].endswith("| 12.0 |")
    assert md[4].startswith("| `own:a` |")
    assert "2.00（2.50）" in md[2]


def test_load_table_keeps_na_verdict(tmp_path: Path) -> None:
    """判定の ``"n/a"`` は文字列のまま読み、空のセルだけを欠損にする（既定の read_csv は n/a を欠損にする）。"""
    path = tmp_path / "standalone.csv"
    pd.DataFrame(
        {"verdict": ["n/a", "pass"], "dev_q5_ew": [np.nan, 1.5]},
        index=pd.Index(["gov:x", "own:y"], name="name"),
    ).to_csv(path)
    t = s04_run.load_table(path)
    assert t["verdict"].tolist() == ["n/a", "pass"]
    assert np.isnan(t.loc["gov:x", "dev_q5_ew"]) and t.loc["own:y", "dev_q5_ew"] == 1.5
    assert pd.read_csv(path, index_col=0)["verdict"].isna().sum() == 1
