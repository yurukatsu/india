"""s07 のシグナル（:mod:`auto_research_india.common.sig_retail`）のテスト（データを読まない小さな合成データだけ）。

事前登録（PLAN_round2.md の s07 の表）との一致、向きの対応、フラグ化の根拠（同順位で Q5 が空になる）、
時点（各月の値がその月までの値だけで決まる・封印より後の行を落とす）を確かめる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import config
from auto_research_india.common import sig_retail as sr
from auto_research_india.common import standalone as sa

#: PLAN_round2.md の s07 の表（名前 → 向き）。結果を見る前に決めたもの
PLAN_SIGNS: dict[str, int] = {
    "ret:id_12_2": 1,
    "ret:id_36_13": 1,
    "ret:id_60_13": 1,
    "ret:on_12_2": -1,
    "ret:on_36_13": -1,
    "ret:on_60_13": -1,
    "ret:abn_to": 1,
    "ret:abn_to_q": 1,
    "ret:max_1m": -1,
    "ret:skew_1y": -1,
    "ret:ivol_3m": -1,
    "ret:vol_12m": -1,
    "ret:turn_12m": -1,
    "ret:amihud_3m": 1,
    "ret:zero_3m": 1,
    "ret:hi52": 1,
    "ret:fip": 1,
    "ret:low_price": 1,
    "ret:uc_12m": -1,
    "ret:lc_12m": -1,
    "tax:gain_all": 1,
    "tax:st_gain": 1,
    "tax:near_gain": 1,
    "tax:cgo_st": 1,
    "tax:cgo_lt": 1,
    "tax:mean_age": 1,
    "tax:loss_all": -1,
    "tax:cross_gain": -1,
    "tax:lt_gain": -1,
    "tax:lt_gain_exempt": -1,
}


def _months(n: int, start: str = "2015-01-31") -> pd.DatetimeIndex:
    """月末の日付を ``n`` 個返す。"""
    return pd.date_range(start, periods=n, freq=pd.offsets.MonthEnd())


# --------------------------------------------------------------------------- 事前登録との一致
def test_plan_names_and_signs_are_preregistered() -> None:
    """計画の 30 本が、計画の向きのままですべてある（向きを事後に変えていない）。"""
    defs = {d.name: d for d in sr.SIGNALS}
    assert len(defs) == len(sr.SIGNALS), "名前が重複している"
    for name, sign in PLAN_SIGNS.items():
        assert name in defs, name
        assert defs[name].sign == sign, name
        assert not defs[name].exploratory, name


def test_extra_signals_are_labelled_exploratory() -> None:
    """計画に無いシグナルは 3 本以下で、仮説が「（探索的）」で始まる。"""
    extra = [d for d in sr.SIGNALS if d.name not in PLAN_SIGNS]
    assert 0 < len(extra) <= 3
    assert all(d.hypothesis.startswith("（探索的）") for d in extra)
    assert all(d.exploratory for d in extra)


def test_flags_are_exactly_the_tie_heavy_ones() -> None:
    """フラグは、同順位で Q5 が空になる 3 本だけ（計画の「1 回以上のフラグ」）。ほかは順位。"""
    flags = {d.name for d in sr.SIGNALS if d.kind == "flag"}
    assert flags == {"ret:uc_12m", "ret:lc_12m", "tax:cross_gain"}
    assert all(d.transform == "any" for d in sr.SIGNALS if d.kind == "flag")
    assert all(d.kind in ("rank", "flag") for d in sr.SIGNALS)


def test_sign_mapping_of_price_features() -> None:
    """向きの対応: fip は離散性なので −fip（連続性）に +1、名目株価は log に +1、流動性はそのまま +1。"""
    defs = {d.name: d for d in sr.SIGNALS}
    assert (defs["ret:fip"].transform, defs["ret:fip"].sign) == ("neg", 1)
    assert (defs["ret:low_price"].transform, defs["ret:low_price"].sign) == ("log", 1)
    for name in ("ret:amihud_3m", "ret:zero_3m", "ret:hi52"):
        assert (defs[name].transform, defs[name].sign) == ("raw", 1), name
    m = pd.DataFrame([[True, True]], columns=list("AB"))
    fip = pd.DataFrame([[-0.3, 0.1]], columns=list("AB"))  # A は滑らか（連続的）
    cont = sr.apply_transform("neg", [fip], m)
    assert cont.loc[0, "A"] > cont.loc[0, "B"]  # 連続的な A ほど値が高い = +1 で上位


# --------------------------------------------------------------------------- 変換
def test_any_positive_flag() -> None:
    """窓の中の張り付き日の割合が正 ⇔ 1 日以上。欠損（データ不足）はフラグなし。"""
    x = pd.DataFrame({"A": [0.0, 1 / 252, np.nan, 0.5]})
    assert sr.any_positive(x)["A"].tolist() == [False, True, False, True]
    assert sr.any_positive(x)["A"].dtype == bool


def test_log_price_drops_nonpositive() -> None:
    """名目株価の対数。0 以下は欠損。"""
    out = sr.log_price(pd.DataFrame({"A": [100.0, 0.0, -1.0]}))["A"]
    assert out.iloc[0] == pytest.approx(np.log(100.0))
    assert out.iloc[1:].isna().all()


def test_member_pct_uses_only_members() -> None:
    """パーセンタイルは構成銘柄の中だけで付ける（構成外の値は順位に影響しない）。"""
    cols = list("ABCD")
    x = pd.DataFrame([[1.0, 2.0, 3.0, 100.0]], columns=cols)
    m = pd.DataFrame([[True, True, True, False]], columns=cols)
    p = sr.member_pct(x, m).iloc[0]
    assert p[["A", "B", "C"]].round(4).tolist() == [0.1667, 0.5, 0.8333]
    assert np.isnan(p["D"])
    # 構成外の値を変えても同じ
    x2 = x.copy()
    x2["D"] = -100.0
    pd.testing.assert_frame_equal(sr.member_pct(x2, m), sr.member_pct(x, m))


def test_pct_spread_needs_both_values() -> None:
    """日中 − 夜間のパーセンタイル差は、両方の値がある銘柄の中で付ける。"""
    cols = list("ABCD")
    m = pd.DataFrame([[True] * 4], columns=cols)
    a = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=cols)
    b = pd.DataFrame([[4.0, 3.0, 2.0, np.nan]], columns=cols)
    out = sr.pct_spread(a, b, m).iloc[0]
    assert np.isnan(out["D"])
    assert out[["A", "B", "C"]].round(4).tolist() == [-0.6667, 0.0, 0.6667]


def test_apply_transform_rejects_unknown() -> None:
    """知らない変換・素材の数の誤りは例外。"""
    m = pd.DataFrame([[True]], columns=["A"])
    x = pd.DataFrame([[1.0]], columns=["A"])
    with pytest.raises(ValueError):
        sr.apply_transform("zscore", [x], m)
    with pytest.raises(ValueError):
        sr.apply_transform("spread", [x], m)


# --------------------------------------------------------------------------- 時点
@pytest.mark.parametrize("transform", ["raw", "neg", "log", "any", "spread"])
def test_transforms_use_only_same_month(transform: str) -> None:
    """どの変換も、月 t の値は月 t の素材だけで決まる（後の月の値を変えても t は変わらない）。"""
    rng = np.random.default_rng(0)
    idx = _months(4)
    cols = [f"S{i}" for i in range(8)]
    a = pd.DataFrame(rng.uniform(0.1, 2.0, (4, 8)), index=idx, columns=cols)
    b = pd.DataFrame(rng.uniform(0.1, 2.0, (4, 8)), index=idx, columns=cols)
    m = pd.DataFrame(True, index=idx, columns=cols)
    m.iloc[3, :2] = False  # 最後の月だけ構成が変わる
    panels = [a, b] if transform == "spread" else [a]
    base = sr.apply_transform(transform, panels, m)
    # 最後の月（= 将来）の素材を大きく変える
    a2, b2 = a.copy(), b.copy()
    a2.iloc[3] = a2.iloc[3][::-1].to_numpy() * 50
    b2.iloc[3] = 0.0
    moved = sr.apply_transform(
        transform, [a2, b2] if transform == "spread" else [a2], m
    )
    pd.testing.assert_frame_equal(base.iloc[:3], moved.iloc[:3])


def _ha_inputs(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """年齢分布の作り直しのテスト用の小さな合成データ（終値・回転率・月次の浮動株比率）。

    A は全期間、B は 2014-01 から、C は 2016-06 から浮動株比率があり、D は一度も無い。
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2013-01-01", "2016-12-30")
    cols = list("ABCD")
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), 4)), axis=0)),
        index=days,
        columns=cols,
    )
    turnover = pd.DataFrame(
        rng.uniform(0.002, 0.02, (len(days), 4)), index=days, columns=cols
    )
    months = pd.date_range("2013-01-31", "2016-12-31", freq=pd.offsets.MonthEnd())
    ff = pd.DataFrame(np.nan, index=months, columns=cols)
    ff["A"] = 40.0
    ff.loc["2014-01-31":, "B"] = 60.0
    ff.loc["2016-06-30":, "C"] = 20.0
    return close, turnover, ff


def test_pit_holding_age_ignores_later_data() -> None:
    """時点を厳密にした年齢分布: 月 t の値は、t より後の終値・回転率・浮動株比率を変えても変わらない。

    対照として、浮動株比率を全期間で一度に埋めると（2026-12 に直す前の上流の作り方）、C（浮動株比率が t より後に
    始まる）の t 以前の日の値が後の浮動株比率で変わることも確かめる。
    """
    close, turnover, ff = _ha_inputs()
    t0 = pd.Timestamp("2016-03-31")
    months = pd.date_range("2015-10-31", "2016-09-30", freq=pd.offsets.MonthEnd())
    names = ("st_gain", "gain_all", "mean_age", "cross_gain", "lt_gain")
    base = sr.pit_holding_age(close, turnover, ff, months, names)
    # t0 より後だけを大きく変える（価格・回転率・浮動株比率。C の浮動株比率は 5% から始まる）
    after = close.index > t0
    close2, turnover2, ff2 = close.copy(), turnover.copy(), ff.copy()
    close2.loc[after] *= 3.0
    turnover2.loc[after] *= 5.0
    ff2.loc[ff2.index > t0] = [90.0, 10.0, 5.0, 80.0]
    moved = sr.pit_holding_age(close2, turnover2, ff2, months, names)
    for k in names:
        assert base[k].loc[:t0].notna().all().all(), k
        pd.testing.assert_frame_equal(base[k].loc[:t0], moved[k].loc[:t0])
        assert not base[k].loc[t0:].iloc[1:].equals(moved[k].loc[t0:].iloc[1:]), k
    # 対照: 全期間の浮動株比率を一度に埋めると、C の t0 以前の日の値が後の浮動株比率で変わる
    b = sr._holding_age_builder()
    one = b.daily_ff(ff, close.index, close.columns).loc[:t0, "C"]
    two = b.daily_ff(ff2, close.index, close.columns).loc[:t0, "C"]
    assert not np.allclose(one, two)


def test_pit_holding_age_needs_ff() -> None:
    """浮動株比率が 1 つも無い月は欠損（後の値で埋めない）。"""
    close, turnover, ff = _ha_inputs()
    ff.loc[:"2013-12-31"] = np.nan
    months = pd.DatetimeIndex(["2013-12-31", "2014-01-31"])
    out = sr.pit_holding_age(close, turnover, ff, months, ("st_gain",))["st_gain"]
    assert out.loc["2013-12-31"].isna().all()
    assert out.loc["2014-01-31"].notna().all()


def test_tax_signals_use_pit_holding_age() -> None:
    """税のシグナルは、上流の alpha ではなく時点を厳密にした年齢分布（``ha:``）を使う。"""
    tax = [d for d in sr.SIGNALS if d.name.startswith("tax:")]
    assert len(tax) == 10
    for d in tax:
        kind, _, name = d.sources[0].partition(":")
        assert kind == "ha" and name in sr.HOLDING_AGE_NAMES, d.name
    assert not any(
        s.startswith("alpha:holding_age") for d in sr.SIGNALS for s in d.sources
    )


def test_month_end_index_aligns_and_seals() -> None:
    """インデックスを月末にそろえ、最終スコア月より後の行は落とす（封印の二重の確認）。"""
    last = config.last_score_month()
    idx = pd.DatetimeIndex([last - pd.offsets.MonthEnd(1), last + pd.Timedelta(days=3)])
    idx = idx.insert(0, pd.Timestamp("2015-03-02"))
    p = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=idx)
    out = sr.month_end_index(p)
    assert out.index.max() <= last
    assert pd.Timestamp("2015-03-31") in out.index
    assert len(out) == 2


# --------------------------------------------------------------------------- 同順位（フラグ化の根拠）
def test_q5_sizes_match_harness_split() -> None:
    """Q5 の銘柄数は評価の部品（:func:`standalone._pct` と同じ 5 分位）と一致する。"""
    rng = np.random.default_rng(1)
    idx = _months(3)
    cols = [f"S{i}" for i in range(100)]
    x = pd.DataFrame(rng.normal(size=(3, 100)), index=idx, columns=cols)
    x.iloc[1, :60] = 0.0  # 2 か月目は 60% が 0
    m = pd.DataFrame(True, index=idx, columns=cols)
    for sign in (1, -1):
        s = (x * sign).where(m)
        q = np.floor(sa._pct(s) * sa.N_Q).clip(upper=sa.N_Q - 1) + 1
        expect = (q == sa.N_Q).sum(axis=1).astype(float)
        got = sr.q5_sizes(x, sign, m, min_valid=10)
        pd.testing.assert_series_equal(got, expect, check_names=False)


def test_tie_heavy_top_makes_q5_empty() -> None:
    """0 が 90% の値（張り付き日の割合など）は、向き −1 だと 0 が上端に並んで Q5 が空になる。+1 なら空でない。"""
    cols = [f"S{i}" for i in range(100)]
    x = pd.DataFrame([[0.0] * 90 + list(np.linspace(0.01, 0.1, 10))], columns=cols)
    m = pd.DataFrame([[True] * 100], columns=cols)
    assert sr.q5_sizes(x, -1, m, min_valid=10).iloc[0] == 0
    assert sr.q5_sizes(x, 1, m, min_valid=10).iloc[0] == 10
    assert sr.top_tie_share(x, -1, m).iloc[0] == pytest.approx(0.9)
    # 0 が 30% なら、向き −1 でも 0 の平均順位は 0.85 で Q5 に入る（空にならない）
    y = pd.DataFrame([[0.0] * 30 + list(np.linspace(0.01, 0.7, 70))], columns=cols)
    assert sr.q5_sizes(y, -1, m, min_valid=10).iloc[0] == 30
    # 有効な銘柄が足りない月は NaN
    assert np.isnan(sr.q5_sizes(x, 1, m, min_valid=200).iloc[0])
