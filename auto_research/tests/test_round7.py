"""第 7 ラウンドの部品のテスト（新しい観点のシグナル、上乗せ、負け銘柄の拒否）。

実行: ``uv run pytest auto_research/tests/test_round7.py``（合成データだけなので数秒）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import angles, data, round7
from auto_research.common.portfolio import cs_pct

ME = pd.offsets.MonthEnd()


def _patch(
    monkeypatch: pytest.MonkeyPatch,
    n_months: int = 84,
    n_names: int = 40,
    seed: int = 0,
) -> pd.DataFrame:
    """合成のリターン・ユニバースに差し替える。

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest の差し替え。
        n_months (int): 月数。
        n_names (int): 銘柄数。
        seed (int): 乱数の種。

    Returns:
        pd.DataFrame: リターン（月末 × 銘柄）。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2005-01-31", periods=n_months, freq=ME)
    cols = [f"s{i:03d}" for i in range(n_names)]
    rtn = pd.DataFrame(
        rng.normal(0.0, 0.05, (n_months, n_names)), index=idx, columns=cols
    )
    mem = pd.DataFrame(True, index=idx, columns=cols)
    monkeypatch.setattr(data, "score_months", lambda start=None: idx)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": rtn)
    monkeypatch.setattr(data, "members", lambda: mem)
    return rtn


def test_seasonality_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """スコア月 t の seas_same は、行 t−11、t−23、… の（横断面の平均を引いた）リターンの平均。"""
    rtn = _patch(monkeypatch)
    s = angles.seasonality(max_years=5, min_obs=3)["seas_same"]
    x = rtn.sub(rtn.mean(axis=1), axis=0)
    t = rtn.index[70]
    rows = [rtn.index[70 - 12 * k + 1] for k in range(1, 6)]
    assert all(r.month == (t + ME).month for r in rows)  # 予測する月と同じ暦月
    exp = x.loc[rows].mean()
    np.testing.assert_allclose(s.loc[t].to_numpy(), exp.to_numpy())
    # 観測が 3 未満の月は欠損
    assert s.iloc[:24].isna().all().all()


def test_seasonality_finds_planted_month(monkeypatch: pytest.MonkeyPatch) -> None:
    """毎年 1 月に強い銘柄は、12 月末のスコア月で seas_same が最上位になる。"""
    rtn = _patch(monkeypatch)
    jan = rtn.index.month == 1
    rtn.loc[jan, "s000"] += 0.20
    s = angles.seasonality()["seas_same"]
    dec = [t for t in s.index if t.month == 12 and s.loc[t].notna().any()]
    assert dec
    for t in dec:
        assert s.loc[t].idxmax() == "s000"
    nov = [t for t in s.index if t.month == 11 and s.loc[t].notna().any()]
    assert all(s.loc[t].idxmax() != "s000" or s.loc[t, "s000"] < 0.1 for t in nov)


def test_industry_momentum_cap_weighted(monkeypatch: pytest.MonkeyPatch) -> None:
    """業種リターンは前月末の時価総額で加重する。業種の 12−1 か月は業種の系列から作る。"""
    rtn = _patch(monkeypatch, n_months=30, n_names=40)
    cols = rtn.columns
    code = pd.DataFrame(
        np.where(np.arange(40) < 20, 10101010, 20202020)[None, :].repeat(30, axis=0),
        index=rtn.index,
        columns=cols,
    )
    cap = pd.DataFrame(
        np.linspace(1, 40, 40)[None, :].repeat(30, axis=0),
        index=rtn.index,
        columns=cols,
    )
    monkeypatch.setattr(angles, "gics", lambda: code)
    monkeypatch.setattr(data, "monthly", lambda field: cap)
    im = angles.industry_momentum(level=4, min_n=3)
    t = rtn.index[15]
    w = cap.loc[rtn.index[14], cols[:20]]
    exp = float((rtn.loc[t, cols[:20]] * w).sum() / w.sum())
    assert im["im_1m"].loc[t, "s000"] == pytest.approx(exp)
    assert im["im_1m"].loc[t, cols[:20]].nunique() == 1
    # 12−1 か月: 行 t−11〜t−1 の業種リターンの積
    g = pd.Series(
        {
            d: float(
                (rtn.loc[d, cols[:20]] * cap.loc[p, cols[:20]]).sum()
                / cap.loc[p, cols[:20]].sum()
            )
            for p, d in zip(rtn.index[:-1], rtn.index[1:], strict=True)
        }
    )
    exp12 = float(np.prod(1 + g.loc[rtn.index[4] : rtn.index[14]]) - 1)
    assert im["im_12_1"].loc[t, "s005"] == pytest.approx(exp12)


def test_connected_momentum_picks_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    """リターンがほぼ同じ 2 銘柄は、k = 1 でお互いを相手に選ぶ。"""
    rtn = _patch(monkeypatch, n_months=60, n_names=30)
    rtn["s001"] = rtn["s000"] + 1e-4
    monkeypatch.setattr(angles.config, "BUILD_START", rtn.index[48])
    cm = angles.connected_momentum(window=36, k=1, min_obs=24)
    t = rtn.index[50]
    assert cm["cm_1m"].loc[t, "s000"] == pytest.approx(rtn.loc[t, "s001"])
    assert cm["cm_1m"].loc[t, "s001"] == pytest.approx(rtn.loc[t, "s000"])


def test_overlay_extremes(monkeypatch: pytest.MonkeyPatch) -> None:
    """重み 0 ならスコアの順位のまま、シグナルが無い銘柄はスコアの値を使う。"""
    _patch(monkeypatch, n_months=3, n_names=40)
    idx = data.score_months()
    rng = np.random.default_rng(1)
    score = pd.DataFrame(
        rng.normal(size=(3, 40)), index=idx, columns=data.members().columns
    )
    sig = pd.DataFrame(rng.normal(size=(3, 40)), index=idx, columns=score.columns)
    pd.testing.assert_frame_equal(round7.overlay(score, sig, 0.0), cs_pct(score))
    sig.iloc[:, :10] = np.nan
    mixed = round7.overlay(score, sig, 0.5)
    assert mixed.notna().all().all()
    assert (mixed.rank(axis=1) != cs_pct(score).rank(axis=1)).any().any()


def test_veto_caps_only_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """負け銘柄の予測の上位 q だけ 0.85 以下に抑え、ほかはそのまま。"""
    _patch(monkeypatch, n_months=2, n_names=50)
    idx = data.score_months()
    cols = data.members().columns
    score = pd.DataFrame(np.tile(np.arange(50.0), (2, 1)), index=idx, columns=cols)
    loser = pd.DataFrame(
        np.tile(np.arange(50.0)[::-1], (2, 1)), index=idx, columns=cols
    )
    loser.iloc[:, -1] = 100.0  # 最上位のスコアの銘柄を負け銘柄に
    v = round7.veto(score, loser, 0.2)
    base = cs_pct(score)
    flagged = cs_pct(loser) >= 0.8
    assert (v.where(flagged).fillna(0.0) <= round7.VETO_CAP + 1e-12).all().all()
    pd.testing.assert_frame_equal(v.where(~flagged), base.where(~flagged))
    assert v.iloc[0, -1] == pytest.approx(round7.VETO_CAP)


def test_timing_delays_sale_and_buy(monkeypatch: pytest.MonkeyPatch) -> None:
    """時期の規則: 季節性が高い保有は売りが 1 か月遅れ、季節性が低い新規は買いが 1 か月遅れる。"""
    from auto_research.common.taxbuild import TimingRule, tax_build

    _patch(monkeypatch, n_months=3, n_names=100)
    idx = data.score_months()
    cols = data.members().columns
    s0 = np.arange(100.0)
    score = pd.DataFrame(np.tile(s0, (3, 1)), index=idx, columns=cols)
    # 月 1: 保有の s095 が 0.65 付近に落ち、s050 が最上位に上がる
    score.iloc[1, 95], score.iloc[1, 65] = 65.0, 95.0
    score.iloc[1, 50] = 200.0
    sig = pd.DataFrame(0.5, index=idx, columns=cols)
    sig.loc[idx[1], "s095"] = 0.95  # 売りを待つ
    sig.loc[idx[1], "s050"] = 0.05  # 買いを待つ
    w0 = tax_build(score)[0].reindex(columns=cols).fillna(0.0)
    w1, log = tax_build(score, timing=TimingRule(sig))
    w1 = w1.reindex(columns=cols).fillna(0.0)
    t = idx[1]
    assert w0.loc[t, "s095"] == 0 and w1.loc[t, "s095"] > 0
    assert w0.loc[t, "s050"] > 0 and w1.loc[t, "s050"] == 0
    assert log.loc[t, "sell_delayed"] == 1 and log.loc[t, "buy_delayed"] == 1
    # 規則が当たらない月は同じ
    pd.testing.assert_series_equal(w0.loc[idx[0]], w1.loc[idx[0]])
