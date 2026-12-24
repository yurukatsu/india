"""t026（新規の買いを売買代金 20 日分までに抑える）の部品のテスト。

確かめること（計画の ``implementation_notes``）:

- 上限を外す（``mode="off"``）と、t014 の組み方（``hysteresis_portfolio(..., rebalance="drift")``）と完全に一致する。
  上限を 5% だけにした場合（売買代金が無限大）も、数値誤差の範囲で一致する。
- 水位合わせはウェイトの合計を保ち、上限・5% を守り、継続保有を減らさない。配る順番も決めたとおり。
- ADV の無い銘柄は買わない。30 銘柄を割るときは選び直す。

実行: ``uv run pytest auto_research/tests/test_t026_feasibility_cap.py -q``（合成データだけなので数秒）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from auto_research.common import data
from auto_research.common.portfolio import enforce_cap, hysteresis_portfolio
from auto_research.t026_feasibility_cap.cap import (
    apply_caps,
    capped_decision,
    capped_portfolio,
    entry_caps,
    equal_increments,
    liquidity_limit,
    pro_rata_fill,
    water_fill,
)

ME = pd.offsets.MonthEnd()


def _synthetic(
    monkeypatch: pytest.MonkeyPatch, n_names: int = 150, n_months: int = 40
) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    """合成のユニバース・リターン・スコアで ``data`` の読み込みを置き換える。

    Args:
        monkeypatch (pytest.MonkeyPatch): pytest の差し替え。
        n_names (int): 銘柄数。
        n_months (int): スコア月の数。

    Returns:
        tuple[pd.DatetimeIndex, pd.DataFrame]: スコア月と、持続性のあるスコア（AR(1)）。
    """
    rng = np.random.default_rng(7)
    months = pd.date_range("2008-01-31", periods=n_months, freq=ME)
    names = [f"b{i:03d}" for i in range(n_names)]
    mem = pd.DataFrame(True, index=months, columns=names)
    mem.iloc[12:, :6] = False  # 途中でユニバースから外れる銘柄
    mem.iloc[:8, -6:] = False  # 途中で入る銘柄
    ret_idx = months.append(pd.DatetimeIndex([months[-1] + ME]))
    # 値動きは小さくする（ドリフトで 5% を超える保有が出ず、enforce_cap の切り詰めが起きない）
    rets = pd.DataFrame(
        rng.normal(0.005, 0.005, (len(ret_idx), n_names)), index=ret_idx, columns=names
    )
    z = np.zeros((n_months, n_names))
    z[0] = rng.normal(size=n_names)
    for t in range(1, n_months):
        z[t] = 0.85 * z[t - 1] + np.sqrt(1 - 0.85**2) * rng.normal(size=n_names)
    score = pd.DataFrame(z, index=months, columns=names)
    monkeypatch.setattr(data, "members", lambda: mem)
    monkeypatch.setattr(data, "score_months", lambda start=None: months)
    monkeypatch.setattr(data, "returns", lambda kind="rtn": rets)
    return months, score


def test_equal_increments_levels_and_conserves() -> None:
    """同じ額ずつ足し、空きの小さい銘柄は空きまで。合計は配る量と一致する。"""
    room = pd.Series({"a": 0.01, "b": 0.02, "c": 0.05})
    add = equal_increments(room, 0.04)
    assert add.to_dict() == pytest.approx({"a": 0.01, "b": 0.015, "c": 0.015})
    assert add.sum() == pytest.approx(0.04, abs=1e-15)
    # 空きの合計より多ければ、全員を空きいっぱいまで
    full = equal_increments(room, 1.0)
    pd.testing.assert_series_equal(full, room)
    assert equal_increments(room, 0.0).sum() == 0.0


def test_pro_rata_fill_saturates_and_redistributes() -> None:
    """比例で配り、空きを超える銘柄は空きで止めて、残りをほかに比例して配る。"""
    base = pd.Series({"a": 0.04, "b": 0.02, "c": 0.02})
    room = pd.Series({"a": 0.005, "b": 0.05, "c": 0.05})
    add = pro_rata_fill(base, room, 0.03)
    assert add["a"] == pytest.approx(0.005)
    assert add["b"] == pytest.approx(0.0125)
    assert add["c"] == pytest.approx(0.0125)
    assert add.sum() == pytest.approx(0.03, abs=1e-15)
    # 配れる空きが足りなければ、空きの合計だけ配る
    assert pro_rata_fill(base, room, 1.0).sum() == pytest.approx(0.105)


def test_water_fill_no_binding_is_identity() -> None:
    """上限にかかる新規の買いが無ければ、w0 をそのまま返す（同じオブジェクト）。"""
    w0 = pd.Series({"a": 0.6, "n": 0.4})
    w, info = water_fill(
        w0, pd.Series({"a": 1.0}), pd.Index(["n"]), pd.Series({"n": 0.4}), 1.0
    )
    assert w is w0
    assert info["excess"] == 0.0 and info["leftover"] == 0.0


def test_water_fill_order_conserves_and_respects_caps() -> None:
    """超過は、ほかの新規 → 削られた継続保有 → 継続保有（w0 に比例、上限まで）の順に配る。"""
    # 1 銘柄の上限を 0.5 にした小さな例（合計 1）。
    # 継続保有: a（ドリフトのまま）、b（ドリフト後 0.15 → w0 で 0.10 に削られた）、c（上限 0.5 の手前）
    # 新規: n1（上限 0.01 → 超過 0.095）、n2（上限 0.07、空き 0.02）、n3（上限 0.06、空き 0.01）
    w0 = pd.Series(
        {"a": 0.20, "b": 0.10, "c": 0.495, "n1": 0.105, "n2": 0.05, "n3": 0.05}
    )
    pre = pd.Series({"a": 0.20, "b": 0.15, "c": 0.495, "x": 0.155})
    new = pd.Index(["n1", "n2", "n3"])
    cap = pd.Series({"n1": 0.01, "n2": 0.07, "n3": 0.06})
    w, info = water_fill(w0, pre, new, cap, max_weight=0.5)
    # 重さは保たれる（配りきれない分は無い）
    assert w.sum() == pytest.approx(1.0, abs=1e-15)
    assert info["leftover"] == 0.0
    assert info["excess"] == pytest.approx(0.095)
    # 1. ほかの新規の買い（n2、n3）は上限まで
    assert w["n1"] == pytest.approx(0.01)
    assert w["n2"] == pytest.approx(0.07) and w["n3"] == pytest.approx(0.06)
    assert info["to_new"] == pytest.approx(0.03)
    # 2. 削られた b はドリフト後まで戻る
    assert info["to_restore"] == pytest.approx(0.05)
    # 3. 残り 0.015 は a・b・c に w0 に比例。c は上限 0.5 で止まり（+0.005）、
    #    残り 0.01 を a と b に 0.20 : 0.10 で配る
    assert info["to_cont"] == pytest.approx(0.015)
    assert w["c"] == pytest.approx(0.5)
    assert w["a"] == pytest.approx(0.20 + 0.01 * 2 / 3)
    assert w["b"] == pytest.approx(0.15 + 0.01 / 3)
    # 継続保有は減らない、新規の買いは上限以下
    assert (w[["a", "b", "c"]] >= w0[["a", "b", "c"]]).all()
    assert (w[new] <= cap + 1e-15).all()


def test_water_fill_leftover_when_nowhere_to_go() -> None:
    """配り先がすべて満杯なら、配りきれない分を記録する（合計 1 には run_builder で戻す）。"""
    w0 = pd.Series({"n1": 0.5, "n2": 0.5})
    cap = pd.Series({"n1": 0.1, "n2": 0.5})
    w, info = water_fill(w0, pd.Series(dtype=float), pd.Index(["n1", "n2"]), cap, 0.5)
    assert w["n1"] == pytest.approx(0.1) and w["n2"] == pytest.approx(0.5)
    assert info["leftover"] == pytest.approx(0.4)
    assert w.sum() + info["leftover"] == pytest.approx(1.0)


def test_five_percent_only_matches_enforce_cap() -> None:
    """流動性が十分で 5% だけが効くとき、水位合わせ + enforce_cap は enforce_cap だけと一致する。"""
    rng = np.random.default_rng(3)
    cont = pd.Series(rng.uniform(0.005, 0.03, 40), index=[f"c{i}" for i in range(40)])
    cont["c0"] = 0.06  # ドリフトで 5% を超えた継続保有
    new = pd.Series(0.07, index=["n1", "n2", "n3"])  # 新規が 5% を超える月
    w0 = pd.concat([cont, new])
    w0 = w0 / w0.sum()
    assert (w0[new.index] > 0.05).all() and w0["c0"] > 0.05
    # 継続保有はドリフトのまま（売却した x の分が新規に回った）
    pre = pd.concat([w0[cont.index], pd.Series({"x": 1.0 - w0[cont.index].sum()})])
    cap = pd.Series(0.05, index=new.index)
    w, _ = water_fill(w0, pre, new.index, cap, max_weight=0.05)
    a = enforce_cap(w, 0.05)
    b = enforce_cap(w0, 0.05)
    assert (a - b.reindex(a.index)).abs().max() < 1e-12


def test_missing_adv_is_not_bought() -> None:
    """ADV が無い（または 0 の）新規の買いは上限 0 で、その月は買わない。記録に残る。"""
    adv = pd.Series({"n1": np.nan, "n2": 0.0, "n3": 1e9})
    lim = liquidity_limit(adv, pd.Index(["n1", "n2", "n3"]), 20.0, 250e6)
    assert lim["n1"] == 0.0 and lim["n2"] == 0.0 and lim["n3"] > 1.0
    w0 = pd.Series({"a": 0.4, "n1": 0.2, "n2": 0.2, "n3": 0.2})
    pre = pd.Series({"a": 1.0})
    w, info, ev = apply_caps(w0, pre, adv, 20.0, 250e6, "cap", 0.5)
    assert w["n1"] == 0.0 and w["n2"] == 0.0
    assert w.sum() == pytest.approx(1.0)
    assert info["n_zero"] == 2 and info["n_missing"] == 1
    assert ev.set_index("bid").loc["n1", "missing_adv"]
    assert not ev.set_index("bid").loc["n2", "missing_adv"]


def test_exclude_mode_drops_names_over_limit() -> None:
    """診断の除外では、上限を超える新規の買いは 0、超えない銘柄は流動性の上限まで受け取る。"""
    w0 = pd.Series({"n1": 0.02, "n2": 0.02, "n3": 0.02})
    lim = pd.Series({"n1": 0.01, "n2": 0.03, "n3": 0.5})
    caps = entry_caps(w0, lim, "exclude", 0.05)
    assert caps.tolist() == [0.0, 0.03, 0.05]
    w, _ = water_fill(w0, pd.Series(dtype=float), w0.index, caps, 0.05)
    assert w["n1"] == 0.0
    assert w["n2"] == pytest.approx(0.03) and w["n3"] == pytest.approx(0.03)


def test_reselect_when_below_min_holdings() -> None:
    """ADV の無い銘柄を外すと 30 銘柄を割る月は、候補から外して次の順位の銘柄で埋める。"""
    names = [f"s{i:02d}" for i in range(40)]
    pct = pd.Series(np.linspace(0.99, 0.01, 40), index=names)
    adv = pd.Series(1e9, index=names)
    adv["s01"] = np.nan
    w, info, _ = capped_decision(
        pct, pd.Series(dtype=float), adv, 0.9, 0.7, min_n=30, days=20.0
    )
    assert info["reselect"] == 1
    assert "s01" not in w.index
    assert "s30" in w.index  # 31 番目の銘柄が入る
    assert int((w > 0).sum()) == 30
    assert w.sum() == pytest.approx(1.0)


def test_identity_with_cap_off_and_infinite_liquidity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上限を外すと t014 の組み方と完全に一致し、売買代金が無限大（5% だけ）でも一致する。"""
    months, score = _synthetic(monkeypatch)
    ref = hysteresis_portfolio(score, enter=0.9, exit=0.7, rebalance="drift")
    off = capped_portfolio(score, mode="off")
    pd.testing.assert_frame_equal(off.weights, ref, check_exact=True)
    assert off.months.empty and off.events.empty
    inf_adv = pd.DataFrame(np.inf, index=months, columns=score.columns)
    five = capped_portfolio(score, adv_usd=inf_adv)
    a, b = five.weights.align(ref, fill_value=0.0)
    assert (a - b).abs().to_numpy().max() < 1e-12
    assert len(five.events) > 0 and not five.events["zero"].any()
    # t020 の組み方（0.80 / 0.50）でも同じ
    ref20 = hysteresis_portfolio(score, enter=0.8, exit=0.5, rebalance="drift")
    off20 = capped_portfolio(score, enter=0.8, exit=0.5, mode="off")
    pd.testing.assert_frame_equal(off20.weights, ref20, check_exact=True)


def test_capped_build_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """合成データで組むと、新規の買いは上限以下、ADV の無い銘柄は買わず、30 銘柄以上を保つ。"""
    months, score = _synthetic(monkeypatch)
    adv = pd.DataFrame(1e12, index=months, columns=score.columns)
    # 11 か月目から: 60 銘柄は上限 = 20 × 20 万 / 2.5 億 = 1.6%、40 銘柄は ADV が無い
    adv.iloc[10:, :60] = 2e5
    adv.iloc[10:, 60:100] = np.nan
    build = capped_portfolio(score, adv_usd=adv)
    w = build.weights
    assert ((w > 0).sum(axis=1) >= 30).all()
    assert np.allclose(w.sum(axis=1), 1.0)
    ev = build.events
    assert ev["capped"].any() and ev["zero"].any() and ev["missing_adv"].any()
    assert (ev["w"] <= ev["cap"] + 1e-15).all()
    wf = w.reindex(columns=w.columns.union(pd.Index(ev["bid"].unique())))
    wf = wf.fillna(0.0)
    final = np.array([wf.at[t, b] for t, b in zip(ev["t"], ev["bid"], strict=True)])
    assert (final[ev["missing_adv"].to_numpy()] == 0.0).all()
    # 判断の最大ウェイトが 5% 以下で配りきれた月は、enforce_cap は正規化だけ（丸め誤差まで一致）
    m = build.months
    clean = m.index[(m["w_max"] <= 0.05 + 1e-12) & (m["leftover"] == 0.0)]
    in_clean = ev["t"].isin(clean).to_numpy()
    assert in_clean.sum() > 0
    assert (final[in_clean] <= ev["cap"].to_numpy()[in_clean] + 1e-12).all()
    # 5% を超えた継続保有を切り詰める月は、t014 と同じく全体に比例して配るので、わずかに超えうる
    assert (final <= ev["cap"].to_numpy() * 1.01 + 1e-12).all()
    # 記録: 超過は 3 つの配り先と配りきれない分に分かれる
    parts = m["to_new"] + m["to_restore"] + m["to_cont"] + m["leftover"]
    assert np.allclose(parts, m["excess"], atol=1e-14)
    # 上限をかけない版と比べると、上限にかかった月だけが違う
    ref = hysteresis_portfolio(score, enter=0.9, exit=0.7, rebalance="drift")
    first_capped = m.index[m["n_capped"] > 0][0]
    before = ref.index < first_capped
    pd.testing.assert_frame_equal(
        w.loc[before].reindex(columns=ref.columns, fill_value=0.0),
        ref.loc[before],
        check_exact=True,
    )
