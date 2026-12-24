"""t024: 損出し（含み損の短期ロットを月末に売って、翌営業日に買い戻す）。

スコアも組み方も変えず、税の台帳の上でだけ手を入れる。

- **規則（結果を見る前に決めた本命）**: 毎月の判断日 t に、通常の売買の後、税額の計算の前に、銘柄ごとに
  FIFO の先頭から見て「短期（保有 12 か月以内）」かつ「時価が取得単価の 90% 以下」のロットを t の終値で売る
  （条件を満たさないロットで止める）。同じ数量を **翌営業日 d1 の終値で買い戻す**
  （:class:`auto_research.common.ledger.HarvestRule` の ``threshold=0.10``、``rebuy_gap``、``rebuy_date``）。
  - 保有とウェイトは変わらない。損は FY(t) に実現する。
  - 買い戻したロットの取得日は d1、取得単価は ``p_t × (1 + g)``（g は d1 の日次リターン）。
  - 1 日の値動きの分 ``数量 × p_t × g``（上がれば損、下がれば得）を t の月のコストとして払う。
  - 売り 25bp、買い戻し 15bp のコストを払う。
  - 翌営業日のリターンが無い銘柄は損出ししない。開発期間の最後の判断（2021-12）は、d1 が封印の外なので
    損出ししない（t014 と一致する）。
  - 営業日の暦は、日次リターンが 50 銘柄以上ある日（抜けは 2003-01-01 の 1 日だけで、判断日にも d1 にも
    当たらない）。
  - FPI は受け渡しを伴う売買しかできず、日計りの相殺はできない。同じ日の売りと買い戻しは清算で相殺され、
    損が認められないおそれがあるので、翌営業日の買い戻しを本命にした（審査役の指摘。結果を見る前に変更）。
- **ねらい**: 実現した短期の損は、同じ年度の短期の益（23.92%）と長期の益（14.95%）を消し、余りは 8 年
  繰り越せる。買い戻したロットは取得単価が下がるので将来の益は増えるが、12 か月超持てば長期（14.95%）で
  課税される。税率の差と、納税の繰り延べの分だけ得をする。インドには米国のような wash-sale 規則が無い。
- **評価**: 主指標は第 4 ラウンドから、税の履歴を 2009-01 で切り捨てた台帳の税後超過（``dev_at_excess_rs``）。
- **採用の条件（結果を見る前に決めた。4 つすべて）**:
  1. t014 との同じ月どうしの差（切り捨てた台帳）が、平均で正、Newey–West t（6 ラグ）≥ 1、3 つのサブ期間
     （2009–13、2014–17、2018–21）のうち 2 つ以上で正。
  2. 規則はスコアに依らないので、ほかの 9 スコア（t002、t004、t009、t016〜t019、t021、t022）の本命の
     ウェイトにも同じ規則を当て、保存済みの月次と比べる。9 つのうち 7 つ以上で差が正、かつ差の平均が正。
  3. 繰り延べの確認: 期末に全部売った場合の税を引いた版で、``dev_at_excess_rs_liq``（t024）−
     ``dev_at_excess_rs_liq``（t014）≥ 0。損出しの得の一部は繰り延べなので、繰り延べだけの得では採用しない。
  4. インパクトの確認: t014 との差から、運用額 5,000 万ドルでの損出しの売買（t の売りと d1 の買い戻しの
     2 回）のインパクト（平方根則。σ・ADV・上限 10% は ``impact_series`` と同じ）を引いて ≥ 0。
     損益分岐の運用額も示す。
- **変種（診断。採否には使わない、t014 だけ）**: (a) 同じ日の買い戻し（FPI には実行できない上限。1 日の
  ずれのコストを測る）、(b) 閾値 20%（翌営業日）、(c) 長期のロットも損出し（翌営業日）。

注意（モデルに入れていないこと）:

- 法令: インドに wash-sale 規則は無いが、一般的租税回避否認規定（GAAR。税の利益が 3 億ルピーを超える
  取り決めが対象）で、税の利益が主目的の取引と見なされうる。FPI の受け渡しの規則とあわせて、実施前に
  税務の確認が要る。
- 保有期間: 買い戻したロットの保有期間は買い戻した日から数え直す（台帳はこの通りに扱う）。
- インパクト: 損出しの売買は保有を変えないが、市場では売買が生じる。主指標には含めず、条件 4 で確かめる。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t024_tax_loss_harvest.run``
（数分）
"""

from __future__ import annotations

import importlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    evaluate,
    evaluate_many,
    finish_trial,
    liquidity,
    metrics_frame,
    trial_monthly,
)
from auto_research.common.ledger import HarvestRule

TRIAL = "t024"
NAME = "tax_loss_harvest"
PARENT = "t014"
SUMMARY = (
    "t014 のまま、含み損が 10% 以上の短期ロットを毎月末に売って翌営業日に買い戻す（損出し。FIFO の先頭から、"
    "保有は変えない）。実現した損で短期・長期の益の税を減らす"
)
OUT = Path(__file__).resolve().parent / "output"
#: 本命の閾値（含み損 10% 以上の短期ロット）
THRESHOLD = 0.10
#: 営業日と見なす、日次リターンのある銘柄数の下限
MIN_NAMES = 50
#: インパクトの確認に使う運用額（USD）
GUARD_AUM = 50e6
#: インパクトを試算する運用額（USD）
AUMS: tuple[float, ...] = (25e6, 50e6, 100e6, 250e6)
#: スコアに依らないことを確かめるスコア（t014 以外の 9 つ。各トライの本命のウェイト）
PANEL: tuple[str, ...] = (
    "t002",
    "t004",
    "t009",
    "t016",
    "t017",
    "t018",
    "t019",
    "t021",
    "t022",
)
MIN_WINS = 7
#: 表に出す指標
KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_tax_drag_rs",
    "dev_at_excess_rs_liq",
    "dev_at_excess",
    "dev_tax_drag",
    "dev_at_excess_liq",
    "dev_cost_drag",
    "dev_pretax_excess",
    "dev_harvest_turnover",
    "dev_turnover",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
]


def rebuy_calendar() -> tuple[pd.DataFrame, pd.Series]:
    """判断日 t（月末の最終営業日）の終値から、翌営業日 d1 の終値までのリターンと、d1 の日付。

    営業日は、日次リターンのある銘柄が ``MIN_NAMES`` 以上の日。t と d1 の間に営業日でない日があれば、
    その日のリターンも複利で含める（欠損は 0）。d1 のリターンが欠損の銘柄は欠損のままにする（台帳は
    損出ししない）。d1 が読み込めるデータの外（封印中なら 2021-12）の月は、行がすべて欠損。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 月末 × 銘柄の 1 日のリターン（小数）と、月末 → d1 の日付。

    Examples:
        >>> gap, d1 = rebuy_calendar()  # doctest: +SKIP
        >>> d1.loc["2015-02-28"]  # doctest: +SKIP
        Timestamp('2015-03-02 00:00:00')
    """
    ret = data.daily("ret")
    days = ret.index[ret.notna().sum(axis=1) >= MIN_NAMES]
    last = data.month_end_last_day(days)
    arr = ret.to_numpy(dtype=float)
    out = np.full((len(last), ret.shape[1]), np.nan)
    d1 = pd.Series(pd.NaT, index=last.index, dtype="datetime64[ns]")
    for j, (month, t_day) in enumerate(last.items()):
        k = days.get_loc(t_day)
        if k + 1 >= len(days):
            continue
        nxt = days[k + 1]
        d1.loc[month] = nxt
        lo, hi = ret.index.get_loc(t_day), ret.index.get_loc(nxt)
        block = arr[lo + 1 : hi + 1]
        g = np.prod(1.0 + np.nan_to_num(block[:-1]), axis=0) * (1.0 + block[-1]) - 1.0
        out[j] = g
    return pd.DataFrame(out, index=last.index, columns=ret.columns), d1


def rules() -> tuple[HarvestRule, dict[str, HarvestRule]]:
    """本命の規則と、診断の変種の規則。

    Returns:
        tuple[HarvestRule, dict[str, HarvestRule]]: 本命（翌営業日に買い戻す）と、変種の名前 → 規則。

    Examples:
        >>> main, diag = rules()  # doctest: +SKIP
        >>> sorted(diag)  # doctest: +SKIP
        ['same_day', 'thr20', 'with_long']
    """
    gap, d1 = rebuy_calendar()
    main = HarvestRule(threshold=THRESHOLD, rebuy_gap=gap, rebuy_date=d1)
    diag = {
        "same_day": HarvestRule(threshold=THRESHOLD),
        "thr20": HarvestRule(threshold=0.20, rebuy_gap=gap, rebuy_date=d1),
        "with_long": HarvestRule(
            threshold=THRESHOLD, include_long=True, rebuy_gap=gap, rebuy_date=d1
        ),
    }
    return main, diag


def saved_weights(trial: str) -> pd.DataFrame:
    """トライの本命の保存済みウェイト。

    Args:
        trial (str): トライ ID（例 ``"t014"``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Raises:
        FileNotFoundError: ``weights.pkl`` が無いとき。

    Examples:
        >>> saved_weights("t014").shape[0] > 100  # doctest: +SKIP
        True
    """
    hits = sorted(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl"))
    if not hits:
        raise FileNotFoundError(trial)
    return pd.read_pickle(hits[0])


def harvest_impact(ev: Evaluation, aum_usd: float = config.AUM_USD) -> pd.Series:
    """損出しの売買（t の売りと d1 の買い戻し）のマーケットインパクトを、スコア月ごとに純資産比で試算する。

    平方根則（:func:`auto_research.common.evaluate.impact_series` と同じ σ・ADV・上限）。銘柄 ``i`` の
    片道の売買額は ``T_i = 損出しの時価 / 純資産 × AUM``、率は ``σ_i·√(T_i / ADV_i)``（上限 ``IMPACT_CAP``）。
    売りは t の価格、買い戻しは d1 の価格で、それぞれ払う。

    Args:
        ev (Evaluation): 損出しを入れた評価（``sims["current"]`` を使う）。
        aum_usd (float): 運用資産（USD）。

    Returns:
        pd.Series: スコア月 → インパクト（純資産比）。

    Examples:
        >>> harvest_impact(ev, 50e6).mean() * 1200  # doctest: +SKIP
    """
    sim = ev.sims["current"]
    idx = ev.monthly.index
    trades = sim.trades[sim.trades["harvest"]]
    if trades.empty:
        return pd.Series(0.0, index=idx)
    value = sim.monthly["value"]
    liq = liquidity()
    fx = data.fx()
    total = pd.Series(0.0, index=idx)
    for _, leg in trades.groupby("side"):
        leg = leg.assign(frac=leg["qty"] * leg["price"] / leg["date"].map(value))
        frac = leg.pivot_table(
            index="date", columns="code", values="frac", aggfunc="sum"
        )
        adv = liq["adv"].reindex(index=frac.index, columns=frac.columns)
        sig = liq["sigma"].reindex(index=frac.index, columns=frac.columns)
        sig = sig.apply(lambda row: row.fillna(row.median()), axis=1)
        fxr = fx.reindex(frac.index).ffill().to_numpy()[:, None]
        t = frac.fillna(0.0).to_numpy()
        adv_usd = adv.to_numpy() / fxr
        with np.errstate(all="ignore"):
            part = np.where(adv_usd > 0, t * aum_usd / adv_usd, np.inf)
            rate = np.minimum(config.IMPACT_CAP, sig.to_numpy() * np.sqrt(part))
        rate = np.where(t > 0, np.nan_to_num(rate, nan=config.IMPACT_CAP), 0.0)
        cost = pd.Series((t * rate).sum(axis=1), index=frac.index)
        total = total.add(cost.reindex(idx).fillna(0.0), fill_value=0.0)
    return total


def break_even_aum(ev: Evaluation, diff: float) -> float:
    """損出しの得（t014 との差、%/年）が、損出しの売買のインパクトと釣り合う運用額（USD）。

    インパクトは運用額について単調に増えるので、対数の上で二分探索する（100 万〜100 億ドル）。

    Args:
        ev (Evaluation): 損出しを入れた評価。
        diff (float): t014 との差（切り捨てた台帳、%/年）。

    Returns:
        float: 損益分岐の運用額（USD）。差が 0 以下なら 0、100 億ドルでも上回るなら ``inf``。

    Examples:
        >>> break_even_aum(ev, 0.3) / 1e6  # doctest: +SKIP
    """

    def net(aum: float) -> float:
        imp = harvest_impact(ev, aum).loc[config.EVAL_START : config.DEV_END]
        return diff - float(imp.mean() * 1200)

    lo, hi = np.log(1e6), np.log(1e10)
    if diff <= 0 or net(np.exp(lo)) <= 0:
        return 0.0
    if net(np.exp(hi)) > 0:
        return float("inf")
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if net(np.exp(mid)) > 0:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


def yearly_stats(ev: Evaluation, base: pd.DataFrame) -> pd.DataFrame:
    """暦年ごとの損出しの量と、税の負担・税後超過の差（切り捨てた台帳、%）。

    Args:
        ev (Evaluation): 損出しを入れた評価。
        base (pd.DataFrame): 親の月次系列（保存済み）。

    Returns:
        pd.DataFrame: 暦年 × （損出しの回転、1 日のずれのコスト、税の負担の差、税後超過の差）。

    Examples:
        >>> yearly_stats(ev, trial_monthly("t014"))  # doctest: +SKIP
    """
    m = ev.monthly.loc[config.EVAL_START : config.DEV_END]
    b = base.reindex(m.index)
    year = m.index.year
    sim = ev.sims["reset"].monthly.reindex(m.index)
    return pd.DataFrame(
        {
            "harvest_turnover": m["harvest_turnover"].groupby(year).sum(),
            "gap_cost": (sim["harvest_gap"] / sim["value"]).groupby(year).sum() * 100,
            "tax_drag_rs_diff": (m["tax_drag_rs"] - b["tax_drag_rs"])
            .groupby(year)
            .sum()
            * 100,
            "at_excess_rs_diff": (m["at_excess_rs"] - b["at_excess_rs"])
            .groupby(year)
            .sum()
            * 100,
        }
    )


def realized_mix(ev: Evaluation) -> dict[str, float]:
    """切り捨てた台帳の開発期間で、実現した益と損の内訳（初期資産比の合計）。

    Args:
        ev (Evaluation): 評価。

    Returns:
        dict[str, float]: 短期の益・短期の損・長期の益・長期の損の合計と、益のうち短期の割合（``short_ratio``）。

    Examples:
        >>> realized_mix(ev)["short_ratio"]  # doctest: +SKIP
    """
    r = ev.sims["reset"].realized
    r = r[(r["date"] >= config.EVAL_START) & (r["date"] <= config.DEV_END)]
    out = {}
    for cls in ("S", "L"):
        g = r.loc[r["class"] == cls, "gain"]
        out[f"gain_{cls}"] = float(g[g > 0].sum())
        out[f"loss_{cls}"] = float(g[g < 0].sum())
    pos = out["gain_S"] + out["gain_L"]
    out["short_ratio"] = out["gain_S"] / pos if pos > 0 else float("nan")
    return out


def main() -> None:
    """t014 と 9 つのスコアに損出しを当てて比べ、採否を決め、t014 × 損出しを記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    w_main = saved_weights(PARENT)
    rule, diagnostics = rules()

    # 1. スコアに依らないかの確認（9 スコア）
    panel_w = {k: saved_weights(k) for k in PANEL}
    panel_ev = evaluate_many(
        {f"{k}_harvest": w for k, w in panel_w.items()}, n_jobs=4, harvest=rule
    )
    rows = {}
    for k in PANEL:
        ev = panel_ev[f"{k}_harvest"]
        base = trial_monthly(k)
        rs = compare_monthly(ev.monthly, base, "at_excess_rs")
        old = compare_monthly(ev.monthly, base)
        rows[k] = {
            "base_rs": float(
                base["at_excess_rs"].loc[config.EVAL_START : config.DEV_END].mean()
                * 1200
            ),
            "harvest_rs": ev.metrics["dev_at_excess_rs"],
            "diff_rs": rs["dev_diff_parent_rs"],
            "diff_rs_t": rs["dev_diff_parent_rs_t"],
            "wins_rs": rs["dev_sub_wins_rs"],
            "diff_old": old["dev_diff_parent"],
            "harvest_turnover": ev.metrics.get("dev_harvest_turnover", np.nan),
        }
    check = pd.DataFrame(rows).T
    check.round(4).to_csv(OUT / "robustness.csv")
    print(check.round(2).to_string())
    wins = int((check["diff_rs"] > 0).sum())
    mean_diff = float(check["diff_rs"].mean())
    panel_ok = wins >= MIN_WINS and mean_diff > 0

    # 2. 診断の変種（t014）
    diag = evaluate_many(
        {f"t014_{k}": w_main for k in diagnostics},
        n_jobs=4,
        harvest={f"t014_{k}": r for k, r in diagnostics.items()},
    )

    # 3. 本命（t014 × 損出し）。インパクトと暦年の内訳
    ev_main = evaluate(w_main, NAME, harvest=rule)
    base = trial_monthly(PARENT)
    diffs = {
        **compare_monthly(ev_main.monthly, base),
        **compare_monthly(ev_main.monthly, base, "at_excess_rs"),
    }
    impacts = {}
    for aum in AUMS:
        imp = harvest_impact(ev_main, aum).loc[config.EVAL_START : config.DEV_END]
        ann = float(imp.mean() * 1200)
        impacts[f"{aum / 1e6:.0f}m"] = {
            "harvest_impact": ann,
            "diff_rs_net_of_harvest_impact": diffs["dev_diff_parent_rs"] - ann,
        }
    impact_table = pd.DataFrame(impacts).T
    impact_table.round(4).to_csv(OUT / "harvest_impact.csv")
    print(impact_table.round(3).to_string())
    be = break_even_aum(ev_main, diffs["dev_diff_parent_rs"])
    yearly = yearly_stats(ev_main, base)
    yearly.round(3).to_csv(OUT / "yearly.csv")
    print(yearly.round(2).to_string())
    ev_base = evaluate(w_main, "t014_no_harvest", check=False)
    mix = pd.DataFrame({"t014": realized_mix(ev_base), "t024": realized_mix(ev_main)})
    mix.round(4).to_csv(OUT / "realized_mix.csv")
    print(mix.round(3).to_string())
    m_dev = ev_main.sims["reset"].monthly.loc[config.EVAL_START : config.DEV_END]
    extra = {
        "gap_cost": float((m_dev["harvest_gap"] / m_dev["value"]).mean() * 1200),
        "harvest_cost": float((m_dev["harvest_cost"] / m_dev["value"]).mean() * 1200),
        "break_even_aum_musd": be / 1e6,
    }
    (OUT / "extra.json").write_text(json.dumps(extra, indent=1))
    print(extra)

    parent_liq = float(
        pd.read_csv(config.RESULTS_CSV, dtype={"trial": str})
        .set_index("trial")
        .loc[PARENT, "dev_at_excess_rs_liq"]
    )
    liq_diff = ev_main.metrics["dev_at_excess_rs_liq"] - parent_liq
    net_guard = impacts[f"{GUARD_AUM / 1e6:.0f}m"]["diff_rs_net_of_harvest_impact"]
    parent_ok = (
        diffs["dev_diff_parent_rs"] > 0
        and diffs["dev_diff_parent_rs_t"] >= 1
        and diffs["dev_sub_wins_rs"] >= 2
    )
    liq_ok = liq_diff >= 0
    impact_ok = net_guard >= 0
    adopted = parent_ok and panel_ok and liq_ok and impact_ok
    decision = (
        f"(1) parent: diff_rs={diffs['dev_diff_parent_rs']:.4f} "
        f"t={diffs['dev_diff_parent_rs_t']:.3f} wins={diffs['dev_sub_wins_rs']:.0f} ok={parent_ok}\n"
        f"(2) panel: wins={wins}/{len(check)} mean_diff_rs={mean_diff:.4f} ok={panel_ok}\n"
        f"(3) liquidation-adjusted: diff={liq_diff:.4f} ok={liq_ok}\n"
        f"(4) impact at ${GUARD_AUM / 1e6:.0f}M: diff_net={net_guard:.4f} ok={impact_ok}\n"
        f"break-even AUM: {be / 1e6:.1f} MUSD\n"
        f"legacy diff: {diffs['dev_diff_parent']:.4f} (t={diffs['dev_diff_parent_t']:.3f})\n"
        f"adopted={adopted}\n"
    )
    (OUT / "decision.txt").write_text(decision)
    print(decision)
    table = metrics_frame({**diag, "main": ev_main}, KEYS)
    print(table.round(2).to_string())
    t014 = importlib.import_module("auto_research.t014_linear_tree_blend.run").scores()[
        "main"
    ]
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + ("（採用）" if adopted else "（不採用）"),
        w_main,
        OUT,
        variants=diag,
        score=t014,
        harvest=rule,
    )


if __name__ == "__main__":
    main()
