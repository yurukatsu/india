"""t028: 四半期ごとに学び直し、直近 4 世代の予測を平均する（6 つの学習スコアでの判定）。

t014 の片道の回転率は 1 月が 0.206 で、ふつうの月（0.055 前後）の 3〜4 倍ある。12 月 → 1 月のスコアの順位相関は
0.72 で、ほかの月（0.90〜0.95）より低い。年に 1 回モデルを丸ごと入れ替えるので、新しいモデルの推定のぶれが
そのまま 1 月の売買になっている。ここでは学び直しの暦だけを変える。

- **学び直し**: 四半期末 t_v（2007-03-31〜2021-09-30 の 59 回）ごとに、リッジ（``ml._ridge_predict``）と
  LightGBM（``ml.PARAMS``、乱数種 0・1・2）を、形成月 2004-01〜t_v − 3 か月で学習し直す。各世代は
  (t_v, t_v + 12 か月] を予測する（:mod:`.vintage`）。
- **平均**: スコア月 m は、t_v が [m − 12, m − 1]（月）に入る 4 世代の、月ごとのパーセンタイルの平均。
  モデルの平均の古さは 6.5 か月で、年 1 回の学び直しと同じ。
- **合成・組み方**: リッジと LightGBM のパーセンタイルの等ウェイト合成、上位 10% で買い 30% 未満で売る、
  継続保有はドリフト（t014 と同じ）。
- **パネル**: t014、t016〜t019、t021（t021 は揃えたリッジの 4 世代平均 + t014 の LightGBM の 4 世代平均）。
  各スコアの比べる相手は、そのスコアの保存済みの本命。

**採用の条件（結果を見る前に決めた。族 (b)）**: 6 つの差（切り捨てた台帳の税後超過）の平均の月次系列 D について、
(1) 平均 > 0、(2) Newey–West t ≥ 1、(3) サブ期間 2 つ以上で正、(4) 6 つのうち 5 つ以上で差が正、
(5) 清算後の差の平均 ≥ 0。リッジを 6 つ先に作り、LightGBM は t014, t021, t019, t016, t018, t017 の順に作って、
差が負のスコアが 2 つになった時点で打ち切る（不採用）。

**診断（t014 だけ、判定に使わない）**: (1) 四半期ごと・平均しない、(2) 年 1 回・直近 2 世代の平均、
(3) リッジだけ 4 世代平均（LightGBM は t014 のまま）。

確認（``guards.py``）がすべて通っていないと動かない。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- python -m auto_research.t028_vintage_average.run``
（LightGBM を最大 885 回学習する。2 時間ほど）
"""

from __future__ import annotations

import json
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, ml
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    evaluate_many,
    finish_trial,
    metrics_frame,
    trial_monthly,
    window_metrics,
)
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t028_vintage_average.report import (
    by_group,
    dev_slice,
    early_stop,
    mechanism_check,
    pooled_decision,
    rank_autocorr,
    sub_means,
    top_overlap,
    turnover_by_month,
)
from auto_research.t028_vintage_average.vintage import (
    FIRST_ANNUAL,
    LGBM_SOURCE,
    N_VINTAGES,
    ORIGINAL,
    SPECS,
    STEP_MONTHS,
    H,
    SpecData,
    average_vintages,
    blend,
    cache_key,
    leak_check,
    original_score,
    source_tag,
    vintage_pct,
)

TRIAL = "t028"
NAME = "vintage_average"
PARENT = "t014"
SUMMARY = (
    "6 つの学習スコア（t014・t016〜t019・t021）のリッジと LightGBM を四半期ごとに学び直し、直近 4 世代の予測の"
    "パーセンタイルを平均する（学び直しの暦だけを変える。6 つのスコアの差の平均で判定し、記録は t014 のスコア）"
)
OUT = Path(__file__).resolve().parent / "output"
LOG_DIR = OUT / "logs"
#: 表に出す指標
KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
    "dev_tax_drag_rs",
    "dev_at_excess_rs_liq",
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_tax_drag",
    "dev_pretax_excess",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_n_hold",
    "dev_ex_vs_ew",
]


def require_guards() -> dict[str, object]:
    """確認がすべて通っていて、今の ``vintage.py`` で回したものであることを確かめる。

    Returns:
        dict[str, object]: ``output/guards.json`` の中身。

    Raises:
        SystemExit: 確認が無い、通っていない、または ``vintage.py`` が変わっているとき。
    """
    path = OUT / "guards.json"
    if not path.exists():
        raise SystemExit("先に guards.py を回すこと")
    g = json.loads(path.read_text())
    if not g.get("all_passed"):
        raise SystemExit(f"確認が通っていない: {g.get('passed')}")
    if g.get("source_tag") != source_tag() or g.get("code_hash") != ml.code_hash():
        raise SystemExit(
            "確認の後に vintage.py か共通のコードが変わった。確認を回し直すこと"
        )
    return g


def spec_scores(ridge_pct: pd.Series, lgbm_pct: pd.Series) -> dict[str, pd.DataFrame]:
    """世代ごとのパーセンタイルから、4 世代平均のリッジ・LightGBM と、その合成を作る。

    Args:
        ridge_pct (pd.Series): リッジの（世代, 月, 銘柄）→ パーセンタイル。
        lgbm_pct (pd.Series): LightGBM の（世代, 月, 銘柄）→ パーセンタイル。

    Returns:
        dict[str, pd.DataFrame]: ``main``（合成）・``ridge``・``lgbm``。

    Raises:
        ValueError: 4 世代そろわないスコア月があるとき。

    Examples:
        >>> sc = spec_scores(ridge_pct, lgbm_pct)  # doctest: +SKIP
    """
    ridge, n_r = average_vintages(ridge_pct, N_VINTAGES, STEP_MONTHS)
    lgbm, n_l = average_vintages(lgbm_pct, N_VINTAGES, STEP_MONTHS)
    if (n_r != N_VINTAGES).any() or (n_l != N_VINTAGES).any():
        raise ValueError("4 世代そろわないスコア月がある")
    return {"main": blend(ridge, lgbm), "ridge": ridge, "lgbm": lgbm}


def portfolio(score: pd.DataFrame) -> pd.DataFrame:
    """t014 と同じ組み方（上位 10% で買い 30% 未満で売る、継続保有はドリフト）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。
    """
    return hysteresis_portfolio(score, enter=0.9, exit=0.7, rebalance="drift")


def compare(ev: Evaluation, spec: str) -> tuple[dict[str, float], pd.Series, pd.Series]:
    """評価を、そのスコアの保存済みの本命と比べる（切り捨てた台帳と従来の台帳）。

    Args:
        ev (Evaluation): t028 の版の評価。
        spec (str): 比べる相手のスコア（保存済みの ``monthly.csv``）。

    Returns:
        tuple[dict[str, float], pd.Series, pd.Series]: 指標の行（相手の値は ``*_base``）、開発期間の月次の差
        （切り捨てた台帳）、同じく従来の台帳の差。
    """
    base = trial_monthly(spec)
    rs = compare_monthly(ev.monthly, base, "at_excess_rs")
    old = compare_monthly(ev.monthly, base)
    bm = window_metrics(base, config.EVAL_START, config.DEV_END)
    em = ev.metrics
    d_rs = dev_slice(
        ev.monthly["at_excess_rs"] - base["at_excess_rs"].reindex(ev.monthly.index)
    ).dropna()
    d_old = dev_slice(
        ev.monthly["at_excess"] - base["at_excess"].reindex(ev.monthly.index)
    ).dropna()
    row: dict[str, float] = {
        "rs_base": bm["at_excess_rs"],
        "rs": em["dev_at_excess_rs"],
        "diff_rs": rs["dev_diff_parent_rs"],
        "diff_rs_t": rs["dev_diff_parent_rs_t"],
        "wins_rs": rs["dev_sub_wins_rs"],
        "rs_liq_base": bm["at_excess_rs_liq"],
        "rs_liq": em["dev_at_excess_rs_liq"],
        "diff_rs_liq": em["dev_at_excess_rs_liq"] - bm["at_excess_rs_liq"],
        "legacy_base": bm["at_excess"],
        "legacy": em["dev_at_excess"],
        "diff_legacy": old["dev_diff_parent"],
        "diff_legacy_t": old["dev_diff_parent_t"],
        "wins_legacy": old["dev_sub_wins"],
        "tax_rs_base": bm["tax_drag_rs"],
        "tax_rs": em["dev_tax_drag_rs"],
        "turnover_base": bm["turnover"],
        "turnover": em["dev_turnover"],
        "impact_base": bm["impact"],
        "impact": em["dev_impact"],
        "te_base": bm["te"],
        "te": em["dev_te"],
        "n_hold_base": bm["n_hold"],
        "n_hold": em["dev_n_hold"],
        "ex_vs_ew_base": bm["ex_vs_ew"],
        "ex_vs_ew": em["dev_ex_vs_ew"],
    }
    for label, (a, b) in config.SUB_PERIODS.items():
        sub = window_metrics(base, pd.Timestamp(a), pd.Timestamp(b))
        row[f"rs_{label}_base"] = sub["at_excess_rs"]
        row[f"rs_{label}"] = em[f"dev_at_excess_rs_{label}"]
    for label, v in sub_means(d_rs).items():
        row[f"diff_rs_{label}"] = v
    return row, d_rs, d_old


def check_logs(pct: pd.Series, key: str, window: int) -> dict[str, bool]:
    """本番の学習のリークの確認（予測の月と、学習の記録の最後の形成月）。

    Args:
        pct (pd.Series): 世代ごとのパーセンタイル。
        key (str): キャッシュの名前（記録の CSV の名前）。
        window (int): 予測してよい窓（月）。

    Returns:
        dict[str, bool]: 確認の名前 → 満たすか（記録が無ければ ``log_found`` が False）。
    """
    path = LOG_DIR / f"{key}.csv"
    log = pd.read_csv(path) if path.exists() else None
    res = leak_check(pct, log, H, window)
    res["log_found"] = log is not None
    return res


def fmt(x: float, nd: int = 4) -> str:
    """数を符号つきで書く。

    Args:
        x (float): 数。
        nd (int): 小数の桁数。

    Returns:
        str: 文字列。
    """
    return f"{x:+.{nd}f}"


def main() -> None:
    """世代を学習し、6 つのスコアで判定し、診断と報告を書き、t014 のスコアの版を記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    guards = require_guards()
    t_start = time.time()
    sd = SpecData()

    # 1. リッジ: 6 つすべて
    ridge_pct: dict[str, pd.Series] = {}
    leaks: dict[str, dict[str, bool]] = {}
    for spec in SPECS:
        ridge_pct[spec] = vintage_pct(
            spec, "ridge", partial(sd.xy, spec), log_dir=LOG_DIR
        )
        key = cache_key("ridge", spec, STEP_MONTHS, N_VINTAGES)
        leaks[key] = check_logs(ridge_pct[spec], key, N_VINTAGES * STEP_MONTHS)
        print(
            f"[ridge] {spec} done ({(time.time() - t_start) / 60:.1f} min)", flush=True
        )

    # 2. LightGBM: 早期の打ち切りの順。スコアができたらすぐ評価する
    lgbm_pct: dict[str, pd.Series] = {}
    scores: dict[str, dict[str, pd.DataFrame]] = {}
    weights: dict[str, pd.DataFrame] = {}
    evals: dict[str, Evaluation] = {}
    rows: dict[str, dict[str, float]] = {}
    d_rs: dict[str, pd.Series] = {}
    d_old: dict[str, pd.Series] = {}
    stopped = False
    for spec in SPECS:
        src = LGBM_SOURCE[spec]
        if src not in lgbm_pct:
            lgbm_pct[src] = vintage_pct(
                src, "lgbm", partial(sd.xy, src), log_dir=LOG_DIR
            )
            key = cache_key("lgbm", src, STEP_MONTHS, N_VINTAGES)
            leaks[key] = check_logs(lgbm_pct[src], key, N_VINTAGES * STEP_MONTHS)
            if src not in ("t014", "t019"):
                sd.drop(src)
        scores[spec] = spec_scores(ridge_pct[spec], lgbm_pct[src])
        weights[spec] = portfolio(scores[spec]["main"])
        name = f"{spec}_vintage"
        evals[name] = evaluate_many({name: weights[spec]}, n_jobs=1)[name]
        rows[spec], d_rs[spec], d_old[spec] = compare(evals[name], spec)
        r = rows[spec]
        print(
            f"[eval] {spec}: rs {r['rs']:.2f} vs {r['rs_base']:.2f} "
            f"diff {r['diff_rs']:+.3f} (t {r['diff_rs_t']:.2f}, wins {r['wins_rs']:.0f}) "
            f"legacy diff {r['diff_legacy']:+.3f} ({(time.time() - t_start) / 60:.1f} min)",
            flush=True,
        )
        if early_stop({k: v["diff_rs"] for k, v in rows.items()}) and len(rows) < len(
            SPECS
        ):
            stopped = True
            print(f"[early stop] after {spec}: two specs negative", flush=True)
            break
    bad_leaks = {k: v for k, v in leaks.items() if not all(v.values())}
    if bad_leaks:
        raise RuntimeError(f"リークの確認が通らない: {bad_leaks}")
    del sd

    # 3. 判定（族 (b)）。従来の台帳は示すだけ
    liq = {k: v["diff_rs_liq"] for k, v in rows.items()}
    dec = pooled_decision(d_rs, liq)
    D_old = pd.DataFrame(d_old).mean(axis=1)
    legacy = {
        "mean": float(D_old.mean() * 1200),
        "t": float(newey_west_t(D_old, config.NW_LAGS)),
        "sub": sub_means(D_old),
    }
    panel = pd.DataFrame(rows).T
    panel.round(4).to_csv(OUT / "panel.csv")
    print(panel.round(3).to_string(), flush=True)
    pooled = pd.DataFrame({f"d_rs_{k}": v for k, v in d_rs.items()})
    pooled["D_rs"] = pd.DataFrame(d_rs).mean(axis=1)
    pooled["D_legacy"] = D_old
    pooled.to_csv(OUT / "pooled_D.csv", float_format="%.6g")

    # 4. 診断（t014 だけ）
    sd2 = SpecData()
    annual = {
        learner: vintage_pct(
            "t014",
            learner,
            partial(sd2.xy, "t014"),
            step_months=12,
            n_vintages=1,
            first=FIRST_ANNUAL,
            extend=12,
            log_dir=LOG_DIR,
        )
        for learner in ("ridge", "lgbm")
    }
    del sd2
    t014_ridge_orig = original_score(ORIGINAL["t014"][0])
    t014_lgbm_orig = original_score(ORIGINAL["t014"][1])
    q1_r, _ = average_vintages(ridge_pct["t014"], 1, STEP_MONTHS)
    q1_l, _ = average_vintages(lgbm_pct["t014"], 1, STEP_MONTHS)
    a2_r, n_a2 = average_vintages(annual["ridge"], 2, 12)
    a2_l, _ = average_vintages(annual["lgbm"], 2, 12)
    diag_scores = {
        "t014_q_k1": blend(q1_r, q1_l),
        "t014_a_k2": blend(a2_r, a2_l),
        "t014_ridge_k4": blend(scores["t014"]["ridge"], t014_lgbm_orig),
    }
    diag_ev = evaluate_many({k: portfolio(s) for k, s in diag_scores.items()}, n_jobs=3)
    diag_rows = {k: compare(ev, "t014")[0] for k, ev in diag_ev.items()}
    diag = pd.DataFrame(diag_rows).T
    diag.round(4).to_csv(OUT / "diagnostics.csv")
    print(diag.round(3).to_string(), flush=True)
    n_a2.rename("n_vintages").to_csv(OUT / "annual_k2_vintages_per_month.csv")

    # 5. 報告: 暦月ごとの回転率、順位相関、上位 10% の重なり
    turn = {"t014 (saved)": turnover_by_month(trial_monthly("t014"))}
    turn["t014_vintage"] = turnover_by_month(evals["t014_vintage"].monthly)
    for k, ev in diag_ev.items():
        turn[k] = turnover_by_month(ev.monthly)
    for spec in rows:
        if spec == "t014":
            continue
        turn[f"{spec} (saved)"] = turnover_by_month(trial_monthly(spec))
        turn[f"{spec}_vintage"] = turnover_by_month(evals[f"{spec}_vintage"].monthly)
    turn_df = pd.DataFrame(turn).T
    turn_df.round(4).to_csv(OUT / "turnover_by_month.csv")
    print(turn_df.round(3).to_string(), flush=True)
    mech = mechanism_check(turn["t014 (saved)"], turn["t014_vintage"])
    score_sets = {
        "t014_main": blend(t014_ridge_orig, t014_lgbm_orig),
        "t014_ridge": t014_ridge_orig,
        "t014_lgbm": t014_lgbm_orig,
        "t028_main": scores["t014"]["main"],
        "t028_ridge": scores["t014"]["ridge"],
        "t028_lgbm": scores["t014"]["lgbm"],
        **{f"{k}_main": s for k, s in diag_scores.items()},
    }
    ac = pd.DataFrame({k: by_group(rank_autocorr(s)) for k, s in score_sets.items()}).T
    ac.round(4).to_csv(OUT / "rank_autocorr.csv")
    ov = pd.DataFrame({k: by_group(top_overlap(s)) for k, s in score_sets.items()}).T
    ov.round(4).to_csv(OUT / "top_decile_overlap.csv")
    print(ac.round(3).to_string(), flush=True)
    print(ov.round(3).to_string(), flush=True)

    # 6. decision.txt
    sub = dec["sub"]
    lines = [
        "t028 decision: pooled 6-spec ML panel (family (b)), main metric at_excess_rs",
        f"specs evaluated (order): {', '.join(rows)}"
        + (" -- EARLY STOP (two specs negative)" if stopped else ""),
        f"(1) mean(D) = {fmt(dec['mean'])} %/yr > 0: {dec['c1']}",
        f"(2) NW t(D, 6 lags) = {dec['t']:.3f} >= 1: {dec['c2']}",
        (
            "(3) sub-periods with D > 0 = "
            f"{dec['wins']}/3 (2009-13 {fmt(sub['2009_13'])}, "
            f"2014-17 {fmt(sub['2014_17'])}, "
            f"2018-21 {fmt(sub['2018_21'])}) >= 2: {dec['c3']}"
        ),
        f"(4) specs with positive mean diff = {dec['n_positive']}/{len(SPECS)} ("
        + ", ".join(f"{k} {fmt(v)}" for k, v in dec["per_spec"].items())
        + f") >= 5: {dec['c4']}",
        f"(5) pooled liquidation-adjusted rs diff = {fmt(dec['liq'])} >= 0: {dec['c5']}"
        + ("" if dec["complete"] else " (incomplete panel)"),
        "guards: "
        + ", ".join(f"{k}={v}" for k, v in guards["passed"].items())
        + f"; runtime leak checks ({len(leaks)} caches) ok=True",
        "reported, not decisive:",
        (
            f"  t014 own diff (single parent): diff_rs={fmt(rows['t014']['diff_rs'])} "
            f"t={rows['t014']['diff_rs_t']:.3f} wins={rows['t014']['wins_rs']:.0f}"
        ),
        f"  legacy pooled D: mean={fmt(legacy['mean'])} t={legacy['t']:.3f} ("
        + ", ".join(f"{k} {fmt(v)}" for k, v in legacy["sub"].items())
        + ")",
        "  legacy per spec: "
        + ", ".join(f"{k} {fmt(v['diff_legacy'])}" for k, v in rows.items()),
        (
            f"  mechanism (t014): Jan turnover {mech['jan_base']:.4f} -> "
            f"{mech['jan_new']:.4f} "
            f"(drop {mech['jan_drop']:.1%}, >= 30%: {mech['jan_ok']}); "
            f"Apr/Jul/Oct change sum {fmt(mech['delta_apr_jul_oct_sum'])}, "
            f"Jan+Apr+Jul+Oct change sum {fmt(mech['delta_switch_sum'])} "
            f"(not absorbed: {mech['not_absorbed']}); ok={mech['ok']}"
        ),
        f"adopted={dec['adopted']}",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "decision.txt").write_text(text)
    print(text, flush=True)
    (OUT / "decision.json").write_text(
        json.dumps(
            {
                "decision": dec,
                "legacy": legacy,
                "mechanism": mech,
                "stopped": stopped,
                "leaks": leaks,
                "minutes": round((time.time() - t_start) / 60, 1),
            },
            indent=1,
            default=str,
        )
    )

    # 7. 記録（t014 のスコアの版）。採用なら t030 がこのスコアを使う
    scores["t014"]["main"].to_pickle(OUT / "score_main.pkl")
    variants = {k: v for k, v in evals.items() if k != "t014_vintage"}
    variants.update(diag_ev)
    table = metrics_frame({**evals, **diag_ev}, KEYS)
    print(table.round(2).to_string(), flush=True)
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + ("（採用）" if dec["adopted"] else "（不採用）"),
        weights["t014"],
        OUT,
        variants=variants,
        score=scores["t014"]["main"],
    )
    print(f"t028 done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
