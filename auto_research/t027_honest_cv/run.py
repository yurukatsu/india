"""t027: 学習の複雑さを、前後 3 か月を空けた年単位の交差検証で毎年選び直す（6 つの学習スコアで判定）。

変えるのは、リッジの正則化の強さ α と LightGBM の木の本数の選び方だけ（:mod:`.honest`）。特徴量・目的変数・学習の窓・
合成・組み方は各スコアのまま。第 3 ラウンドの 6 つの学習スコア（t014、t021、t019、t016、t018、t017、この順）に同じ
変更を当て、そのスコアの保存済みの本命との、月次の税後超過（切り捨てた台帳、``at_excess_rs``）の差で判定する
（族 (b)、README の採用の条件）。差の平均が負のスコアが 2 つになった時点で打ち切る。

流れ:

1. 確認（``guards.py``）が通っていることを確かめる（``output/guards.json``、コードのハッシュも一致すること）。
2. 6 つのスコアのリッジの交差検証版を作る（速い）。
3. 順に LightGBM の交差検証版を作り（t021 は t014 のもの）、元の設定の再現（G6）を確かめてから、合成・組み・評価する。
4. 6 スコアでの判定を ``output/decision.txt`` に書く。
5. 診断（t014 だけ）: (a) リッジだけ、(b) LightGBM だけ、(c) 上位 10% の基準。
6. 報告の表を書き、t014 の交差検証版を ``finish_trial`` で記録する。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- python -m auto_research.t027_honest_cv.run``
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, ml
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    evaluate,
    evaluate_many,
    finish_trial,
    ls_reference,
    trial_monthly,
    window_metrics,
)
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t027_honest_cv import honest, specs
from auto_research.t027_honest_cv.guards import GUARDS_JSON, compare_frames

TRIAL: str = "t027"
NAME: str = "honest_cv"
PARENT: str = "t014"
OUT: Path = Path(__file__).resolve().parent / "output"
#: 打ち切る負のスコアの数
STOP_AT: int = 2
#: 採用に必要な正のスコアの数
MIN_POSITIVE: int = 5
#: 表に出す指標
KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_pretax_excess",
    "dev_tax_drag_rs",
    "dev_tax_drag",
    "dev_at_excess_rs_liq",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_ir_at",
    "dev_n_hold",
    "dev_ex_vs_ew",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
]


def require_guards() -> dict:
    """確認が通っていて、いまのコード・X / y と同じものに対する結果かを確かめる。

    Returns:
        dict: ``guards.json`` の中身。

    Raises:
        RuntimeError: 確認が無い、通っていない、またはコードや X / y が変わっているとき。

    Examples:
        >>> require_guards()["passed"]  # doctest: +SKIP
        True
    """
    if not GUARDS_JSON.exists():
        raise RuntimeError("先に guards.py を回すこと")
    rep = json.loads(GUARDS_JSON.read_text())
    if not rep.get("passed"):
        raise RuntimeError("確認が通っていない（guards.json）")
    now = {
        "code_tag": honest.code_tag(),
        "ml_hash": ml.code_hash(),
        "seal": specs.seal_tag(),
    }
    for k, v in now.items():
        if rep.get(k) != v:
            raise RuntimeError(f"確認の後に {k} が変わった（{rep.get(k)} → {v}）")
    for spec in specs.SPEC_ORDER:
        if rep["xy_files"].get(spec) != specs.xy_path(spec).name:
            raise RuntimeError(f"{spec} の X / y が確認のときと違う")
    return rep


def honest_key(learner: str, spec: str) -> str:
    """交差検証版の学習スコアの ``ml.cached`` の名前（トライ ID と :func:`honest.code_tag` を入れる）。

    Args:
        learner (str): ``"ridge"`` か ``"lgbm"``。
        spec (str): スコアのトライ ID。

    Returns:
        str: ``t027_honest_{learner}_{spec}_h3_{code_tag}``。

    Examples:
        >>> honest_key("ridge", "t014").startswith("t027_honest_ridge_t014_h3_")
        True
    """
    return f"{TRIAL}_honest_{learner}_{spec}_h3_{honest.code_tag()}"


def result_path(key: str) -> Path:
    """交差検証の詳しい結果（記録・ブロックの外の予測・最終モデルの予測）の保存先（git 管理外）。

    Args:
        key (str): :func:`honest_key`。

    Returns:
        Path: ``cache/{key}_{sealed}_{ml のハッシュ}.pkl``。

    Examples:
        >>> result_path("x").parent.name
        'cache'
    """
    return specs.CACHE / f"{key}_{specs.seal_tag()}_{ml.code_hash()}.pkl"


def honest_result(learner: str, spec: str) -> honest.HonestResult:
    """交差検証版の学習スコアを作るか、キャッシュから読む。

    スコアは ``ml.cached`` に、詳しい結果はこのフォルダの ``cache/`` に保存する。読み出した詳しい結果のスコアが
    ``ml.cached`` のスコアと一致することを確かめる。

    Args:
        learner (str): ``"ridge"`` か ``"lgbm"``。
        spec (str): スコアのトライ ID。

    Returns:
        honest.HonestResult: 交差検証の結果。

    Raises:
        RuntimeError: 詳しい結果が無い、またはスコアが一致しないとき。

    Examples:
        >>> res = honest_result("ridge", "t014")  # doctest: +SKIP
    """
    key = honest_key(learner, spec)
    path = result_path(key)

    def build() -> pd.DataFrame:
        X, y = specs.load_xy(spec)
        print(f"--- {learner} {spec}: X {X.shape}", flush=True)
        res = honest.honest_walkforward(X, y, 3, learner)
        specs.CACHE.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(res, path)
        return res.score

    score = ml.cached(key, build)
    if not path.exists():
        raise RuntimeError(f"{path.name} が無い（ml のキャッシュだけがある）")
    res = pd.read_pickle(path)
    if not compare_frames(res.score, score)["identical"]:
        raise RuntimeError(f"{key}: 詳しい結果のスコアが ml のキャッシュと違う")
    return res


def check_g6(spec: str, res: honest.HonestResult) -> dict:
    """G6: LightGBM の最終モデルの 400 本目までの予測が、元のキャッシュの LightGBM と完全に一致するか。

    Args:
        spec (str): LightGBM を学習したスコアのトライ ID。
        res (honest.HonestResult): LightGBM の交差検証の結果。

    Returns:
        dict: :func:`guards.compare_frames` の結果。

    Raises:
        RuntimeError: 一致しないとき（評価の前に止める）。

    Examples:
        >>> check_g6("t014", res)["identical"]  # doctest: +SKIP
        True
    """
    full = {year: honest.ORIG_ROUNDS for year in res.choice}
    sc = honest.assemble(res.test, full, "lgbm", res.grid)
    out = compare_frames(sc, specs.original_score(specs.LGBM_KEYS[spec]))
    print(f"G6 {spec}: {out}", flush=True)
    if not out["identical"]:
        raise RuntimeError(f"G6 {spec}: 400 本の最終モデルが元の LightGBM を再現しない")
    return out


def light(ev: Evaluation) -> Evaluation:
    """税台帳とウェイトを落とした評価（メモリの節約）。

    Args:
        ev (Evaluation): 評価。

    Returns:
        Evaluation: ``metrics`` と ``monthly`` だけの評価。

    Examples:
        >>> light(ev).sims  # doctest: +SKIP
        {}
    """
    return Evaluation(
        name=ev.name,
        metrics=ev.metrics,
        monthly=ev.monthly,
        sims={},
        weights=pd.DataFrame(),
    )


def monthly_metrics(m: pd.DataFrame) -> dict[str, float]:
    """月次系列から、:func:`evaluate` と同じ開発期間とサブ期間の指標を作る（保存済みの ``monthly.csv`` 用）。

    Args:
        m (pd.DataFrame): スコア月 × 系列。

    Returns:
        dict[str, float]: ``dev_*`` の指標。

    Examples:
        >>> monthly_metrics(trial_monthly("t014"))["dev_at_excess_rs"]  # doctest: +SKIP
        6.4383
    """
    out = {
        f"dev_{k}": v
        for k, v in window_metrics(m, config.EVAL_START, config.DEV_END).items()
    }
    for label, (a, b) in config.SUB_PERIODS.items():
        sub = window_metrics(m, pd.Timestamp(a), pd.Timestamp(b))
        out[f"dev_at_excess_{label}"] = sub.get("at_excess", np.nan)
        out[f"dev_at_excess_rs_{label}"] = sub.get("at_excess_rs", np.nan)
    return out


def paired(m: pd.DataFrame, base: pd.DataFrame, col: str) -> pd.Series:
    """同じ月どうしの差（``m − base``、開発期間）。

    Args:
        m (pd.DataFrame): 新しい戦略の月次系列。
        base (pd.DataFrame): 比べる相手の月次系列。
        col (str): 列（``at_excess_rs`` か ``at_excess``）。

    Returns:
        pd.Series: スコア月 → 差（小数）。

    Examples:
        >>> paired(ev.monthly, trial_monthly("t014"), "at_excess_rs").mean()  # doctest: +SKIP
    """
    d = (m[col] - base[col].reindex(m.index)).loc[config.EVAL_START : config.DEV_END]
    return d.dropna()


def sub_means(d: pd.Series) -> dict[str, float]:
    """サブ期間ごとの差の平均（%/年）。

    Args:
        d (pd.Series): 月次の差。

    Returns:
        dict[str, float]: サブ期間の名前 → 平均 × 1200。

    Examples:
        >>> idx = pd.date_range("2009-01-31", "2021-12-31", freq=pd.offsets.MonthEnd())
        >>> {k: round(v, 6) for k, v in sub_means(pd.Series(0.001, index=idx)).items()}
        {'2009_13': 1.2, '2014_17': 1.2, '2018_21': 1.2}
    """
    return {
        label: float(d.loc[pd.Timestamp(a) : pd.Timestamp(b)].mean() * 1200)
        for label, (a, b) in config.SUB_PERIODS.items()
    }


def pooled_decision(
    honest_m: dict[str, pd.DataFrame],
    base_m: dict[str, pd.DataFrame],
    stopped_after: str | None,
) -> dict:
    """6 スコアでの判定（族 (b)）。

    ``D(t)`` = スコアごとの月次の ``at_excess_rs`` の差（交差検証版 − 保存済みの本命）の平均。

    Args:
        honest_m (dict[str, pd.DataFrame]): スコア → 交差検証版の月次系列（評価した順）。
        base_m (dict[str, pd.DataFrame]): スコア → 保存済みの本命の月次系列。
        stopped_after (str | None): 打ち切ったときの最後のスコア（打ち切らなければ ``None``）。

    Returns:
        dict: 条件ごとの値と合否、``adopted``、月次の ``D``（``D`` / ``D_legacy``）、スコアごとの差。

    Examples:
        >>> pooled_decision(hm, bm, None)["adopted"]  # doctest: +SKIP
    """
    rs = pd.DataFrame(
        {s: paired(honest_m[s], base_m[s], "at_excess_rs") for s in honest_m}
    )
    legacy = pd.DataFrame(
        {s: paired(honest_m[s], base_m[s], "at_excess") for s in honest_m}
    )
    D = rs.mean(axis=1)
    D_leg = legacy.mean(axis=1)
    per_spec = {}
    for s, frame in honest_m.items():
        mh = window_metrics(frame, config.EVAL_START, config.DEV_END)
        mb = window_metrics(base_m[s], config.EVAL_START, config.DEV_END)
        per_spec[s] = {
            "diff_rs": float(rs[s].mean() * 1200),
            "diff_rs_t": float(newey_west_t(rs[s], config.NW_LAGS)),
            "wins_rs": int(sum(v > 0 for v in sub_means(rs[s]).values())),
            "diff_legacy": float(legacy[s].mean() * 1200),
            "diff_legacy_t": float(newey_west_t(legacy[s], config.NW_LAGS)),
            "liq_diff_rs": float(mh["at_excess_rs_liq"] - mb["at_excess_rs_liq"]),
            **{f"sub_rs_{k}": v for k, v in sub_means(rs[s]).items()},
        }
    subs = sub_means(D)
    wins = int(sum(v > 0 for v in subs.values()))
    n_pos = int(sum(v["diff_rs"] > 0 for v in per_spec.values()))
    liq = float(np.mean([v["liq_diff_rs"] for v in per_spec.values()]))
    mean_d = float(D.mean() * 1200)
    t_d = float(newey_west_t(D, config.NW_LAGS))
    crit = {
        "mean_D": {"value": mean_d, "rule": "> 0", "ok": mean_d > 0},
        "nw_t_D": {"value": t_d, "rule": ">= 1", "ok": t_d >= 1},
        "sub_wins_D": {
            "value": wins,
            "subs": subs,
            "rule": ">= 2 of 3",
            "ok": wins >= 2,
        },
        "specs_positive": {
            "value": n_pos,
            "of": len(per_spec),
            "rule": f">= {MIN_POSITIVE} of 6",
            "ok": n_pos >= MIN_POSITIVE,
        },
        "liq_adjusted": {"value": liq, "rule": ">= 0", "ok": liq >= 0},
    }
    complete = len(per_spec) == len(specs.SPEC_ORDER)
    return {
        "specs": list(per_spec),
        "complete": complete,
        "stopped_after": stopped_after,
        "per_spec": per_spec,
        "criteria": crit,
        "legacy": {
            "mean_D": float(D_leg.mean() * 1200),
            "nw_t_D": float(newey_west_t(D_leg, config.NW_LAGS)),
            "subs": sub_means(D_leg),
        },
        "adopted": bool(complete and all(c["ok"] for c in crit.values())),
        "D": D,
        "D_legacy": D_leg,
    }


def decision_text(dec: dict, single: dict, rep: dict, g6: dict[str, dict]) -> str:
    """``decision.txt`` の本文（条件ごとの値と合否、確認の結果、採否）。

    Args:
        dec (dict): :func:`pooled_decision` の結果。
        single (dict): t014 だけとの差（``compare_monthly``、第 3 ラウンドの規則。判定には使わない）。
        rep (dict): ``guards.json`` の中身。
        g6 (dict[str, dict]): スコアごとの G6 の結果。

    Returns:
        str: 本文。

    Examples:
        >>> print(decision_text(dec, single, rep, g6))  # doctest: +SKIP
    """
    c = dec["criteria"]

    def ok(x: dict) -> str:
        return "ok" if x["ok"] else "FAIL"

    lines = [
        "t027 honest_cv: family (b), pooled ML panel, at_excess_rs (reset ledger)",
        f"specs evaluated ({len(dec['specs'])}/6): {', '.join(dec['specs'])}",
        "early stop: "
        + (
            f"triggered after {dec['stopped_after']} (two negative specs)"
            if dec["stopped_after"]
            else "not triggered"
        ),
        "per spec (honest - saved main):",
    ]
    for s, v in dec["per_spec"].items():
        lines.append(
            f"  {s}: diff_rs={v['diff_rs']:+.4f} t={v['diff_rs_t']:.3f} "
            f"wins={v['wins_rs']} liq_diff_rs={v['liq_diff_rs']:+.4f} | "
            f"legacy diff={v['diff_legacy']:+.4f} t={v['diff_legacy_t']:.3f}"
        )
    subs = ", ".join(f"{k}={v:+.4f}" for k, v in c["sub_wins_D"]["subs"].items())
    lines += [
        f"(1) mean(D)={c['mean_D']['value']:+.4f} %/yr (> 0): {ok(c['mean_D'])}",
        f"(2) NW t(D)={c['nw_t_D']['value']:.3f} (>= 1): {ok(c['nw_t_D'])}",
        (
            f"(3) D by sub-period: {subs}; wins={c['sub_wins_D']['value']} (>= 2): "
            f"{ok(c['sub_wins_D'])}"
        ),
        (
            f"(4) specs with positive diff: {c['specs_positive']['value']}/"
            f"{c['specs_positive']['of']} (>= {MIN_POSITIVE} of 6): "
            f"{ok(c['specs_positive'])}"
        ),
        (
            "(5) pooled liquidation-adjusted rs diff="
            f"{c['liq_adjusted']['value']:+.4f} (>= 0): {ok(c['liq_adjusted'])}"
        ),
        "guards (guards.json): "
        + ", ".join(
            f"{k}={'pass' if v['passed'] else 'FAIL'}"
            for k, v in sorted(rep["guards"].items())
        ),
        "G6 per LightGBM spec (400 trees == original cache): "
        + ", ".join(
            f"{k}={'pass' if v['identical'] else 'FAIL'}" for k, v in g6.items()
        ),
        "reported, not required:",
        (
            "  t014 single-parent rs diff="
            f"{single.get('dev_diff_parent_rs', np.nan):+.4f} "
            f"t={single.get('dev_diff_parent_rs_t', np.nan):.3f} "
            f"wins={single.get('dev_sub_wins_rs', np.nan):.0f}"
        ),
        (
            "  t014 single-parent legacy diff="
            f"{single.get('dev_diff_parent', np.nan):+.4f} "
            f"t={single.get('dev_diff_parent_t', np.nan):.3f} "
            f"wins={single.get('dev_sub_wins', np.nan):.0f}"
        ),
        f"  pooled legacy D: mean={dec['legacy']['mean_D']:+.4f} "
        f"t={dec['legacy']['nw_t_D']:.3f} subs="
        + ", ".join(f"{k}={v:+.4f}" for k, v in dec["legacy"]["subs"].items()),
        f"adopted={dec['adopted']}",
    ]
    return "\n".join(lines) + "\n"


def jan_vs_other(score: pd.DataFrame, monthly: pd.DataFrame) -> dict[str, float]:
    """1 月（学び直した直後）とそれ以外の月の、スコアの順位の自己相関と回転率（開発期間）。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        monthly (pd.DataFrame): そのスコアのポートフォリオの月次系列（``turnover`` 列）。

    Returns:
        dict[str, float]: ``autocorr_jan``・``autocorr_other``（前月との順位相関の平均）、``turnover_jan``・
        ``turnover_other``（月の回転率の平均、%）。

    Examples:
        >>> jan_vs_other(score, ev.monthly)["autocorr_jan"]  # doctest: +SKIP
    """
    pct = cs_pct(score)
    prev = pct.shift(1)
    ok = pct.notna() & prev.notna()
    ac = pct.where(ok).rank(axis=1).corrwith(prev.where(ok).rank(axis=1), axis=1)
    ac = ac.loc[config.EVAL_START : config.DEV_END]
    to = monthly["turnover"].loc[config.EVAL_START : config.DEV_END]
    jan_a = ac.index.month == 1
    jan_t = to.index.month == 1
    return {
        "autocorr_jan": float(ac[jan_a].mean()),
        "autocorr_other": float(ac[~jan_a].mean()),
        "turnover_jan": float(to[jan_t].mean() * 100),
        "turnover_other": float(to[~jan_t].mean() * 100),
    }


def log_tables(
    results: dict[tuple[str, str], honest.HonestResult],
) -> dict[str, pd.DataFrame]:
    """交差検証の記録を表にする（12 月ごとの設定、曲線、選んだ設定と元の設定での質）。

    Args:
        results (dict[tuple[str, str], honest.HonestResult]): (学習器, スコア) → 結果。

    Returns:
        dict[str, pd.DataFrame]: ``choices``（12 月 × (スコア, 学習器, 選んだ / 元)）、``curves``（縦持ち）、
        ``quality``（縦持ち）。

    Examples:
        >>> sorted(log_tables(results))  # doctest: +SKIP
        ['choices', 'curves', 'quality']
    """
    choices, curves, quality = {}, [], []
    for (learner, spec), res in results.items():
        for e in res.log:
            dec = e["december"]
            choices.setdefault(dec, {})[(spec, learner, "chosen")] = e["chosen"]
            choices[dec][(spec, learner, "orig")] = e["orig"]
            for k, g in enumerate(res.grid):
                curves.append(
                    {
                        "spec": spec,
                        "learner": learner,
                        "december": dec,
                        "setting": float(g),
                        "ic": e["ic"][k],
                        "top10": e["top10"][k],
                        "top30": e["top30"][k],
                    }
                )
            quality.append(
                {
                    "spec": spec,
                    "learner": learner,
                    "december": dec,
                    "chosen": e["chosen"],
                    "orig": e["orig"],
                    "n_valid_folds": e["n_valid_folds"],
                    "n_cv_months": e["n_cv_months"],
                    "fallback_folds": e["fallback_folds"],
                    "nonpos_fallback": e["nonpos_fallback"],
                    "base": e["base"],
                    **{
                        f"{m}_{t}": e[f"{m}_{t}"]
                        for m in ("ic", "top10", "top30")
                        for t in ("chosen", "orig")
                    },
                }
            )
    ch = pd.DataFrame(choices).T.sort_index()
    ch.columns = pd.MultiIndex.from_tuples(
        ch.columns, names=["spec", "learner", "kind"]
    )
    ch.index.name = "december"
    return {
        "choices": ch,
        "curves": pd.DataFrame(curves),
        "quality": pd.DataFrame(quality),
    }


def main() -> None:
    """交差検証版を作って評価し、判定して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rep = require_guards()
    t_start = time.time()
    tag = honest.code_tag()

    # 1. リッジ（6 スコア、速い）
    ridge = {}
    for spec in specs.SPEC_ORDER:
        ridge[spec] = honest_result("ridge", spec)
        gc.collect()
    print(f"ridge done ({time.time() - t_start:.0f}s)", flush=True)

    # 2. LightGBM と評価（打ち切りの順）
    cols21 = list(specs.load_xy("t021")[0].columns)
    lgbm: dict[str, honest.HonestResult] = {}
    g6: dict[str, dict] = {}
    evals: dict[str, Evaluation] = {}
    scores: dict[str, pd.DataFrame] = {}
    weights: dict[str, pd.DataFrame] = {}
    bases: dict[str, pd.DataFrame] = {}
    negatives: list[str] = []
    stopped_after = None
    for spec in specs.SPEC_ORDER:
        ls = specs.lgbm_spec(spec)
        if ls not in lgbm:
            lgbm[ls] = honest_result("lgbm", ls)
            g6[ls] = check_g6(ls, lgbm[ls])
            gc.collect()
        scores[spec] = combine(
            {"ridge": cs_pct(ridge[spec].score), "lgbm": cs_pct(lgbm[ls].score)}
        )
        weights[spec] = hysteresis_portfolio(
            scores[spec], enter=0.9, exit=0.7, rebalance="drift"
        )
        pd.to_pickle(weights[spec], specs.CACHE / f"weights_{spec}_{tag}.pkl")
        evals[spec] = light(evaluate(weights[spec], f"{spec}_honest"))
        bases[spec] = trial_monthly(spec)
        cmp = {
            **compare_monthly(evals[spec].monthly, bases[spec]),
            **compare_monthly(evals[spec].monthly, bases[spec], "at_excess_rs"),
        }
        evals[spec].metrics.update(cmp)
        print(
            f"=== {spec}: rs {evals[spec].metrics['dev_at_excess_rs']:.3f}, "
            f"diff_rs {cmp['dev_diff_parent_rs']:+.3f} (t {cmp['dev_diff_parent_rs_t']:.2f}, "
            f"wins {cmp['dev_sub_wins_rs']:.0f}), legacy diff {cmp['dev_diff_parent']:+.3f} "
            f"({time.time() - t_start:.0f}s)",
            flush=True,
        )
        if cmp["dev_diff_parent_rs"] < 0:
            negatives.append(spec)
        if len(negatives) >= STOP_AT and spec != specs.SPEC_ORDER[-1]:
            stopped_after = spec
            print(f"early stop after {spec}: negative specs {negatives}", flush=True)
            break

    # 3. 判定
    dec = pooled_decision(
        {s: ev.monthly for s, ev in evals.items()}, bases, stopped_after=stopped_after
    )
    single = {
        k: v
        for k, v in evals["t014"].metrics.items()
        if k.startswith(("dev_diff_parent", "dev_sub_wins"))
    }
    (OUT / "decision.txt").write_text(decision_text(dec, single, rep, g6))
    print((OUT / "decision.txt").read_text(), flush=True)
    pd.DataFrame({"D": dec["D"], "D_legacy": dec["D_legacy"]}).to_csv(
        OUT / "d_monthly.csv", float_format="%.6g"
    )
    (OUT / "decision.json").write_text(
        json.dumps(
            {k: v for k, v in dec.items() if k not in ("D", "D_legacy")},
            indent=1,
            default=float,
        )
    )

    # 4. 診断（t014 だけ。昇格させない）
    o14 = specs.original_scores("t014")
    r14, l14 = ridge["t014"], lgbm["t014"]
    ch_r = honest.choose(r14, "top10")
    ch_l = honest.choose(l14, "top10")
    diag_scores = {
        "diag_a_ridge_only": combine(
            {"ridge": cs_pct(r14.score), "lgbm": cs_pct(o14["lgbm"])}
        ),
        "diag_b_lgbm_only": combine(
            {"ridge": cs_pct(o14["ridge"]), "lgbm": cs_pct(l14.score)}
        ),
        "diag_c_top10": combine(
            {
                "ridge": cs_pct(honest.assemble(r14.test, ch_r, "ridge", r14.grid)),
                "lgbm": cs_pct(honest.assemble(l14.test, ch_l, "lgbm", l14.grid)),
            }
        ),
    }
    diag_w = {
        k: hysteresis_portfolio(s, enter=0.9, exit=0.7, rebalance="drift")
        for k, s in diag_scores.items()
    }
    diag_ev = evaluate_many(diag_w, n_jobs=3)
    for ev in diag_ev.values():
        ev.metrics.update(compare_monthly(ev.monthly, bases["t014"]))
        ev.metrics.update(compare_monthly(ev.monthly, bases["t014"], "at_excess_rs"))
    pd.DataFrame(
        {"ridge_alpha": pd.Series(ch_r), "lgbm_rounds": pd.Series(ch_l)}
    ).rename_axis("year").to_csv(OUT / "diag_c_choices.csv")

    # 5. 報告の表
    results = {("ridge", s): r for s, r in ridge.items()}
    results.update({("lgbm", s): r for s, r in lgbm.items()})
    tabs = log_tables(results)
    tabs["choices"].to_csv(OUT / "choices_by_december.csv")
    tabs["curves"].round(6).to_csv(OUT / "cv_curves.csv", index=False)
    tabs["quality"].round(6).to_csv(OUT / "cv_quality.csv", index=False)
    for (learner, spec), res in results.items():
        (OUT / f"log_{learner}_{spec}.json").write_text(
            json.dumps(res.log, indent=1, default=float)
        )
    rows = {}
    jan = {}
    res_csv = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    for s, ev in evals.items():
        hm = ev.metrics
        bm = monthly_metrics(bases[s])
        ls_h = ls_reference(scores[s])
        rows[s] = {
            **{f"h_{k}": hm.get(k, np.nan) for k in KEYS},
            **{f"b_{k}": bm.get(k, np.nan) for k in KEYS},
            **{f"h_{k}": v for k, v in ls_h.items()},
            **{
                f"b_{k}": res_csv.loc[s, k]
                for k in ("dev_ls_q5q1", "dev_ls_t", "dev_ic1")
            },
            **dec["per_spec"][s],
        }
        orig_main = specs.original_scores(s, cols21 if s == "t021" else None)["main"]
        jan[f"{s}_honest"] = jan_vs_other(scores[s], ev.monthly)
        jan[f"{s}_orig"] = jan_vs_other(orig_main, bases[s])
    panel = pd.DataFrame(rows).T
    panel.round(4).to_csv(OUT / "panel.csv")
    pd.DataFrame(jan).T.round(4).to_csv(OUT / "jan_vs_other.csv")
    diag_cols = [
        *KEYS,
        "dev_diff_parent_rs",
        "dev_diff_parent_rs_t",
        "dev_sub_wins_rs",
        "dev_diff_parent",
        "dev_diff_parent_t",
        "dev_sub_wins",
    ]
    diag_tab = pd.DataFrame(
        {
            k: {c: ev.metrics.get(c, np.nan) for c in diag_cols}
            for k, ev in diag_ev.items()
        }
    ).T
    diag_tab.round(4).to_csv(OUT / "diagnostics.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(panel.round(3).T.to_string(), flush=True)
        print(diag_tab.round(3).to_string(), flush=True)
        print(pd.DataFrame(jan).T.round(3).to_string(), flush=True)

    # 6. 記録（本命 = t014 の交差検証版。判定は 6 スコアの decision.txt）
    pd.to_pickle(scores["t014"], OUT / "score_main.pkl")
    c = dec["criteria"]
    stop_note = "、2 つが負で打ち切り" if stopped_after else ""
    summary = (
        "リッジの正則化と LightGBM の木の本数を、前後 3 か月を空けた年単位の交差検証で毎年選び直し、"
        f"6 つの学習スコアに当てた差（切り捨てた台帳）の平均は {c['mean_D']['value']:+.2f}%/年"
        f"（NW t {c['nw_t_D']['value']:.2f}、正のスコア {c['specs_positive']['value']}/"
        f"{c['specs_positive']['of']}{stop_note}）"
        f"（{'採用' if dec['adopted'] else '不採用'}）"
    )
    variants = {f"{s}_honest": ev for s, ev in evals.items()}
    variants.update(diag_ev)
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        summary,
        weights["t014"],
        OUT,
        variants=variants,
        score=scores["t014"],
    )
    print(f"done ({time.time() - t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
