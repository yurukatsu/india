"""t028 の確認（ポートフォリオの結果を読む前にすべて通す）。

1. **年 1 回にすると元と一致する**: 世代の仕組みを 12 月末・1 世代（``step_months=12, n_vintages=1``）で回すと、
   t014 のキャッシュ済みのリッジ（``ridge_h3``）と LightGBM（``regression_h3``）と完全に一致する。
   12 月の世代には、翌々年の 12 か月も別の呼び出しで予測させておく（診断 2 で使う。同じキャッシュ）。
2. **リークが無い**（本番の記録での確認。単体テストは ``auto_research/tests/test_t028_vintage.py``）。
3. **特徴量と目的変数が元と同じ**: 作り直した X / y で ``ml.walkforward(X, y, 3, objective="ridge")`` を回すと、
   6 つのスコアそれぞれのキャッシュ済みのリッジと完全に一致する。t021 はテーマの分け方のハッシュも確かめる。
4. **（追加）比べる相手が元の手順と同じ**: キャッシュ済みの元のスコア → 合成 → 組み方が、保存済みの
   ``weights.pkl`` と一致する（差の最大 ≤ 1e-12）。
5. **（追加）比べる相手の月次が今の評価と同じ**: 保存済みのウェイトを評価し直すと、保存済みの ``monthly.csv`` と
   一致する（CSV は有効数字 6 桁なので、差の絶対値と相対値の小さい方 < 1e-5）。

結果は ``output/guards.txt``（読む用）と ``output/guards.json``（``run.py`` が確かめる）に書く。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- python -m auto_research.t028_vintage_average.guards``
（20〜40 分。LightGBM を 42 回学習する）
"""

from __future__ import annotations

import json
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import ml
from auto_research.common.evaluate import evaluate_many, trial_monthly
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t028_vintage_average.vintage import (
    FIRST_ANNUAL,
    LGBM_SOURCE,
    ORIGINAL,
    SPECS,
    T021_SCHEME,
    H,
    SpecData,
    average_vintages,
    blend,
    cache_key,
    leak_check,
    original_score,
    saved_weights,
    source_tag,
    vintage_pct,
)

OUT = Path(__file__).resolve().parent / "output"
LOG_DIR = OUT / "logs"
#: 確認 4 の許容誤差（ウェイトの差の最大）
WEIGHT_TOL: float = 1e-12
#: 確認 5 の許容誤差（差の絶対値と相対値の小さい方）
CSV_TOL: float = 1e-5
#: 確認 5 で比べる月次の列
MONTHLY_COLS: tuple[str, ...] = (
    "port",
    "at_excess",
    "at_excess_rs",
    "tax_drag_rs",
    "liq_tax_rs",
    "turnover",
    "impact",
)


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, object]:
    """2 つの月末 × 銘柄の表が完全に一致するか（ラベルの集合・欠損の位置・値）。

    Args:
        a (pd.DataFrame): 作り直した表。
        b (pd.DataFrame): 元の表。

    Returns:
        dict[str, object]: ``same_index``・``same_columns``・``nan_match``・``max_abs_diff``・``exact``。

    Examples:
        >>> x = pd.DataFrame({"a": [0.1, np.nan]})
        >>> same_frame(x, x.copy())["exact"]
        True
    """
    same_index = set(a.index) == set(b.index)
    same_cols = set(a.columns) == set(b.columns)
    x = a.reindex(index=b.index, columns=b.columns).to_numpy(dtype=float)
    y = b.to_numpy(dtype=float)
    nx, ny = np.isnan(x), np.isnan(y)
    both = ~nx & ~ny
    diff = float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0
    nan_match = bool((nx == ny).all())
    return {
        "same_index": bool(same_index),
        "same_columns": bool(same_cols),
        "nan_match": nan_match,
        "max_abs_diff": diff,
        "exact": bool(
            same_index
            and same_cols
            and nan_match
            and np.array_equal(x, y, equal_nan=True)
        ),
    }


def close_csv(
    fresh: pd.Series, saved: pd.Series, tol: float = CSV_TOL
) -> dict[str, object]:
    """新しく計算した系列が、CSV に保存した系列（有効数字 6 桁）と一致するか。

    要素ごとに ``min(|差|, |差| / |保存値|) < tol``。欠損の位置も一致すること。

    Args:
        fresh (pd.Series): 新しく計算した系列。
        saved (pd.Series): 保存済みの系列。
        tol (float): 許容誤差。

    Returns:
        dict[str, object]: ``nan_match``・``worst``（要素ごとの誤差の最大）・``ok``。

    Examples:
        >>> s = pd.Series([1.0, 0.0, np.nan])
        >>> close_csv(s * (1 + 1e-7), s)["ok"]
        True
    """
    f = fresh.reindex(saved.index).to_numpy(dtype=float)
    s = saved.to_numpy(dtype=float)
    nf, ns = np.isnan(f), np.isnan(s)
    both = ~nf & ~ns
    ad = np.abs(f[both] - s[both])
    with np.errstate(divide="ignore", invalid="ignore"):
        rd = np.where(s[both] != 0, ad / np.abs(s[both]), np.inf)
    err = np.minimum(ad, rd)
    worst = float(err.max()) if err.size else 0.0
    nan_match = bool((nf == ns).all())
    return {
        "nan_match": nan_match,
        "worst": worst,
        "ok": bool(nan_match and worst < tol),
    }


def guard_xy(sd: SpecData) -> dict[str, dict[str, object]]:
    """確認 3: 作り直した X / y での年 1 回のリッジが、各スコアのキャッシュ済みのリッジと一致する。

    Args:
        sd (SpecData): 特徴量と目的変数を作る入れ物。

    Returns:
        dict[str, dict[str, object]]: スコア → :func:`same_frame` の結果（t021 はテーマのハッシュも）。
    """
    from auto_research.t021_group_balance.run import scheme_tag

    out = {}
    for spec in SPECS:
        t0 = time.time()
        X, y = sd.xy(spec)
        fresh = ml.walkforward(X, y, 3, objective="ridge")
        res = same_frame(fresh, original_score(ORIGINAL[spec][0]))
        res["n_features"] = int(X.shape[1])
        if spec == "t021":
            tag = scheme_tag(list(sd.base_x().columns))
            res["scheme_tag"] = tag
            res["exact"] = bool(res["exact"] and tag == T021_SCHEME)
        res["seconds"] = round(time.time() - t0, 1)
        out[spec] = res
        print(f"[G3] {spec}: {res}", flush=True)
        if spec not in ("t014", "t019", "t021"):
            sd.drop(spec)
    return out


def guard_annual(sd: SpecData) -> dict[str, dict[str, object]]:
    """確認 1 と 2: 12 月末・1 世代の世代の仕組みが ``ml.walkforward`` のキャッシュと一致し、リークが無い。

    Args:
        sd (SpecData): 特徴量と目的変数を作る入れ物（t014 を使う）。

    Returns:
        dict[str, dict[str, object]]: ``ridge`` / ``lgbm`` → 一致の結果とリークの確認。
    """
    out = {}
    for learner, orig_key in zip(("ridge", "lgbm"), ORIGINAL["t014"], strict=True):
        t0 = time.time()
        pct = vintage_pct(
            "t014",
            learner,
            partial(sd.xy, "t014"),
            step_months=12,
            n_vintages=1,
            first=FIRST_ANNUAL,
            extend=12,
            log_dir=LOG_DIR,
        )
        score, count = average_vintages(pct, 1, 12)
        res = same_frame(score, original_score(orig_key))
        res["vintages_per_month"] = sorted(int(v) for v in count.unique())
        key = cache_key(learner, "t014", 12, 1, 12)
        log_path = LOG_DIR / f"{key}.csv"
        log = pd.read_csv(log_path) if log_path.exists() else None
        res["leak"] = leak_check(pct, log, H, 24)
        res["leak_ok"] = bool(all(res["leak"].values()) and log is not None)
        res["seconds"] = round(time.time() - t0, 1)
        out[learner] = res
        print(f"[G1] {learner}: {res}", flush=True)
    return out


def guard_weights() -> dict[str, dict[str, object]]:
    """確認 4: 元のスコア → 合成 → 組み方が、保存済みのウェイトと一致する。

    Returns:
        dict[str, dict[str, object]]: スコア → ``max_abs_diff``・``same_index``・``ok``。
    """
    out = {}
    for spec in SPECS:
        ridge = original_score(ORIGINAL[spec][0])
        lgbm = original_score(ORIGINAL[LGBM_SOURCE[spec]][1])
        w = hysteresis_portfolio(
            blend(ridge, lgbm), enter=0.9, exit=0.7, rebalance="drift"
        )
        saved = saved_weights(spec)
        cols = w.columns.union(saved.columns)
        a = w.reindex(columns=cols, fill_value=0.0)
        b = saved.reindex(columns=cols, fill_value=0.0)
        same_index = a.index.equals(b.index)
        diff = (
            float((a - b.reindex(a.index)).abs().to_numpy().max())
            if same_index
            else np.inf
        )
        out[spec] = {
            "same_index": bool(same_index),
            "max_abs_diff": diff,
            "ok": bool(same_index and diff <= WEIGHT_TOL),
        }
        print(f"[G4] {spec}: {out[spec]}", flush=True)
    return out


def guard_monthly() -> dict[str, dict[str, object]]:
    """確認 5: 保存済みのウェイトを評価し直すと、保存済みの ``monthly.csv`` と一致する。

    Returns:
        dict[str, dict[str, object]]: スコア → 列ごとの :func:`close_csv` の結果と ``ok``。
    """
    evals = evaluate_many({s: saved_weights(s) for s in SPECS}, n_jobs=4)
    out = {}
    for spec in SPECS:
        saved = trial_monthly(spec)
        fresh = evals[spec].monthly
        cols = {c: close_csv(fresh[c], saved[c]) for c in MONTHLY_COLS}
        out[spec] = {
            "worst": max(v["worst"] for v in cols.values()),
            "nan_match": all(v["nan_match"] for v in cols.values()),
            "ok": all(v["ok"] for v in cols.values()),
        }
        print(f"[G5] {spec}: {out[spec]}", flush=True)
    return out


def main() -> None:
    """確認 1〜5 を回して、``output/guards.txt`` と ``output/guards.json`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sd = SpecData()
    g3 = guard_xy(sd)
    g1 = guard_annual(sd)
    del sd
    g4 = guard_weights()
    g5 = guard_monthly()
    passed = {
        "G1_ridge": bool(g1["ridge"]["exact"]),
        "G1_lgbm": bool(g1["lgbm"]["exact"]),
        "G2_leak_runtime": bool(g1["ridge"]["leak_ok"] and g1["lgbm"]["leak_ok"]),
        **{f"G3_{k}": bool(v["exact"]) for k, v in g3.items()},
        **{f"G4_{k}": bool(v["ok"]) for k, v in g4.items()},
        **{f"G5_{k}": bool(v["ok"]) for k, v in g5.items()},
    }
    all_passed = all(passed.values())
    payload = {
        "source_tag": source_tag(),
        "code_hash": ml.code_hash(),
        "passed": passed,
        "all_passed": all_passed,
        "detail": {"G1": g1, "G3": g3, "G4": g4, "G5": g5},
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (OUT / "guards.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False, default=str)
    )
    lines = [f"t028 guards (vintage.py {source_tag()}, ml {ml.code_hash()})"]
    lines += [
        f"G1 {k} (annual Dec, 1 vintage == cached t014 {ORIGINAL['t014'][i]}): "
        f"exact={g1[k]['exact']} max_abs_diff={g1[k]['max_abs_diff']:.3g} "
        f"vintages/month={g1[k]['vintages_per_month']}"
        for i, k in enumerate(("ridge", "lgbm"))
    ]
    lines += [
        f"G2 runtime leak check ({k}): {g1[k]['leak']} ok={g1[k]['leak_ok']}"
        for k in ("ridge", "lgbm")
    ]
    lines += [
        f"G3 {k} (ml.walkforward ridge on rebuilt X/y == cached {ORIGINAL[k][0]}): "
        f"exact={v['exact']} max_abs_diff={v['max_abs_diff']:.3g} features={v['n_features']}"
        + (f" scheme={v['scheme_tag']}" if "scheme_tag" in v else "")
        for k, v in g3.items()
    ]
    lines += [
        f"G4 {k} (original blend -> portfolio == saved weights.pkl): "
        f"ok={v['ok']} max_abs_diff={v['max_abs_diff']:.3g}"
        for k, v in g4.items()
    ]
    lines += [
        f"G5 {k} (fresh evaluate of saved weights == saved monthly.csv): "
        f"ok={v['ok']} worst={v['worst']:.3g}"
        for k, v in g5.items()
    ]
    lines.append(f"all_passed={all_passed}")
    text = "\n".join(lines) + "\n"
    (OUT / "guards.txt").write_text(text)
    print(text, flush=True)
    print(f"guards done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
