"""t027 の確認（ポートフォリオの結果を読む前に通す）。結果は ``output/guards.json`` に書く。

計画の確認:

- **G1**: スコアごとに、作り直した X / y で ``ml.walkforward(X, y, 3, objective="ridge")`` を回し、元のキャッシュの
  リッジのスコアと完全に一致する（X / y の再現）。
- **G2**: 固有値分解のリッジ（:func:`honest.ridge_alpha_path`）の予測が、sklearn の ``Ridge(α, 切片あり)`` と 1e-8 以内で
  一致する（t014、2015 年 12 月の窓のブロック 2010、α = 1、10^3、10^6。窓全体での学び直しも）。
- **G3**: すべてのスコア・12 月で、学習月にブロックの前後 3 か月以内の月が無く、(Y−1)-09 より後の月も無い。
- **G4**: 基準はテストブロックの月だけで計算する（t014 のリッジの交差検証で、ブロックの外の予測の月が使えるブロックの
  月と一致し、各行の予測は、その行の月の前後 3 か月を学習に含まないモデルのもの。保存した予測から選び直すと同じ
  設定になる）。

追加の確認:

- **G5**: 6 つの保存済みの本命で、元のキャッシュから組み直したウェイトが ``weights.pkl`` と一致し、そのウェイトを
  評価し直した月次が ``monthly.csv`` と一致する（min(絶対差, 相対差) < 1e-5）。
- **G6**: LightGBM の最終モデルの 400 本目までの予測が、元のキャッシュの ``regression_h3`` と完全に一致する
  （t014 の 2008 年と 2016 年）。
- **G7**: 400 本で学習して r 本目までで予測した値が、r 本で学習したモデルの予測と完全に一致する（r = 25、100）。

実行: ``uv run python -m auto_research.tools.slot --lock ml -- python -m auto_research.t027_honest_cv.guards``
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data, ml
from auto_research.common.evaluate import check_weights, evaluate_many, trial_monthly
from auto_research.common.portfolio import hysteresis_portfolio
from auto_research.t027_honest_cv import honest, specs

OUT: Path = Path(__file__).resolve().parent / "output"
GUARDS_JSON: Path = OUT / "guards.json"
#: G2 で使う 12 月（スコア年）とブロック
G2_YEAR: int = 2016
G2_BLOCK: int = 2010
G2_ALPHAS: tuple[float, ...] = (1.0, 1e3, 1e6)
#: G6 で確かめるスコア年
G6_YEARS: tuple[int, ...] = (2008, 2016)
#: G7 で確かめる本数
G7_ROUNDS: tuple[int, ...] = (25, 100)
#: G5 で月次を比べる列
G5_COLS: tuple[str, ...] = (
    "at_excess_rs",
    "at_excess",
    "tax_drag_rs",
    "liq_tax_rs",
    "turnover",
)


def compare_frames(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, object]:
    """2 つのスコアのパネルが完全に一致するかを調べる。

    Args:
        a (pd.DataFrame): 月末 × 銘柄。
        b (pd.DataFrame): 月末 × 銘柄。

    Returns:
        dict[str, object]: ``same_index``・``same_columns``・``same_nan``（欠損の位置）・``max_abs_diff``・
        ``identical``（すべて一致し差が 0）。

    Examples:
        >>> x = pd.DataFrame({"a": [0.5, np.nan]})
        >>> compare_frames(x, x.copy())["identical"]
        True
    """
    same_index = a.index.equals(b.index)
    same_columns = a.columns.equals(b.columns)
    if not (same_index and same_columns):
        return {
            "same_index": same_index,
            "same_columns": same_columns,
            "same_nan": False,
            "max_abs_diff": float("nan"),
            "identical": False,
        }
    av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    same_nan = bool((np.isnan(av) == np.isnan(bv)).all())
    diff = np.abs(np.nan_to_num(av) - np.nan_to_num(bv))
    mx = float(diff.max()) if diff.size else 0.0
    return {
        "same_index": True,
        "same_columns": True,
        "same_nan": same_nan,
        "max_abs_diff": mx,
        "identical": bool(same_nan and mx == 0.0),
    }


def g1_ridge_reproduces(spec: str, X: pd.DataFrame, y: pd.Series) -> dict:
    """G1: ``ml.walkforward`` のリッジを作り直し、元のキャッシュと比べる。

    Args:
        spec (str): スコアのトライ ID。
        X (pd.DataFrame): 作り直した特徴量の行列。
        y (pd.Series): 作り直した目的変数。

    Returns:
        dict: ``key``・比較の結果・``passed``。

    Examples:
        >>> g1_ridge_reproduces("t014", X, y)["passed"]  # doctest: +SKIP
        True
    """
    rk, _ = specs.original_keys(spec, list(X.columns))
    fresh = ml.walkforward(X, y, 3, objective="ridge")
    res = compare_frames(fresh, specs.original_score(rk))
    return {"key": rk, **res, "passed": bool(res["identical"])}


def g2_eigen_matches_sklearn(X: pd.DataFrame, y: pd.Series) -> dict:
    """G2: 固有値分解のリッジと sklearn の ``Ridge`` の予測を、1 つのブロックと窓全体で比べる。

    Args:
        X (pd.DataFrame): t014 の特徴量の行列。
        y (pd.Series): t014 の目的変数。

    Returns:
        dict: α ごとの最大の差と ``passed``（すべて 1e-8 以内）。

    Examples:
        >>> g2_eigen_matches_sklearn(X, y)["passed"]  # doctest: +SKIP
        True
    """
    from sklearn.linear_model import Ridge

    ym = y.index.get_level_values("month")
    y_all = y.loc[ym >= ml.TRAIN_START].sort_index()
    last = honest.last_formation(G2_YEAR, 3)
    tr = y_all.loc[y_all.index.get_level_values("month") <= last]
    rm = tr.index.get_level_values("month")
    Z = honest.ridge_design(X.reindex(tr.index).to_numpy())
    yv = tr.to_numpy()
    stats = honest.month_stats(Z, yv, rm)
    fold = next(f for f in honest.purged_folds(rm.unique()) if f.block == G2_BLOCK)
    alphas = np.array(G2_ALPHAS)
    trn = np.asarray(rm.isin(fold.train))
    hold = np.asarray(rm.isin(fold.test))
    coef, b0 = honest.ridge_alpha_path(stats, stats.months.isin(fold.train), alphas)
    pred = Z[hold] @ coef + b0
    month_idx = X.index.get_level_values("month")
    Xte = X.loc[(month_idx.year == G2_YEAR) & month_idx.isin(data.score_months())]
    Zte = honest.ridge_design(Xte.to_numpy())
    coef_w, b0_w = honest.ridge_alpha_path(stats, np.ones(len(stats.months)), alphas)
    pred_w = Zte @ coef_w + b0_w
    out: dict = {"year": G2_YEAR, "block": G2_BLOCK, "fold": {}, "window": {}}
    worst = 0.0
    for k, a in enumerate(alphas):
        sk = Ridge(alpha=float(a), fit_intercept=True).fit(Z[trn], yv[trn])
        d_fold = float(np.abs(sk.predict(Z[hold]) - pred[:, k]).max())
        sk_w = Ridge(alpha=float(a), fit_intercept=True).fit(Z, yv)
        d_win = float(np.abs(sk_w.predict(Zte) - pred_w[:, k]).max())
        out["fold"][f"{a:g}"] = d_fold
        out["window"][f"{a:g}"] = d_win
        worst = max(worst, d_fold, d_win)
    out["max_abs_diff"] = worst
    out["passed"] = bool(worst < 1e-8)
    return out


def g3_folds(y: pd.Series) -> dict:
    """G3: 実データのすべての 12 月で、ブロックの切り方を確かめる。

    Args:
        y (pd.Series): スコアの目的変数（学習の窓の月を決める）。

    Returns:
        dict: 12 月ごとの使えるブロック数・最小の学習月数と ``passed``。

    Examples:
        >>> g3_folds(y)["passed"]  # doctest: +SKIP
        True
    """
    ym = y.index.get_level_values("month")
    months = pd.DatetimeIndex(sorted(set(ym[ym >= ml.TRAIN_START])))
    rows = {}
    ok = True
    for year in sorted(set(data.score_months().year)):
        last = honest.last_formation(year, 3)
        win = months[months <= last]
        folds = honest.purged_folds(win)
        try:
            honest.check_folds(folds, win, last)
        except AssertionError as exc:
            ok = False
            rows[year - 1] = {"error": str(exc)}
            continue
        valid = [f for f in folds if f.valid]
        rows[year - 1] = {
            "n_folds": len(folds),
            "n_valid": len(valid),
            "min_train_months": int(min(len(f.train) for f in folds)),
            "last_train_month": f"{max(f.train.max() for f in folds):%Y-%m}",
        }
    return {"decembers": rows, "passed": ok}


def g4_held_out_only(X: pd.DataFrame, y: pd.Series) -> dict:
    """G4: t014 のリッジの交差検証で、基準がテストブロックの月だけから作られていることを確かめる。

    - 12 月ごとに、ブロックの外の予測がある月 = 使えるブロックの月（:func:`honest.honest_walkforward` の中でも確かめる）。
    - ブロックの外の予測の各行について、その行のブロックの学習月に、行の月の前後 3 か月以内の月が無い。
    - 保存した予測から IC で選び直すと、同じ α になる。

    Args:
        X (pd.DataFrame): t014 の特徴量の行列。
        y (pd.Series): t014 の目的変数。

    Returns:
        dict: 確かめた行数・12 月の数と ``passed``。

    Examples:
        >>> g4_held_out_only(X, y)["passed"]  # doctest: +SKIP
        True
    """
    res = honest.honest_walkforward(X, y, 3, "ridge", verbose=False)
    ok = True
    checked = 0
    for dec, part in res.oof.groupby("december"):
        last = honest.last_formation(int(dec) + 1, 3)
        ym = y.index.get_level_values("month")
        win = pd.DatetimeIndex(sorted(set(ym[(ym >= ml.TRAIN_START) & (ym <= last)])))
        folds = {f.block: f for f in honest.purged_folds(win) if f.valid}
        months = pd.DatetimeIndex(part["month"])
        if set(months) != {m for f in folds.values() for m in f.test}:
            ok = False
        for block, rows in part.groupby("fold"):
            f = folds[int(block)]
            mm = honest.month_number(pd.DatetimeIndex(rows["month"].unique()))
            gap = np.abs(mm[:, None] - honest.month_number(f.train)[None, :]).min()
            ok = ok and bool(gap > honest.PURGE)
            checked += len(rows)
    same_choice = honest.choose(res, "ic") == res.choice
    return {
        "rows_checked": checked,
        "n_decembers": int(res.oof["december"].nunique()),
        "rechoose_same": bool(same_choice),
        "passed": bool(ok and same_choice),
    }


def g5_saved_mains(columns_t021: list[str]) -> dict:
    """G5: 6 つの保存済みの本命のウェイトと月次を、元のキャッシュから再現する。

    Args:
        columns_t021 (list[str]): t021 の特徴量の名前（元のリッジのキャッシュの名前に使う）。

    Returns:
        dict: スコアごとのウェイトの最大の差、月次の最大の誤差と ``passed``。

    Examples:
        >>> g5_saved_mains(list(X21.columns))["passed"]  # doctest: +SKIP
        True
    """
    out: dict = {}
    saved_w = {}
    ok = True
    for spec in specs.SPEC_ORDER:
        sc = specs.original_scores(spec, columns_t021 if spec == "t021" else None)
        w = check_weights(
            hysteresis_portfolio(sc["main"], enter=0.9, exit=0.7, rebalance="drift")
        )
        saved = pd.read_pickle(specs.trial_dir(spec) / "output" / "weights.pkl")
        cols = w.columns.union(saved.columns)
        same_index = w.index.equals(saved.index)
        d = (
            (
                w.reindex(columns=cols, fill_value=0.0)
                - saved.reindex(index=w.index, columns=cols, fill_value=0.0)
            )
            .abs()
            .to_numpy()
            .max()
        )
        out[spec] = {"weights_same_index": same_index, "weights_max_abs_diff": float(d)}
        ok = ok and same_index and float(d) <= 1e-12
        saved_w[spec] = saved
    evs = evaluate_many(saved_w, n_jobs=3)
    for spec in specs.SPEC_ORDER:
        fresh = evs[spec].monthly.loc[config.EVAL_START : config.DEV_END]
        csv = trial_monthly(spec).reindex(fresh.index)
        errs = {}
        for col in G5_COLS:
            a = fresh[col].to_numpy(dtype=float)
            b = csv[col].to_numpy(dtype=float)
            absd = np.abs(a - b)
            reld = absd / np.maximum(np.abs(b), 1e-300)
            err = np.minimum(absd, reld)
            errs[col] = float(np.nanmax(err))
            ok = ok and bool((np.isnan(a) == np.isnan(b)).all())
            ok = ok and errs[col] < 1e-5
        out[spec]["monthly_max_err"] = errs
    out["passed"] = bool(ok)
    return out


def _december_rows(
    X: pd.DataFrame, y: pd.Series, year: int
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """スコア年 ``year`` の学習の窓と予測する行（``ml.walkforward`` と同じ取り方）。"""
    ym = y.index.get_level_values("month")
    last = honest.last_formation(year, 3)
    tr = y.loc[(ym >= ml.TRAIN_START) & (ym <= last)].sort_index()
    month_idx = X.index.get_level_values("month")
    Xte = X.loc[(month_idx.year == year) & month_idx.isin(data.score_months())]
    return X.reindex(tr.index).to_numpy(), tr.to_numpy(), Xte


def g6_lgbm_reproduces(X: pd.DataFrame, y: pd.Series) -> dict:
    """G6: LightGBM の最終モデル（400 本）が、元の ``regression_h3`` の 2 年分を完全に再現する。

    Args:
        X (pd.DataFrame): t014 の特徴量の行列。
        y (pd.Series): t014 の目的変数。

    Returns:
        dict: 年ごとの比較・学習の時間と ``passed``。

    Examples:
        >>> g6_lgbm_reproduces(X, y)["passed"]  # doctest: +SKIP
        True
    """
    orig = specs.original_score(specs.LGBM_KEYS["t014"])
    out: dict = {}
    ok = True
    for year in G6_YEARS:
        t0 = time.time()
        xtr, ytr, Xte = _december_rows(X, y, year)
        test = honest.lgbm_test_predictions(xtr, ytr, Xte)
        sc = honest.assemble(
            test, {year: honest.ORIG_ROUNDS}, "lgbm", np.array(honest.ROUNDS)
        )
        ref = orig.loc[sc.index]
        rest = ref.drop(columns=sc.columns)
        res = compare_frames(sc, ref[sc.columns])
        res["others_all_nan"] = bool(rest.isna().all().all())
        res["seconds_3_seeds"] = round(time.time() - t0, 1)
        res["n_train_rows"] = len(ytr)
        out[str(year)] = res
        ok = ok and res["identical"] and res["others_all_nan"]
    out["passed"] = bool(ok)
    return out


def g7_truncation(X: pd.DataFrame, y: pd.Series) -> dict:
    """G7: 400 本で学習して r 本目までで予測した値と、r 本で学習したモデルの予測が完全に一致する。

    Args:
        X (pd.DataFrame): t014 の特徴量の行列。
        y (pd.Series): t014 の目的変数。

    Returns:
        dict: 本数ごとの最大の差と ``passed``。

    Examples:
        >>> g7_truncation(X, y)["passed"]  # doctest: +SKIP
        True
    """
    xtr, ytr, Xte = _december_rows(X, y, G2_YEAR)
    xv = Xte.to_numpy()
    t0 = time.time()
    full = honest.lgbm_model(0)
    full.fit(xtr, ytr)
    sec_full = time.time() - t0
    out: dict = {"year": G2_YEAR, "seconds_400": round(sec_full, 2)}
    ok = True
    for r in G7_ROUNDS:
        short = honest.lgbm_model(0, n_estimators=r)
        short.fit(xtr, ytr)
        d = float(np.abs(full.predict(xv, num_iteration=r) - short.predict(xv)).max())
        out[str(r)] = d
        ok = ok and d == 0.0
    out["passed"] = bool(ok)
    return out


def main() -> int:
    """すべての確認を行い、``output/guards.json`` に書く。

    Returns:
        int: すべて通れば 0、そうでなければ 1。
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    report: dict = {
        "code_tag": honest.code_tag(),
        "ml_hash": ml.code_hash(),
        "seal": specs.seal_tag(),
        "xy_files": {},
        "guards": {},
    }
    g1: dict = {}
    g3: dict = {}
    columns_t021: list[str] = []
    for spec in specs.SPEC_ORDER:
        t0 = time.time()
        X, y = specs.load_xy(spec)
        report["xy_files"][spec] = specs.xy_path(spec).name
        print(
            f"--- {spec}: X {X.shape}, y {len(y):,} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        g1[spec] = g1_ridge_reproduces(spec, X, y)
        g3[spec] = g3_folds(y)
        print(
            f"G1 {spec}: {g1[spec]['passed']} (max diff {g1[spec]['max_abs_diff']}); "
            f"G3: {g3[spec]['passed']}",
            flush=True,
        )
        if spec == "t021":
            columns_t021 = list(X.columns)
        if spec == "t014":
            report["guards"]["G2"] = g2_eigen_matches_sklearn(X, y)
            print(f"G2: {report['guards']['G2']}", flush=True)
            report["guards"]["G4"] = g4_held_out_only(X, y)
            print(f"G4: {report['guards']['G4']}", flush=True)
            report["guards"]["G6"] = g6_lgbm_reproduces(X, y)
            print(f"G6: {report['guards']['G6']}", flush=True)
            report["guards"]["G7"] = g7_truncation(X, y)
            print(f"G7: {report['guards']['G7']}", flush=True)
        del X, y
        gc.collect()
    report["guards"]["G1"] = {
        **g1,
        "passed": all(v["passed"] for v in g1.values()),
    }
    report["guards"]["G3"] = {**g3, "passed": all(v["passed"] for v in g3.values())}
    report["guards"]["G5"] = g5_saved_mains(columns_t021)
    print(f"G5: {report['guards']['G5']}", flush=True)
    report["passed"] = all(g["passed"] for g in report["guards"].values())
    report["seconds"] = round(time.time() - t_start, 1)
    GUARDS_JSON.write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=str)
    )
    for name in sorted(report["guards"]):
        print(f"{name}: {'pass' if report['guards'][name]['passed'] else 'FAIL'}")
    print(f"all passed: {report['passed']} ({report['seconds']:.0f}s)", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
