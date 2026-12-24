"""a13: 特徴量 ``holding_age`` の先読みが、t014 の結果をどれだけ押し上げていたか。

``input/msci_india_imi/alpha/holding_age``（株の年齢分布、19 本）は 2026-12-18 09:58 に作り直された。それより前の
版は、浮動株比率の欠けた値を後の月（2022 年以降を含む）の値で埋めていた。t014 の学習スコアのキャッシュは
その前（同日 00:57）に作ったもので、先読み入りの特徴量で学んでいた。

3 つの版の特徴量で、t014 と同じ手順（リッジと LightGBM、3 か月先、毎年末に学び直す）で学び直す。

- ``old``: 作り直す前の ``holding_age``（git の ``d1bb56217`` から取り出す）。訂正の前の t014 と一致するはず。
- ``new``: 今の ``holding_age``（先読みを直した版）。訂正の後の t014 と一致するはず。
- ``none``: ``holding_age`` を使わない（194 − 18 本ほど）。

LightGBM は乱数だけでも結果が動くので、乱数種 30 個を 3 つずつ 10 組に分け、版ごとに 10 個のポートフォリオの分布で比べる。

実行（学習は版ごとに分けられる）::

    uv run python -m auto_research.analysis.a13_holding_age_fix.run --train old
    uv run python -m auto_research.analysis.a13_holding_age_fix.run --train none
    uv run python -m auto_research.analysis.a13_holding_age_fix.run --train new
    uv run python -m auto_research.analysis.a13_holding_age_fix.run
"""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.io.store import InputStore
from auto_research.analysis.a01_signal_scan.scan import load_signals
from auto_research.common import config, data, ensemble, ml
from auto_research.common.data import to_int
from auto_research.common.evaluate import compare_monthly, evaluate_many
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round7 import _file_tag
from auto_research.common.round10 import build_many
from auto_research.common.taxbuild import sleeve_build, tax_build
from auto_research.t007_ml_walkforward.run import design_matrix, extra_signals, target

OUT = Path(__file__).resolve().parent / "output"
#: 作り直す前の ``holding_age`` が入っているコミット
OLD_COMMIT = "d1bb56217"
OLD_DIR = config.CACHE_DIR / "holding_age_before_fix"
VERSIONS = ("old", "new", "none")
SEEDS = tuple(range(30))
GROUP = 3
KEY = "dev_at_excess_rs"


def old_store() -> InputStore:
    """作り直す前の ``holding_age`` を git から取り出し、読むためのアクセサを返す（元のフォルダには触らない）。

    Returns:
        InputStore: 取り出した先を根にしたアクセサ。

    Examples:
        >>> old_store().root.name  # doctest: +SKIP
        'msci_india_imi'
    """
    root = OLD_DIR / "input" / "msci_india_imi"
    if not root.exists():
        rel = "input/msci_india_imi/alpha/holding_age"
        blob = subprocess.run(
            ["git", "archive", OLD_COMMIT, rel],
            cwd=config.ROOT,
            check=True,
            capture_output=True,
        ).stdout
        OLD_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(OLD_DIR, filter="data")
    return InputStore(root)


def signals(version: str) -> dict[str, pd.DataFrame]:
    """版ごとの特徴量（t014 の 195 本のうち ``ha:*`` だけが違う）。

    Args:
        version (str): ``"old"``・``"new"``・``"none"``。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄。

    Raises:
        ValueError: ``version`` が決めた値でないとき。

    Examples:
        >>> len(signals("new"))  # doctest: +SKIP
        195
    """
    if version not in VERSIONS:
        raise ValueError(version)
    out = {**load_signals(), **extra_signals()}
    ha = [k for k in out if k.startswith("ha:")]
    if version == "new":
        return out
    if version == "none":
        return {k: v for k, v in out.items() if k not in ha}
    st, end = old_store(), config.last_score_month()
    for k in ha:
        a = st.alpha(f"holding_age/{k[3:]}", 200301, to_int(end))
        a.index = data.to_month_end(a.index)
        out[k] = data.mask_universe(a.loc[a.index <= end])
    return out


def train(version: str) -> dict[str, pd.DataFrame]:
    """版ごとの学習スコア（キャッシュがあれば読む）。

    Args:
        version (str): 特徴量の版。

    Returns:
        dict[str, pd.DataFrame]: ``ridge``・``lgbm``（t014 と同じ乱数種 3 つ、10 スレッド）は月末 × 銘柄、``row30`` は
        (月, 銘柄) × 乱数種の予測。

    Examples:
        >>> sorted(train("new"))  # doctest: +SKIP
        ['lgbm', 'ridge', 'row30']
    """
    state: dict[str, object] = {}

    def xy() -> tuple[pd.DataFrame, pd.Series]:
        if not state:
            state["X"], state["y"] = design_matrix(signals(version)), target(3)
            print(f"  {version}: {state['X'].shape}", flush=True)
        return state["X"], state["y"]

    tag = _file_tag(Path(ensemble.__file__))
    return {
        "ridge": ml.cached(
            f"a13_{version}_ridge",
            lambda: ml.walkforward(*xy(), 3, objective="ridge"),
        ),
        "lgbm": ml.cached(
            f"a13_{version}_lgbm",
            lambda: ml.walkforward(*xy(), 3, objective="regression"),
        ),
        "row30": ml.cached(
            f"a13_{version}_row30_{tag}",
            lambda: ensemble.ensemble_predictions(*xy(), 3, "row", SEEDS),
        ),
    }


def feature_changes() -> pd.DataFrame:
    """作り直しで ``ha:*`` の値がどれだけ変わったか（開発期間のスコア月）。

    Returns:
        pd.DataFrame: 特徴量 × （修正前だけに値のある月の数、共通の月での順位相関の平均、値の変わった割合）。

    Examples:
        >>> feature_changes()["rank_corr"].min() > 0.9  # doctest: +SKIP
        True
    """
    new, old = signals("new"), signals("old")
    rows = {}
    for k in sorted(x for x in new if x.startswith("ha:")):
        a, b = old[k], new[k]
        ma = a.index[a.notna().any(axis=1)]
        mb = b.index[b.notna().any(axis=1)]
        idx = ma.intersection(mb)
        idx = idx[(idx >= config.EVAL_START) & (idx <= config.DEV_END)]
        cols = a.columns.intersection(b.columns)
        x, y = a.loc[idx, cols], b.loc[idx, cols]
        ok = x.notna() & y.notna()
        moved = ((x - y).abs() > 1e-9 * (1 + y.abs())) & ok
        rx, ry = x.where(ok).rank(axis=1), y.where(ok).rank(axis=1)
        corr = rx.corrwith(ry, axis=1)
        rows[k] = {
            "months_only_in_old": len(ma.difference(mb)),
            "rank_corr": corr.mean(),
            "rank_corr_min": corr.min(),
            "changed_share": float(moved.sum().sum() / ok.sum().sum()),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """3 つの版を同じ組み方で評価して、差を表にする。

    Returns:
        None
    """
    from auto_research.t014_linear_tree_blend.run import scores

    OUT.mkdir(parents=True, exist_ok=True)
    fc = feature_changes()
    fc.to_csv(OUT / "feature_changes.csv", float_format="%.4f")
    print(fc.round(4).to_string(), flush=True)
    saved = scores()["main"]
    parts = {v: train(v) for v in VERSIONS}
    exact = combine(
        {"ridge": cs_pct(parts["new"]["ridge"]), "lgbm": cs_pct(parts["new"]["lgbm"])}
    )
    gap = float((exact - saved).abs().max().max())
    print(f"new 版と、今の t014 のスコアの差の最大: {gap:.2e}")
    tasks = {"saved_t014": (tax_build, saved)}
    for v, p in parts.items():
        r = cs_pct(p["ridge"])
        one = combine({"ridge": r, "lgbm": cs_pct(p["lgbm"])})
        tasks[f"{v}_t014"] = (tax_build, one)
        tasks[f"{v}_t031"] = ((lambda s: tax_build(s, funding="tax")), one)
        tasks[f"{v}_t032"] = ((lambda s: sleeve_build(s, 3)), one)
        tasks[f"{v}_ridge"] = (tax_build, p["ridge"])
        tasks[f"{v}_lgbm"] = (tax_build, p["lgbm"])
        for g in range(len(SEEDS) // GROUP):
            part = p["row30"].iloc[:, g * GROUP : (g + 1) * GROUP]
            lg = cs_pct(ensemble.mean_percentile(part))
            tasks[f"{v}_seed{g}"] = (tax_build, combine({"ridge": r, "lgbm": lg}))
    evals = evaluate_many({k: w for k, (w, _) in build_many(tasks).items()}, n_jobs=6)
    keys = [
        "dev_at_excess_rs",
        "dev_at_excess_rs_t",
        "dev_pretax_excess",
        "dev_turnover",
        "dev_impact",
        "dev_at_excess_rs_2009_13",
        "dev_at_excess_rs_2014_17",
        "dev_at_excess_rs_2018_21",
    ]
    table = pd.DataFrame({k: {m: e.metrics[m] for m in keys} for k, e in evals.items()})
    table = table.T
    table.to_csv(OUT / "versions.csv", float_format="%.4f")
    before = pd.read_csv(OUT / "results_before_fix.csv").set_index("trial")
    gap = table.at["old_t014", "dev_at_excess_rs"] - before.at["t014", KEY]
    print(f"old 版と、訂正の前に記録した t014 の税後超過の差: {gap:+.4f}")
    fixed = [k for k in table.index if "_seed" not in k]
    print(table.loc[fixed].round(2).to_string(), flush=True)
    rows = {}
    for v in VERSIONS:
        x = table.loc[[k for k in table.index if k.startswith(f"{v}_seed")]]
        col = x["dev_at_excess_rs"]
        rows[v] = {
            "mean": col.mean(),
            "sd": col.std(),
            "min": col.min(),
            "max": col.max(),
            "pretax_mean": x["dev_pretax_excess"].mean(),
        }
    pair = {}
    for v in ("new", "none"):
        d = [
            compare_monthly(
                evals[f"{v}_seed{g}"].monthly,
                evals[f"old_seed{g}"].monthly,
                "at_excess_rs",
            )["dev_diff_parent_rs"]
            for g in range(len(SEEDS) // GROUP)
        ]
        pair[v] = {"diff_vs_old_mean": np.mean(d), "diff_vs_old_sd": np.std(d, ddof=1)}
    summ = pd.DataFrame(rows).T.join(pd.DataFrame(pair).T)
    summ.to_csv(OUT / "seed_summary.csv", float_format="%.4f")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", choices=VERSIONS)
    args = ap.parse_args()
    if args.train:
        train(args.train)
    else:
        main()
