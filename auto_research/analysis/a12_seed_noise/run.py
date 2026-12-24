"""a12: 学習の乱数だけで、税後超過がどれだけ動くか。

t060 で学んだ「行をばらばらに抜く、乱数種だけが違う」30 モデルを 3 つずつ 10 組に分ける。1 組が t014 の
LightGBM（乱数種 3 つの平均）に当たる。それぞれをリッジと合成し、t014 と同じ組み方で評価して、税後超過の
散らばりと、組どうしの差の t 値の分布を見る。月の塊を抜き出すバギングの 30 モデルでも同じことをする。

族 (b) のトライ（学び直した LightGBM を t014 と比べる）の差が、乱数の範囲に入るかの目安にする。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.analysis.a12_seed_noise.run``
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import ensemble
from auto_research.common.evaluate import compare_monthly, evaluate_many
from auto_research.common.portfolio import combine, cs_pct
from auto_research.common.round10 import build_many
from auto_research.common.taxbuild import tax_build
from auto_research.t014_linear_tree_blend.run import scores as t014_scores
from auto_research.t060_month_block_bagging.run import predictions

OUT = Path(__file__).resolve().parent / "output"
#: 1 組のモデルの数（t014 の乱数種の数）
GROUP = 3


def main() -> None:
    """10 組ずつのポートフォリオを作って評価し、散らばりを表にする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    base = t014_scores()
    r = cs_pct(base["ridge"])
    sc = {"t014": base["main"]}
    for kind in ("row", "block"):
        pred = predictions(kind)
        for g in range(pred.shape[1] // GROUP):
            part = pred.iloc[:, g * GROUP : (g + 1) * GROUP]
            lgbm = ensemble.mean_percentile(part)
            sc[f"{kind}{g}"] = combine({"ridge": r, "lgbm": cs_pct(lgbm)})
    first = ensemble.mean_percentile(predictions("row").iloc[:, :GROUP])
    gap = (cs_pct(first) - cs_pct(base["lgbm"])).abs().to_numpy()
    print(f"乱数種 0〜2 の組と t014 の LightGBM の差の最大: {np.nanmax(gap):.6f}")
    built = build_many({k: (tax_build, s) for k, s in sc.items()})
    evals = evaluate_many({k: w for k, (w, _) in built.items()}, n_jobs=6)
    keys = ["dev_at_excess_rs", "dev_pretax_excess", "dev_turnover", "dev_impact"]
    table = pd.DataFrame({k: {m: e.metrics[m] for m in keys} for k, e in evals.items()})
    table = table.T
    table.to_csv(OUT / "groups.csv", float_format="%.4f")
    print(table.round(2).to_string())
    rows = {}
    for kind in ("row", "block"):
        names = [k for k in evals if k.startswith(kind)]
        v = table.loc[names, "dev_at_excess_rs"]
        d = [
            compare_monthly(evals[a].monthly, evals[b].monthly, "at_excess_rs")
            for a, b in itertools.combinations(names, 2)
        ]
        diff = np.array([x["dev_diff_parent_rs"] for x in d])
        t = np.array([x["dev_diff_parent_rs_t"] for x in d])
        rows[kind] = {
            "mean": v.mean(),
            "sd": v.std(),
            "min": v.min(),
            "max": v.max(),
            "pair_absdiff_mean": np.abs(diff).mean(),
            "pair_absdiff_p95": np.quantile(np.abs(diff), 0.95),
            "pair_share_t_ge1": float((np.abs(t) >= 1).mean()),
        }
    summ = pd.DataFrame(rows).T
    summ.to_csv(OUT / "summary.csv", float_format="%.4f")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
