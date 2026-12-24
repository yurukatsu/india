"""s15: 歪みの大きい局面（第 2 ラウンドの構造のシグナルの大きさが、市場の状態で変わるか。第 3 ラウンド）。

計画（[PLAN_round3.md](../../PLAN_round3.md) の s15）。第 2 ラウンドの 5 本の月次の Q5 − EW（向きをそろえたもの）を、
:mod:`auto_research_india.common.state` の 4 つの状態の標準化値に回帰する。

「局面に依存する」の基準（事前）: 傾きの |t| ≥ 3 かつ向きが仮説どおり（状態の向き × 傾き > 0）。

出力（``output/``）:

- ``states.csv``: スコア月 × 状態（標準化する前・後）
- ``state_regression.csv``: シリーズ × 状態ごとの傾き（%/年 / 1 SD）・t・上半分と下半分の平均・判定

実行: ``uv run python -m auto_research_india.analysis.s15_state.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research_india.common import state as st

OUT = Path(__file__).resolve().parent / "output"
ARI = Path(__file__).resolve().parents[2]

#: シリーズ名 → (月次の pkl, キー)
SERIES: dict[str, tuple[str, str]] = {
    "ev:lc_hit": (
        "analysis/s06_event_standalone/output/standalone_monthly.pkl",
        "ev:lc_hit",
    ),
    "ev:uc_hit": (
        "analysis/s06_event_standalone/output/standalone_monthly.pkl",
        "ev:uc_hit",
    ),
    "tax:st_gain": (
        "analysis/s07_retail_standalone/output/standalone_monthly.pkl",
        "tax:st_gain",
    ),
    "own:psu": ("analysis/s04_own_standalone/output/standalone_monthly.pkl", "own:psu"),
    "axis:i007": ("i007_structure_axis/output/standalone_monthly.pkl", "axis:main"),
}


def load_series() -> pd.DataFrame:
    """5 本の月次の Q5 − EW（向きをそろえたもの、スコア月 × シリーズ）。

    Returns:
        pd.DataFrame: 小数の月次系列。
    """
    out = {}
    for name, (path, key) in SERIES.items():
        m = pd.read_pickle(ARI / path)
        out[name] = m[key]["q5_ew"]
    return pd.DataFrame(out)


def main() -> None:
    """状態を作り、回帰して ``output/`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = st.states()
    z = st.standardize(raw)
    pd.concat({"raw": raw, "z": z}, axis=1).to_csv(OUT / "states.csv")
    y = load_series()
    rows = []
    a, b = pd.Timestamp(config.EVAL_START), pd.Timestamp(config.DEV_END)
    for s in y.columns:
        for k, sign in st.STATES.items():
            r = st.state_regression(y[s], z[k], a, b)
            r.update({"series": s, "state": k, "sign": sign})
            t = r.get("slope_t", float("nan"))
            r["verdict"] = "depends" if (abs(t) >= 3.0 and t * sign > 0) else "no"
            rows.append(r)
    table = pd.DataFrame(rows)
    cols = [
        "series",
        "state",
        "sign",
        "n",
        "slope",
        "slope_t",
        "hi",
        "lo",
        "hi_lo_t",
        "verdict",
    ]
    table = table[cols]
    table.to_csv(OUT / "state_regression.csv", index=False)
    print(raw.loc[a:b].describe().round(3).to_string())
    print(z.loc[a:b].corr().round(2).to_string())
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
