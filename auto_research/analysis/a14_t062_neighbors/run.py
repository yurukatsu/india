"""a14: t062（考え方の違う 3 つの袖）の利点は、設定を少し変えても残るか。縮小しただけの効果ではないか。

t062 が族 (d) の条件を通った後に決めた確認で、採否には使わない（推奨の強さを決める材料）。

1. **近い設定**: コーヒーカンの閾値（12% / 8%、18% / 12%）と、最適化の設定（λ = 8、IC 固定 0.08）を替える。
2. **中身の無い袖**: コーヒーカンの袖を、BM（MSCI India）をそのまま持つ袖に替える。インパクトは同じように
   減るので、差がコーヒーカンの銘柄選択の分に当たる。
3. **薄めただけの t032**: 資本の 2/3 か 1/3 だけを t032 に入れ、残りは BM を持つ。インパクトは資本の 1.5 乗で
   減るので、薄めるだけでも控除後は良くなり得る。t062 がこれを上回るかを見る。

比べる値は「税後超過（切り捨てた台帳）− 2.5 億ドルのインパクト」（%/年）。BM を持つ袖は 1 銘柄 5% の上限を
超える月があるので、上限の確認はしない（参照用）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.analysis.a14_t062_neighbors.run``
"""

from __future__ import annotations

import multiprocessing as mp
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import Evaluation, compare_monthly, evaluate
from auto_research.common.round5 import forbid_training, load_scores
from auto_research.common.round10 import (
    ImpactSpec,
    build_many,
    check_saved,
    coffee_build,
    coffee_inputs,
    impact_build,
    net_monthly,
)
from auto_research.common.taxbuild import combine_sleeves, sleeve_build

OUT = Path(__file__).resolve().parent / "output"
_W: dict[str, pd.DataFrame] = {}


def index_weights() -> pd.DataFrame:
    """BM（MSCI India）をそのまま持つ袖のウェイトを返す。

    Returns:
        pd.DataFrame: スコア月 × 銘柄（各月の合計 1）。

    Examples:
        >>> index_weights().sum(axis=1).round(6).unique()  # doctest: +SKIP
        array([1.])
    """
    bm = data.benchmark().copy()
    bm.index = data.to_month_end(bm.index)
    months = data.score_months()
    w = bm.reindex(index=months[months >= config.BUILD_START]).fillna(0.0)
    return w.div(w.sum(axis=1), axis=0)


def _evaluate(name: str) -> tuple[str, Evaluation]:
    """1 つのポートフォリオを評価する（子プロセス用。ウェイトは fork で引き継ぐ）。"""
    ev = evaluate(_W[name], name, check=False)
    return name, Evaluation(ev.name, ev.metrics, ev.monthly, {}, pd.DataFrame())


def evaluate_unchecked(ws: dict[str, pd.DataFrame]) -> dict[str, Evaluation]:
    """上限の確認をせずに、並列で評価する。

    Args:
        ws (dict[str, pd.DataFrame]): 名前 → ウェイト。

    Returns:
        dict[str, Evaluation]: 名前 → 評価。

    Examples:
        >>> evaluate_unchecked({"a": w})["a"].metrics["dev_impact"]  # doctest: +SKIP
    """
    data.universe(), data.benchmark(), data.returns("rtn"), data.fx()
    _W.clear()
    _W.update(ws)
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as ex:
        return dict(ex.map(_evaluate, ws))


def main() -> None:
    """近い設定・中身の無い袖・薄めただけの t032 を、t032 と t062 と並べる。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    s = load_scores()["t014"]
    coffee_inputs()
    tasks = {
        "S": ((lambda x: sleeve_build(x, 3)), s),
        "O": (impact_build, s),
        "O_lam8": ((lambda x: impact_build(x, ImpactSpec(lam=8.0))), s),
        "O_ic008": ((lambda x: impact_build(x, ImpactSpec(ic=0.08))), s),
        "C": ((lambda _: coffee_build()), s),
        "C_low": ((lambda _: coffee_build(q_min=0.12, g_min=8.0)), s),
        "C_high": ((lambda _: coffee_build(q_min=0.18, g_min=12.0)), s),
    }
    p = {k: w for k, (w, _) in build_many(tasks).items()}
    p["I"] = index_weights()
    recipes = {
        "t032": ("S",),
        "t062": ("S", "O", "C"),
        "coffee_12_8": ("S", "O", "C_low"),
        "coffee_18_12": ("S", "O", "C_high"),
        "opt_lam8": ("S", "O_lam8", "C"),
        "opt_ic008": ("S", "O_ic008", "C"),
        "index_for_coffee": ("S", "O", "I"),
        "index_for_opt": ("S", "I", "C"),
        "index_for_t032": ("I", "O", "C"),
        "t032_two_thirds": ("S", "S", "I"),
        "t032_one_third": ("S", "I", "I"),
    }
    ws = {k: combine_sleeves([p[x] for x in r]) for k, r in recipes.items()}
    check_saved("t032", ws["t032"])
    check_saved("t062", ws["t062"])
    ev = evaluate_unchecked(ws)
    net = {k: net_monthly(e) for k, e in ev.items()}
    rows = {}
    for k, e in ev.items():
        m = e.metrics
        row = {
            "gross": m["dev_at_excess_rs"],
            "impact": m["dev_impact"],
            "net250": m["dev_at_excess_rs"] - m["dev_impact"],
            "te": m["dev_te"],
            "turnover": m["dev_turnover"],
        }
        for base in ("t032", "t032_two_thirds", "index_for_coffee"):
            if k == base:
                continue
            d = compare_monthly(net[k], net[base], "at_excess_net")
            row[f"vs_{base}"] = d["dev_diff_parent_net"]
            row[f"vs_{base}_t"] = d["dev_diff_parent_net_t"]
            row[f"vs_{base}_wins"] = d["dev_sub_wins_net"]
        rows[k] = row
    table = pd.DataFrame(rows).T
    table.to_csv(OUT / "neighbors.csv", float_format="%.4f")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
