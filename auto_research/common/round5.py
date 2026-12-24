"""第 5 ラウンドの共通の手順: 10 スコア（t014 と 9 スコア）での組み立て・評価・採用の判定。

各トライの ``run.py`` は、組み方（スコア → ウェイト）を渡すだけにする。比べる相手は、同じスコアを
t014 の組み方（:func:`auto_research.common.taxbuild.tax_build` の既定）で組み直したもの。t014 は保存済みの
ウェイトと完全に一致することを確かめてから使う。

Examples:
    >>> from auto_research.common.round5 import PANEL
    >>> len(PANEL)
    9
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data, ml
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    drifted_weights,
    evaluate_many,
    impact_series,
)
from auto_research.common.taxbuild import tax_build

#: 規則がスコアに依らないことを確かめる 9 スコア（第 4 ラウンドと同じ）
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
#: 族 (a): 9 スコアのうち差が正であるべき数
MIN_WINS = 7
#: 族 (c): 差の下限（%/年）
CAP_FLOOR = -0.30
#: 族 (c): インパクト控除後の差の NW t の下限
CAP_NET_T = 2.0
#: 族 (c): インパクト控除後が改善すべきスコアの数
CAP_NET_WINS = 8
#: インパクトの確認の運用額（USD）
AUM_CHECK = 50e6
#: 結果の表に出す指標
KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_at_excess_rs_liq",
    "dev_at_excess",
    "dev_pretax_excess",
    "dev_tax_drag_rs",
    "dev_cost_drag",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_n_hold",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
]

Builder = Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]


def forbid_training() -> None:
    """学習のキャッシュが無いときに LightGBM を黙って学習し始めないよう、学習の関数を差し替える。

    Returns:
        None

    Examples:
        >>> forbid_training()  # doctest: +SKIP
    """

    def _no_training(*args: object, **kwargs: object) -> pd.DataFrame:
        raise RuntimeError("学習スコアのキャッシュが無い（第 5 ラウンドは学習しない）")

    ml.walkforward = _no_training  # type: ignore[assignment]


def load_scores() -> dict[str, pd.DataFrame]:
    """t014 の本命スコアと 9 スコア。

    Returns:
        dict[str, pd.DataFrame]: ``"t014"`` と :data:`PANEL` の各トライ ID → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(load_scores())[:2]  # doctest: +SKIP
        ['t002', 't004']
    """
    t014 = importlib.import_module("auto_research.t014_linear_tree_blend.run")
    t023 = importlib.import_module("auto_research.t023_rank_weight.run")
    panel = t023.check_scores()
    return {"t014": t014.scores()["main"], **{k: panel[k] for k in PANEL}}


def check_base(weights: pd.DataFrame) -> float:
    """t014 の組み直しが保存済みのウェイトと一致するかを確かめる（差の最大値を返し、ずれていれば例外）。

    Args:
        weights (pd.DataFrame): :func:`tax_build` の既定で t014 のスコアから組んだウェイト。

    Returns:
        float: 保存済みとの差の絶対値の最大。

    Raises:
        AssertionError: 差が 1e-12 を超えるとき。

    Examples:
        >>> check_base(tax_build(score)[0])  # doctest: +SKIP
        0.0
    """
    hits = sorted(config.AR_DIR.glob("t014_*/output/weights.pkl"))
    saved = pd.read_pickle(hits[0])
    cols = saved.columns.union(weights.columns)
    a = saved.reindex(columns=cols, fill_value=0.0)
    b = weights.reindex(index=saved.index, columns=cols).fillna(0.0)
    gap = float((a - b).abs().to_numpy().max())
    assert gap <= 1e-12, f"t014 の組み直しが保存済みと一致しない（差 {gap}）"
    return gap


def impact_at(weights: pd.DataFrame, aum: float) -> pd.Series:
    """運用額 ``aum`` のときのインパクト（純資産比、スコア月 × 1）。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト。
        aum (float): 運用額（USD）。

    Returns:
        pd.Series: スコア月 → インパクト。

    Examples:
        >>> impact_at(w, 50e6).mean() > 0  # doctest: +SKIP
        True
    """
    pre = drifted_weights(weights, data.returns("rtn"))
    return impact_series(weights, pre, aum_usd=aum)["impact"]


def paired(
    new: Evaluation,
    base: Evaluation,
    w_new: pd.DataFrame,
    w_base: pd.DataFrame,
) -> dict[str, float]:
    """同じ月どうしの差をまとめる（切り捨てた台帳・従来の台帳・5,000 万ドルと 2.5 億ドルのインパクト控除後）。

    Args:
        new (Evaluation): 規則を当てた評価。
        base (Evaluation): 比べる相手の評価。
        w_new (pd.DataFrame): 規則を当てたウェイト。
        w_base (pd.DataFrame): 比べる相手のウェイト。

    Returns:
        dict[str, float]: ``diff``・``diff_t``・``wins``（切り捨てた台帳）、``diff_legacy``・``diff_legacy_t``、
        ``diff_liq``（期末に全部売った税を引いた差）、``diff_net50``（5,000 万ドルのインパクト控除後）、
        ``diff_net250``・``diff_net250_t``・``wins_net250``（2.5 億ドル）、``impact250_new``・``impact250_base``。

    Examples:
        >>> paired(ev_new, ev_base, w_new, w_base)["diff"]  # doctest: +SKIP
    """
    rs = compare_monthly(new.monthly, base.monthly, "at_excess_rs")
    lg = compare_monthly(new.monthly, base.monthly)
    i_new = impact_at(w_new, AUM_CHECK).reindex(new.monthly.index)
    i_base = impact_at(w_base, AUM_CHECK).reindex(base.monthly.index)
    d50 = (new.monthly["at_excess_rs"] - i_new) - (
        base.monthly["at_excess_rs"] - i_base
    )
    d50 = d50.loc[config.EVAL_START : config.DEV_END]
    net = compare_monthly(
        new.monthly.assign(
            at_excess_rs_net=new.monthly["at_excess_rs"] - new.monthly["impact"]
        ),
        base.monthly.assign(
            at_excess_rs_net=base.monthly["at_excess_rs"] - base.monthly["impact"]
        ),
        "at_excess_rs_net",
    )
    return {
        "diff": rs["dev_diff_parent_rs"],
        "diff_t": rs["dev_diff_parent_rs_t"],
        "wins": rs["dev_sub_wins_rs"],
        "diff_legacy": lg["dev_diff_parent"],
        "diff_legacy_t": lg["dev_diff_parent_t"],
        "diff_liq": new.metrics["dev_at_excess_rs_liq"]
        - base.metrics["dev_at_excess_rs_liq"],
        "diff_net50": float(d50.mean() * 1200),
        "diff_net250": net["dev_diff_parent_rs_net"],
        "diff_net250_t": net["dev_diff_parent_rs_net_t"],
        "wins_net250": net["dev_sub_wins_rs_net"],
        "impact250_new": new.metrics["dev_impact"],
        "impact250_base": base.metrics["dev_impact"],
    }


def run_panel(
    builders: dict[str, Builder],
    scores: dict[str, pd.DataFrame],
    panel_builder: str = "main",
    n_jobs: int = 6,
    base_builder: Builder | None = None,
) -> tuple[dict[str, Evaluation], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """t014 に全部の組み方を、9 スコアに本命（``panel_builder``）と比べる相手を当てて評価する。

    Args:
        builders (dict[str, Builder]): 名前 → 組み方（スコア → (ウェイト, 記録)）。``"main"`` が本命。
        scores (dict[str, pd.DataFrame]): :func:`load_scores` の結果。
        panel_builder (str): 9 スコアに当てる組み方の名前。
        n_jobs (int): 評価の並列数。
        base_builder (Builder | None): 比べる相手の組み方。``None`` なら t014 の組み方（:func:`tax_build` の既定。
            t014 は保存済みのウェイトとの一致を確かめる）。第 6 ラウンドでは t032 の袖を相手にする。

    Returns:
        tuple: (評価、ウェイト、記録)。キーは ``"t014_base"``、``"t014_{名前}"``、``"{スコア}_base"``、
        ``"{スコア}_{panel_builder}"``。

    Examples:
        >>> evals, ws, logs = run_panel({"main": b}, load_scores())  # doctest: +SKIP
    """
    ws: dict[str, pd.DataFrame] = {}
    logs: dict[str, pd.DataFrame] = {}
    if base_builder is None:
        base14, _ = tax_build(scores["t014"])
        check_base(base14)
    else:
        base14, _ = base_builder(scores["t014"])
    ws["t014_base"] = base14
    for name, fn in builders.items():
        ws[f"t014_{name}"], logs[f"t014_{name}"] = fn(scores["t014"])
        print(f"built t014_{name}", flush=True)
    for k in PANEL:
        ws[f"{k}_base"], _ = (base_builder or tax_build)(scores[k])
        ws[f"{k}_{panel_builder}"], logs[f"{k}_{panel_builder}"] = builders[
            panel_builder
        ](scores[k])
        print(f"built {k}", flush=True)
    evals = evaluate_many(ws, n_jobs=n_jobs)
    return evals, ws, logs


def decide(
    evals: dict[str, Evaluation],
    ws: dict[str, pd.DataFrame],
    name: str = "main",
    capacity_fallback: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """採用の条件を判定する。

    Args:
        evals (dict[str, Evaluation]): :func:`run_panel` の評価。
        ws (dict[str, pd.DataFrame]): :func:`run_panel` のウェイト。
        name (str): 判定する組み方の名前。
        capacity_fallback (bool): 族 (a) を満たさないとき、族 (c) の容量の基準で判定するか。

    Returns:
        tuple[pd.DataFrame, dict[str, object]]: スコアごとの差の表（行 = t014 と 9 スコア）と、判定の結果
        （条件ごとの値と合否、``adopted``、``adopted_as``）。

    Examples:
        >>> table, verdict = decide(evals, ws)  # doctest: +SKIP
    """
    rows = {}
    for k in ("t014", *PANEL):
        new = f"{k}_{name}"
        base = f"{k}_base"
        rows[k] = {
            "base_rs": evals[base].metrics["dev_at_excess_rs"],
            "new_rs": evals[new].metrics["dev_at_excess_rs"],
            **paired(evals[new], evals[base], ws[new], ws[base]),
            "tax_base": evals[base].metrics["dev_tax_drag_rs"],
            "tax_new": evals[new].metrics["dev_tax_drag_rs"],
            "turnover_base": evals[base].metrics["dev_turnover"],
            "turnover_new": evals[new].metrics["dev_turnover"],
        }
    table = pd.DataFrame(rows).T.astype(float)
    me = table.loc["t014"]
    pan = table.loc[list(PANEL)]
    c1 = bool(me["diff"] > 0 and me["diff_t"] >= 1 and me["wins"] >= 2)
    wins = int((pan["diff"] > 0).sum())
    mean = float(pan["diff"].mean())
    c2 = bool(wins >= MIN_WINS and mean > 0)
    c3 = bool(me["diff_liq"] >= 0)
    c4 = bool(me["diff_net50"] >= 0)
    primary = c1 and c2 and c3 and c4
    verdict: dict[str, object] = {
        "c1_parent": c1,
        "diff": float(me["diff"]),
        "diff_t": float(me["diff_t"]),
        "wins": float(me["wins"]),
        "c2_panel": c2,
        "panel_wins": wins,
        "panel_mean": mean,
        "c3_liq": c3,
        "diff_liq": float(me["diff_liq"]),
        "c4_impact50": c4,
        "diff_net50": float(me["diff_net50"]),
        "primary": primary,
    }
    adopted_as = "main" if primary else "none"
    if capacity_fallback and not primary:
        f1 = bool(me["diff"] >= CAP_FLOOR and mean >= CAP_FLOOR)
        net_wins = int((pan["diff_net250"] > 0).sum())
        f2 = bool(
            me["diff_net250"] > 0
            and me["diff_net250_t"] >= CAP_NET_T
            and net_wins >= CAP_NET_WINS
        )
        verdict.update(
            {
                "f1_floor": f1,
                "f2_net250": f2,
                "diff_net250": float(me["diff_net250"]),
                "diff_net250_t": float(me["diff_net250_t"]),
                "panel_net250_wins": net_wins,
            }
        )
        if f1 and f2:
            adopted_as = "capacity_layer"
    verdict["adopted_as"] = adopted_as
    verdict["adopted"] = adopted_as != "none"
    return table, verdict


def write_decision(verdict: dict[str, object], path: Path) -> None:
    """判定の結果を ``decision.txt`` に書く（1 行 1 項目）。

    Args:
        verdict (dict[str, object]): :func:`decide` の判定。
        path (Path): 書き出し先。

    Returns:
        None

    Examples:
        >>> write_decision({"adopted": False}, Path("decision.txt"))  # doctest: +SKIP
    """
    lines = []
    for k, v in verdict.items():
        if isinstance(v, float) and not isinstance(v, bool):
            lines.append(f"{k}: {v:.4f}" if np.isfinite(v) else f"{k}: nan")
        else:
            lines.append(f"{k}: {v}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def variant_table(
    evals: dict[str, Evaluation], ws: dict[str, pd.DataFrame], names: list[str]
) -> pd.DataFrame:
    """t014 に当てた組み方（診断を含む）の指標と、t014 との差の表。

    Args:
        evals (dict[str, Evaluation]): :func:`run_panel` の評価。
        ws (dict[str, pd.DataFrame]): :func:`run_panel` のウェイト。
        names (list[str]): 組み方の名前。

    Returns:
        pd.DataFrame: 行 = ``t014_base`` と各組み方、列 = :data:`KEYS` と差。

    Examples:
        >>> variant_table(evals, ws, ["main", "diag_weight"])  # doctest: +SKIP
    """
    rows = {"t014_base": {k: evals["t014_base"].metrics.get(k, np.nan) for k in KEYS}}
    for n in names:
        key = f"t014_{n}"
        rows[key] = {
            **{k: evals[key].metrics.get(k, np.nan) for k in KEYS},
            **paired(evals[key], evals["t014_base"], ws[key], ws["t014_base"]),
        }
    return pd.DataFrame(rows).T.astype(float)
