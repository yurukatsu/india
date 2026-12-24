"""第 2 ラウンドの最終候補（i007 の本命 = 構造の軸）を封印期間で評価する（封印期間を見るのは 4 回目）。

候補は封印を解く前に、計画（``PLAN_round2.md`` の §4）と開発期間の結果だけで決めた（``final/README.md`` の
「第 2 ラウンド」の事前の宣言）。部品のシグナルを全期間で作り直し、次の 3 つを確かめてから記録する。

1. 部品の一覧が封印中と同じ。
2. 開発期間のウェイトが、封印中に保存したウェイト（``i007_structure_axis/output/weights.pkl``）と一致する。
3. 開発期間の税後超過が封印中の値と一致する（i007 4.6527、ユニバース等ウェイト 1.2799）。

主に見る値は、同じ月どうしの「i007 − ユニバース等ウェイト」の税後超過の差。副に、合成スコアの単独の物差し
（:mod:`auto_research_india.common.standalone`）での封印期間の Q5 − EW。記録の後に、部品ごとの封印期間の Q5 − EW を
診断として出す（候補の選び直しには使わない）。

出力（``final/output/``）: ``round2_holdout.csv``・``round2_diff_vs_ew.csv``・``round2_yearly.csv``・
``round2_standalone.csv``・``round2_components.csv``。

実行: ``uv run python -m auto_research_india.final.holdout_round2``（20 分ほど）。封印を解くのは、このように直接
実行したときだけ（import しただけでは解かない。実行の後に、doctest などで import しても封印期間のデータを読まない
よう直した。計算は同じ）。
"""

from __future__ import annotations

import dataclasses
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config
from auto_research.common.evaluate import (
    compare_monthly,
    evaluate_many,
    ls_reference,
    metrics_frame,
    record,
)
from auto_research.common.portfolio import run_builder
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import ARI_DIR, RESULTS_CSV, trial_monthly
from auto_research_india.i007_structure_axis.run import components

OUT = Path(__file__).resolve().parent / "output"
#: i007 のフォルダ
I007 = ARI_DIR / "i007_structure_axis"
#: 封印中に記録した開発期間の税後超過（一致の確認に使う）
SEALED_DEV: dict[str, float] = {"i007": 4.6527, "universe_ew": 1.2799}


def diff_stats(
    a: pd.Series, b: pd.Series, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, float]:
    """同じ月どうしの差 ``a − b`` の平均（%/年）・NW t・月数。

    Args:
        a (pd.Series): 月次の税後超過。
        b (pd.Series): 比べる相手の月次の税後超過。
        start (pd.Timestamp): 最初のスコア月。
        end (pd.Timestamp): 最後のスコア月。

    Returns:
        dict[str, float]: ``diff``・``diff_t``・``n``。

    Examples:
        >>> idx = pd.date_range("2022-01-31", periods=6, freq="M")
        >>> a = pd.Series([0.01, 0.02, 0.0, 0.01, 0.03, 0.01], index=idx)
        >>> b = pd.Series(0.0, index=idx)
        >>> round(diff_stats(a, b, idx[0], idx[-1])["diff"], 2)
        16.0
    """
    d = (a - b).loc[start:end].dropna()
    return {
        "diff": float(d.mean() * 1200),
        "diff_t": float(newey_west_t(d, config.NW_LAGS)) if len(d) > 2 else np.nan,
        "n": float(len(d)),
    }


def sealed_components() -> list[str]:
    """封印中に i007 が選んだ本命の部品（``components.csv`` の ``in_main``）。

    Returns:
        list[str]: シグナル名。

    Examples:
        >>> len(sealed_components())  # doctest: +SKIP
        10
    """
    c = pd.read_csv(I007 / "output" / "components.csv", index_col=0)
    return list(c.index[c["in_main"].astype(bool)])


def weight_gap(w: pd.DataFrame, sealed: pd.DataFrame) -> float:
    """封印中のウェイトとの、封印中の月での最大のずれ。

    Args:
        w (pd.DataFrame): 作り直したウェイト（全期間）。
        sealed (pd.DataFrame): 封印中に保存したウェイト。

    Returns:
        float: 最大の絶対差。

    Examples:
        >>> idx = pd.to_datetime(["2021-11-30", "2021-12-31"])
        >>> s = pd.DataFrame({"a": [0.5, 0.5], "b": [0.5, 0.5]}, index=idx)
        >>> w = s.reindex(idx.append(pd.to_datetime(["2022-01-31"]))).fillna(0.2)
        >>> weight_gap(w, s)
        0.0
    """
    cols = w.columns.union(sealed.columns)
    a = w.reindex(index=sealed.index, columns=cols).fillna(0.0)
    b = sealed.reindex(columns=cols).fillna(0.0)
    return float((a - b).abs().to_numpy().max())


def main() -> None:
    """i007 の本命を封印期間で評価して記録する。

    Returns:
        None

    Raises:
        RuntimeError: 部品・ウェイト・開発期間の値が封印中と一致しないとき（何も記録しない）。
    """
    warnings.simplefilter("ignore")
    assert config.unsealed()
    # auto_research の封印期間の評価の部品。import すると封印が解ける（その副作用があるので、ここで読む）
    from auto_research.final.holdout import KEYS, yearly_excess

    OUT.mkdir(parents=True, exist_ok=True)

    # 1. 部品の一覧
    table = axis.load_scans()
    comps, _ = components(table)
    expect = sealed_components()
    print(f"部品（解除後）: {comps['main']}")
    if sorted(comps["main"]) != sorted(expect):
        raise RuntimeError(f"部品が封印中と違う: {comps['main']} vs {expect}")

    # 2. 開発期間のウェイト
    score = axis.composite(comps["main"], table)
    w = sa.topq_weights(score, exit=sa.HY_EXIT)
    gap_w = weight_gap(w, pd.read_pickle(I007 / "output" / "weights.pkl"))
    print(f"開発期間のウェイトの最大のずれ: {gap_w:.2e}")
    if gap_w > 1e-9:
        raise RuntimeError("開発期間のウェイトが封印中と一致しない（リークの疑い）。")

    # 3. 開発期間の税後超過
    weights = {
        "i007": w,
        "universe_ew": run_builder(lambda s: pd.Series(1.0, index=s.members)),
    }
    evals = evaluate_many(weights, n_jobs=2)
    gap = {k: evals[k].metrics["dev_at_excess"] - v for k, v in SEALED_DEV.items()}
    print(f"開発期間の税後超過の差（解除後 − 封印中）: {gap}")
    if any(abs(v) > 1e-3 for v in gap.values()):
        raise RuntimeError("開発期間が封印中と一致しない（リークの疑い）。記録しない。")

    # 主な表
    keys = [f"dev_{k}" for k in KEYS] + [f"h_{k}" for k in KEYS]
    keys += ["dev_at_excess_rs", "h_at_excess_rs"]
    tab = metrics_frame(evals, [k for k in keys if k in evals["i007"].metrics])
    ref = OUT / "holdout.csv"
    if ref.exists():
        r1 = pd.read_csv(ref, index_col=0)
        tab = pd.concat([tab, r1.loc[r1.index.isin(["t014", "i003"])]], axis=0)
    tab.round(4).to_csv(OUT / "round2_holdout.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tab[[c for c in tab.columns if c.startswith("h_")]].round(2).to_string())

    a, b = evals["i007"].monthly, evals["universe_ew"].monthly
    rows = {}
    for col in ("at_excess", "at_excess_rs"):
        if col in a.columns and col in b.columns:
            for label, s, e in (
                ("dev", config.EVAL_START, config.DEV_END),
                ("holdout", config.HOLDOUT_START, config.HOLDOUT_END),
            ):
                rows[f"{label}_{col}"] = diff_stats(a[col], b[col], s, e)
    diff = pd.DataFrame(rows).T
    diff.round(4).to_csv(OUT / "round2_diff_vs_ew.csv")
    print(diff.round(2).to_string())

    yearly = yearly_excess(evals)
    yearly["i007_minus_ew"] = yearly["i007"] - yearly["universe_ew"]
    yearly.round(2).to_csv(OUT / "round2_yearly.csv")
    print(yearly.round(2).to_string())

    # 記録（h_* の列）
    ev = evals["i007"]
    ev.metrics.update(ls_reference(score))
    base = trial_monthly("i000")
    ev.metrics.update(compare_monthly(ev.monthly, base))
    ev.metrics.update(compare_monthly(ev.monthly, base, "at_excess_rs"))
    res = pd.read_csv(RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    r = res.loc["i007"]
    record("i007", r["name"], r["parent"], r["summary"], ev)
    print("results.csv の i007 に h_* 列を記録")

    # 副: 単独の物差し（合成スコア）
    tab_s, _ = sa.scan(
        [sa.Spec("axis:main", "axis", score, 1, "rank", "構造の軸（i007 の本命）")],
        n_jobs=1,
    )
    saved = pd.read_csv(I007 / "output" / "standalone.csv", index_col=0)
    print(
        "単独の物差しの開発期間の Q5 − EW（解除後 / 封印中）: "
        f"{tab_s.loc['axis:main', 'dev_q5_ew']:.4f} / {saved.loc['axis:main', 'dev_q5_ew']:.4f}"
    )
    tab_s.to_csv(OUT / "round2_standalone.csv")
    cols = [
        c
        for c in tab_s.columns
        if c.startswith(("dev_q5_ew", "h_q5_ew", "h_lo_", "h_hy_", "h_n_months"))
    ]
    print(tab_s[cols].T.round(2).to_string())

    # 診断: 部品ごとの封印期間の Q5 − EW（記録の後。選び直しには使わない）
    specs = [dataclasses.replace(axis.spec_of(n, table), lo=False) for n in expect]
    tab_c, _ = sa.scan(specs, n_jobs=2)
    keep = [
        "kind",
        "sign",
        "dev_q5_ew",
        "dev_q5_ew_t",
        "h_n_months",
        "h_q5_ew",
        "h_q5_ew_t",
        "h_q5_ew_sec",
        "h_q5_ew_size",
    ]
    comp = tab_c[[c for c in keep if c in tab_c.columns]].copy()
    comp["dev_q5_ew_saved"] = table.loc[comp.index, "dev_q5_ew"]
    comp.to_csv(OUT / "round2_components.csv")
    print(comp.round(2).to_string())


if __name__ == "__main__":
    # 封印を解くのは、このファイルを直接実行したときだけ（import しただけでは解かない）
    os.environ["AUTO_RESEARCH_UNSEAL"] = "1"
    main()
