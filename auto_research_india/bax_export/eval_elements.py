"""要素ごと・5 分位版の最適化の評価（最終の設定 = 推定 TE 5%・スタイル ±1σ・回転率 5%/月、計 8 本）。

``two_axis_s_r3``・``comp_ew`` と、要素 5 本（``sleeve_d``・``sleeve_a_fill``・``sleeve_b``・``axis_s_r3``・``axis_bs_r3``）、
5 分位に離散化した ``two_axis_s_r3_q5`` を、同じ条件で比べる。アルファのほかの条件が同じことはこのスクリプトが確かめる。
期間・税・t の決め方は :mod:`eval_bax` と同じ。結果の読み方は、見る前に ``README.md`` の「要素ごとのスコア」
「5 分位に離散化したスコア」に書いたもの。

出力（``output/``）: ``elem_summary.csv``（期間 × スコアの指標）、``elem_diff.csv``（対の差）、``elem_attribution.csv``
（要因ごとの寄与とリスク）、``elem_attribution_yearly.csv``（年別の寄与）、``elem_constraints.csv``（制約の張り付き）、
``elem_exposures.csv``（スタイルと業種の傾きと寄与）、``elem_monthly.csv``（月次の超過）、``elem_groups.csv``（国営企業などの持ち高と寄与）、
``elem_overlap.csv``（保有の重なりの平均）、``elem_corr.csv``（コスト後の月次の超過の相関）

実行: ``uv run python -m auto_research_india.bax_export.eval_elements``
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from alphaeval import InputStore
from alphaeval.bax import BaxOutput, factor_attribution
from alphaeval.bax.evaluate import active_factor_exposures
from auto_research_india.bax_export.eval_bax import (
    BASE,
    GROUPS,
    NEW,
    OUT,
    PERIODS,
    RISK_MODEL,
    ROOT,
    ann,
    differing_params,
    paired_diff,
)
from auto_research_india.bax_export.eval_final import group_active
from auto_research_india.bax_export.eval_rot import gain_row
from auto_research_india.bax_export.eval_rsk import style_table
from auto_research_india.bax_export.eval_te import evaluate_run

SUFFIX: str = "_RSK_1_TO_5"
ELEMENTS: tuple[str, ...] = (
    "sleeve_d",
    "sleeve_a_fill",
    "sleeve_b",
    "axis_s_r3",
    "axis_bs_r3",
)
DISCRETE: str = f"{NEW}_q5"
SCORES: tuple[str, ...] = (NEW, BASE, *ELEMENTS, DISCRETE)
#: 比べる対（名前 → （引かれる方, 引く方））
PAIRS: dict[str, tuple[str, str]] = {
    "r3 - comp_ew": (NEW, BASE),
    "axis_bs - sleeve_b": ("axis_bs_r3", "sleeve_b"),
    **{f"r3 - {n}": (NEW, n) for n in ELEMENTS},
    "q5 - r3": (DISCRETE, NEW),
}


def exposures(folder: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """スタイルと業種の傾き（BM との差）と、要因ごとの月次の寄与。

    Args:
        folder (str): ``bax/output`` の下のフォルダ名。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 傾き（リターン月 × ファクター ID。前月末の値）、
        ファクターごとの寄与（同じ形、小数）、要因のグループごとの寄与（リターン月 × :data:`GROUPS` と ``excess_gross``）。

    Examples:
        >>> exposures("comp_ew")[0][116].mean()  # doctest: +SKIP
    """
    warnings.simplefilter("ignore")
    o = BaxOutput(ROOT / "bax" / "output" / folder)
    store = InputStore(ROOT / "input" / "msci_india_imi")
    fl = store.factor_list(RISK_MODEL)
    exp = active_factor_exposures(o, fl)
    exp.index = exp.index + pd.offsets.MonthEnd(1)
    groups, per_factor = factor_attribution(o, store.factor_return(RISK_MODEL), fl)
    return exp, per_factor, groups.dropna(subset=["excess_gross"])


def overlap_matrix(folders: dict[str, str]) -> pd.DataFrame:
    """保有の重なり（``Σ min(w_a, w_b)``）の全期間の平均を、全部の組み合わせで出す。

    Args:
        folders (dict[str, str]): 名前 → ``bax/output`` の下のフォルダ名。

    Returns:
        pd.DataFrame: 名前 × 名前（対角は 1）。

    Examples:
        >>> overlap_matrix({"a": "comp_ew"}).loc["a", "a"].round(2)  # doctest: +SKIP
        1.0
    """
    w = {
        n: BaxOutput(ROOT / "bax" / "output" / f).holdings_panel("wgt_o").fillna(0.0)
        for n, f in folders.items()
    }
    names = sorted(set().union(*(x.columns for x in w.values())))
    a = {n: x.reindex(columns=names, fill_value=0.0).to_numpy() for n, x in w.items()}
    return pd.DataFrame(
        {m: {n: float(np.minimum(a[n], a[m]).sum(axis=1).mean()) for n in a} for m in a}
    )


def main() -> None:
    """8 本を評価して ``output/elem_*.csv`` に書く。"""
    folder = {n: n + SUFFIX for n in SCORES}
    params = {
        n: BaxOutput(ROOT / "bax" / "output" / f).params for n, f in folder.items()
    }
    for n, p in params.items():
        if bad := differing_params(p, params[NEW]):
            raise ValueError(f"{n}: アルファのほかにも条件が違う: {bad}")
    with ProcessPoolExecutor(max_workers=5) as ex:
        runs = {n: ex.submit(evaluate_run, f) for n, f in folder.items()}
        exps = {n: ex.submit(exposures, f) for n, f in folder.items()}
        grps = {n: ex.submit(group_active, f) for n, f in folder.items()}
        ov = ex.submit(overlap_matrix, folder)
        res = {n: x.result() for n, x in runs.items()}
        exps = {n: x.result() for n, x in exps.items()}
        ov.result().to_csv(OUT / "elem_overlap.csv")
        pd.concat({n: x.result() for n, x in grps.items()}, axis=1).to_csv(
            OUT / "elem_groups.csv"
        )

    pd.DataFrame(
        [
            {
                "score": n,
                **x,
                **gain_row(r["gains"].loc[slice(*PERIODS[x["period"]])]),
            }
            for n, r in res.items()
            for x in r["summary"]
        ]
    ).to_csv(OUT / "elem_summary.csv", index=False)
    pd.DataFrame(
        [{"score": n, **x} for n, r in res.items() for x in r["attribution"]]
    ).to_csv(OUT / "elem_attribution.csv", index=False)
    pd.DataFrame([{"score": n, **r["constraints"]} for n, r in res.items()]).to_csv(
        OUT / "elem_constraints.csv", index=False
    )

    fl = InputStore(ROOT / "input" / "msci_india_imi").factor_list(RISK_MODEL)
    label = fl.drop_duplicates("id").set_index("id")["name"]
    rows, years = [], {}
    for n, (exp, per_factor, groups) in exps.items():
        years[n] = groups.groupby(groups.index.year)[[*GROUPS, "excess_gross"]].sum()
        for kind, lo, hi, bound in (
            ("style", 101, 116, 1.0),
            ("industry", 201, 299, 0.03),
        ):
            ids = [i for i in exp.columns if lo <= i <= hi]
            for p, (a, b) in PERIODS.items():
                t = style_table(exp[ids].loc[a:b], per_factor[ids].loc[a:b], bound)
                t.insert(0, "factor", label.reindex(t.index))
                rows.append(
                    t.rename_axis("id")
                    .reset_index()
                    .assign(score=n, period=p, kind=kind)
                )
    pd.concat(rows).to_csv(OUT / "elem_exposures.csv", index=False)
    (pd.concat(years, names=["score", "year"]) * 100).to_csv(
        OUT / "elem_attribution_yearly.csv"
    )

    m = pd.concat({n: r["monthly"] for n, r in res.items()}, axis=1)
    m.to_csv(OUT / "elem_monthly.csv")
    m.xs("net", axis=1, level=1).corr().to_csv(OUT / "elem_corr.csv")
    pd.DataFrame(
        [
            {
                "pair": name,
                "period": p,
                "kind": kind,
                **paired_diff(m[x, kind].loc[a:b], m[y, kind].loc[a:b]),
            }
            for name, (x, y) in PAIRS.items()
            for p, (a, b) in PERIODS.items()
            for kind in ("gross", "net", "after_tax")
        ]
    ).to_csv(OUT / "elem_diff.csv", index=False)
    for n, r in res.items():
        print(n, {x["period"]: round(x["after_tax"], 2) for x in r["summary"]})
        assert abs(ann(m[n, "net"]) - r["summary"][0]["net"]) < 1e-9


if __name__ == "__main__":
    main()
