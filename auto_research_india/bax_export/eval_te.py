"""推定 TE の上限を 3・5・7% に変えた最適化の比較（``two_axis_s_r3`` と ``comp_ew``、計 6 本）。

6 本の条件は推定 TE の上限（``target_omega``）だけが違う（このスクリプトが確かめる）。5% の 2 本は :mod:`eval_bax` で評価したもの。
期間・税・t の決め方は :mod:`eval_bax` と同じ。

出力（``output/``）: ``te_summary.csv``（期間 × 版の指標）、``te_diff.csv``（同じ TE での二軸 + S − ``comp_ew`` の対の差）、
``te_attribution.csv``（要因ごとの寄与とリスク）、``te_constraints.csv``（制約の張り付きとスタイルの傾き）、
``te_monthly.csv``（月次の超過）

実行: ``uv run python -m auto_research_india.bax_export.eval_te``
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from alphaeval import InputStore, india_tax_schedule
from alphaeval.bax import (
    BaxOutput,
    evaluate_bax,
    factor_attribution,
    risk_decomposition,
)
from alphaeval.bax.evaluate import active_factor_exposures
from auto_research_india.bax_export.eval_bax import (
    BASE,
    NEW,
    OUT,
    PERIODS,
    RISK_MODEL,
    ROOT,
    ann,
    attribution_stats,
    differing_params,
    paired_diff,
    summary_row,
)

TES: tuple[int, ...] = (3, 5, 7)
#: スタイルのファクター ID（傾きと寄与を出すもの）
STYLES: dict[str, int] = {"momentum": 113, "size": 116}


def run_dir(score: str, te: int) -> str:
    """出力フォルダの名前（5% は接尾辞なし）。

    Args:
        score (str): スコア名。
        te (int): 推定 TE の上限（%）。

    Returns:
        str: ``bax/output`` の下のフォルダ名。

    Examples:
        >>> run_dir("comp_ew", 5), run_dir("comp_ew", 7)
        ('comp_ew', 'comp_ew_TE_7')
    """
    return score if te == 5 else f"{score}_TE_{te}"


def evaluate_run(folder: str) -> dict[str, object]:
    """1 本の最適化を評価する。

    Args:
        folder (str): ``bax/output`` の下のフォルダ名。

    Returns:
        dict[str, object]: ``summary``・``attribution``（期間ごとの行のリスト）、``constraints``（1 行）、
        ``monthly``（月次の超過、列 ``gross``・``net``・``after_tax``）、``styles``（月次のスタイルの傾き、BM との差）、
        ``style_contrib``（スタイルごとの月次の寄与）、``rot``（月次の片道回転率、最初の構築を除く）、
        ``gains``（月次の税、短期・長期の実現益、その月に全部売った場合の税 ``liquidation``）。

    Examples:
        >>> evaluate_run("comp_ew_TE_3")["summary"][0]["net"]  # doctest: +SKIP
    """
    warnings.simplefilter("ignore")
    o = BaxOutput(ROOT / "bax" / "output" / folder)
    te, rot_cap = float(o.params["target_omega"]), float(o.params["cs_rot"])
    store = InputStore(ROOT / "input" / "msci_india_imi")
    r = evaluate_bax(
        o,
        tax_schedule=india_tax_schedule("trust"),
        tax_returns=store.returns(RISK_MODEL, "rtn"),
        burn_in=12,
    )
    fl = store.factor_list(RISK_MODEL)
    groups, per_factor = factor_attribution(o, store.factor_return(RISK_MODEL), fl)
    groups = groups.dropna(subset=["excess_gross"])
    rd = risk_decomposition(o, lambda d: store.factor_covariance(RISK_MODEL, d), fl)
    rd.index = rd.index + pd.offsets.MonthEnd(1)  # 前月末の推定をリターン月に
    om, rd = rd["omega"], rd.filter(like="share_")
    rd.columns = [c.removeprefix("share_") for c in rd.columns]

    summary, attribution = [], []
    for p, (a, b) in PERIODS.items():
        summary.append({"period": p, **summary_row(r, a, b)})
        st = attribution_stats(groups.loc[a:b], rd.loc[a:b], om.loc[a:b])
        for name, i in STYLES.items():
            st.loc[f"style_{name}", "ann"] = ann(per_factor[i].loc[a:b])
        attribution += [
            {"period": p, "group": g, **v} for g, v in st.T.to_dict().items()
        ]
    obj, perf, ind = o.objective(), o.performance(), r.exposures["industry"]
    exp = active_factor_exposures(o, fl)
    styles = [i for i in exp.columns if 101 <= i <= 116]
    constraints = {
        "omega_at_cap": (obj["omega"].iloc[1:] >= te / 100 - 1e-4).mean(),
        "rot_at_cap": (perf["rot"].iloc[1:] >= rot_cap - 1e-4).mean(),
        "industry_at_bound": (ind["at_lower"] + ind["at_upper"]).sum(),
        "names_at_upper": r.holdings["n_at_upper"].mean(),
        "names_at_lower": r.holdings["n_at_lower"].mean(),
        "top10_weight": r.holdings["top10_weight"].mean() * 100,
        "alpha_score": r.holdings["alpha_weighted"].mean(),
        **{f"exp_{k}": exp[i].mean() for k, i in STYLES.items()},
    }
    t = r.table.dropna(subset=["fund"])
    monthly = pd.DataFrame(
        {
            "gross": t["excess_gross"],
            "net": t["excess"],
            "after_tax": r.tax_table["excess_after_tax"],
        }
    )
    return {
        "summary": summary,
        "attribution": attribution,
        "constraints": constraints,
        "monthly": monthly,
        "styles": exp[styles],
        "style_contrib": per_factor[styles],
        "rot": perf["rot"].iloc[1:],
        "gains": r.tax_table[["tax", "gain_short", "gain_long"]].assign(
            liquidation=r.tax.monthly["liquidation_tax"] / r.tax.monthly["value"]
        ),
    }


def main() -> None:
    """6 本を評価して ``output/te_*.csv`` に書く。"""
    keys = [(s, te) for s in (NEW, BASE) for te in TES]
    params = {k: BaxOutput(ROOT / "bax" / "output" / run_dir(*k)).params for k in keys}
    for k in keys:
        bad = differing_params(params[k], params[NEW, 5])
        if bad and set(bad) != {"target_omega"}:
            raise ValueError(f"{k}: 推定 TE の上限のほかにも条件が違う: {bad}")
        if float(params[k]["target_omega"]) != k[1]:
            raise ValueError(f"{k}: target_omega = {params[k]['target_omega']}")
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(
            zip(keys, ex.map(evaluate_run, [run_dir(*k) for k in keys]), strict=True)
        )
    tag = {k: {"score": k[0], "te_cap": k[1]} for k in keys}

    for f in ("summary", "attribution"):
        pd.DataFrame([{**tag[k], **x} for k in keys for x in res[k][f]]).to_csv(
            OUT / f"te_{f}.csv", index=False
        )
    pd.DataFrame([{**tag[k], **res[k]["constraints"]} for k in keys]).to_csv(
        OUT / "te_constraints.csv", index=False
    )
    m = pd.concat({f"{s}|{te}": res[s, te]["monthly"] for s, te in keys}, axis=1)
    m.to_csv(OUT / "te_monthly.csv")
    rows = []
    for te in TES:
        for p, (a, b) in PERIODS.items():
            for kind in ("gross", "net", "after_tax"):
                x, y = (m[f"{s}|{te}", kind].loc[a:b] for s in (NEW, BASE))
                rows.append(
                    {"te_cap": te, "period": p, "kind": kind, **paired_diff(x, y)}
                )
    pd.DataFrame(rows).to_csv(OUT / "te_diff.csv", index=False)


if __name__ == "__main__":
    main()
