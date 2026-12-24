"""最終の設定（推定 TE 5%・スタイル ±1σ・回転率 5%/月、念のため 7%/月）の確認。

``two_axis_s_r3`` と ``comp_ew`` の ±1σ の 4 本を評価し、±2σ の版（:mod:`eval_rot` の出力 ``rot_*.csv``）と比べる。
先に :mod:`eval_rot` を流しておく。判定の基準は、結果を見る前に ``README.md`` の「最終の設定の確認」に書いたもの（:func:`decide`）。

出力（``output/``）: ``final_summary.csv``（期間 × 版の指標）、``final_diff.csv``（対の差）、``final_attribution.csv``（要因ごとの寄与とリスク）、
``final_constraints.csv``（制約の張り付き）、``final_styles.csv``（スタイルごとの傾きと寄与）、``final_monthly.csv``（月次の超過）、
``final_overlap.csv``（±2σ の版との保有の重なり）、``final_groups.csv``（国営企業などの持ち高と寄与、BM との差）

実行: ``uv run python -m auto_research_india.bax_export.eval_final``
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from alphaeval import InputStore
from alphaeval.bax import BaxOutput
from auto_research_india.bax_export.eval_bax import (
    BASE,
    NEW,
    OUT,
    PERIODS,
    RISK_MODEL,
    ROOT,
    differing_params,
    group_flags,
    paired_diff,
)
from auto_research_india.bax_export.eval_rot import gain_row
from auto_research_india.bax_export.eval_rsk import overlap, style_table
from auto_research_india.bax_export.eval_te import evaluate_run

ROTS: tuple[int, ...] = (5, 7)
#: スタイルを ±2σ に戻す基準（%/年。税後の超過がこれより大きく下回ったとき）
STYLE_LOSS: float = 0.1


def decide(dev_after_tax: dict[tuple[int, int], float]) -> tuple[int, int]:
    """結果を見る前に決めた基準で、スタイルの制約と回転率の上限を選ぶ。

    Args:
        dev_after_tax (dict[tuple[int, int], float]): （スタイルの制約 σ, 回転率の上限 %/月）→ 開発期間の税後の超過（%/年）。

    Returns:
        tuple[int, int]: 選んだ（スタイルの制約 σ, 回転率の上限 %/月）。

    Examples:
        >>> decide({(1, 5): 6.4, (1, 7): 6.2, (2, 5): 6.44, (2, 7): 6.2})
        (1, 5)
    """
    rot = 7 if dev_after_tax[1, 7] > dev_after_tax[1, 5] else 5
    loss = dev_after_tax[2, rot] - dev_after_tax[1, rot]
    return (2 if loss > STYLE_LOSS else 1), rot


def group_active(folder: str) -> pd.DataFrame:
    """国営企業などの群の持ち高（BM との差）と、超過への寄与。

    Args:
        folder (str): ``bax/output`` の下のフォルダ名。

    Returns:
        pd.DataFrame: リターン月 × 列。``psu``・``mps`` は前月末のアクティブウェイトの合計（小数）、``psu_contribution``・
        ``mps_contribution`` はその月の寄与 ``Σ アクティブウェイト ×（銘柄のリターン − BM のリターン）``（小数）。

    Examples:
        >>> group_active("comp_ew")["psu"].max()  # doctest: +SKIP
    """
    o = BaxOutput(ROOT / "bax" / "output" / folder)
    aw, r = o.monthly_panels()
    rel = aw * r.sub(o.performance()["bm_rtn"].reindex(r.index), axis=0)
    # aw はリターン月の表で、ウェイトは前月末の値。フラグも前月末（リバランス日）のものを使う
    store = InputStore(ROOT / "input" / "msci_india_imi")
    flags = group_flags(store, aw.index - pd.offsets.MonthEnd(1))
    out = {}
    for g, f in flags.items():
        m = f.set_axis(aw.index).reindex(columns=aw.columns).fillna(False).astype(bool)
        out[g] = aw.where(m).sum(axis=1)
        out[f"{g}_contribution"] = rel.where(m).sum(axis=1)
    return pd.DataFrame(out)


def main() -> None:
    """±1σ の 4 本を評価し、±2σ の版と比べて ``output/final_*.csv`` に書く。"""
    keys = [(s, 1, r) for s in (NEW, BASE) for r in ROTS]
    folder = {(s, b, r): f"{s}_RSK_1_TO_{r}" for s, b, r in keys}
    base = BaxOutput(ROOT / "bax" / "output" / NEW).params
    for k in keys:
        p = BaxOutput(ROOT / "bax" / "output" / folder[k]).params
        bad = differing_params(p, base)
        if set(bad) != {"cs_rskidx_default", "cs_rot"}:
            raise ValueError(f"{k}: 想定と違う条件: {bad}")
        if (
            p["cs_rskidx_default"] != "-1,1"
            or abs(float(p["cs_rot"]) * 100 - k[2]) > 1e-9
        ):
            raise ValueError(f"{k}: {bad}")
    names = {k: "|".join(map(str, k)) for k in keys}
    with ProcessPoolExecutor(max_workers=4) as ex:
        done = ex.map(evaluate_run, [folder[k] for k in keys])
        ov = {
            names[k]: ex.submit(overlap, folder[k], f"{k[0]}_TO_{k[2]}") for k in keys
        }
        grp = {
            n: ex.submit(group_active, f)
            for n, f in {
                f"{NEW}|2|15": NEW,
                f"{BASE}|2|15": BASE,
                **{names[k]: folder[k] for k in keys},
            }.items()
        }
        res = dict(zip(keys, done, strict=True))
        pd.DataFrame({n: f.result() for n, f in ov.items()}).to_csv(
            OUT / "final_overlap.csv"
        )
        pd.concat({n: f.result() for n, f in grp.items()}, axis=1).to_csv(
            OUT / "final_groups.csv"
        )
    tag = {k: dict(zip(("score", "bound", "rot_cap"), k, strict=True)) for k in keys}

    # ±2σ の版は eval_rot の出力をそのまま使う
    old = pd.read_csv(OUT / "rot_summary.csv").merge(
        pd.read_csv(OUT / "rot_gains.csv"), on=["score", "rot_cap", "period"]
    )
    old.insert(1, "bound", 2)
    new = pd.DataFrame(
        [
            {
                **tag[k],
                **x,
                **gain_row(res[k]["gains"].loc[slice(*PERIODS[x["period"]])]),
            }
            for k in keys
            for x in res[k]["summary"]
        ]
    )
    summary = pd.concat([old, new], ignore_index=True)
    summary.to_csv(OUT / "final_summary.csv", index=False)
    pd.DataFrame([{**tag[k], **x} for k in keys for x in res[k]["attribution"]]).to_csv(
        OUT / "final_attribution.csv", index=False
    )
    pd.DataFrame([{**tag[k], **res[k]["constraints"]} for k in keys]).to_csv(
        OUT / "final_constraints.csv", index=False
    )
    fl = InputStore(ROOT / "input" / "msci_india_imi").factor_list(RISK_MODEL)
    rows = []
    for k in keys:
        for p, (a, b) in PERIODS.items():
            e = res[k]["styles"].copy()
            e.index = e.index + pd.offsets.MonthEnd(1)  # 前月末の値をリターン月に
            t = style_table(e.loc[a:b], res[k]["style_contrib"].loc[a:b], k[1])
            t.insert(0, "factor", fl.set_index("id")["name"].reindex(t.index))
            rows.append(t.rename_axis("id").reset_index().assign(**tag[k], period=p))
    pd.concat(rows).to_csv(OUT / "final_styles.csv", index=False)

    m2 = pd.read_csv(
        OUT / "rot_monthly.csv", header=[0, 1], index_col=0, parse_dates=True
    ).rename(columns=lambda c: c.replace("|", "|2|"), level=0)
    m1 = pd.concat({names[k]: res[k]["monthly"] for k in keys}, axis=1)
    m = pd.concat([m2, m1], axis=1)
    m.to_csv(OUT / "final_monthly.csv")
    pairs = {
        f"{s} {r}%: ±1σ − ±2σ": (f"{s}|1|{r}", f"{s}|2|{r}")
        for s in (NEW, BASE)
        for r in ROTS
    }
    pairs |= {f"{s} ±1σ: 5% − 7%": (f"{s}|1|5", f"{s}|1|7") for s in (NEW, BASE)}
    pairs |= {
        f"±1σ {r}%: r3 − comp_ew": (f"{NEW}|1|{r}", f"{BASE}|1|{r}") for r in ROTS
    }
    pairs["r3: 最終（±1σ・5%） − 最初（±2σ・15%）"] = (f"{NEW}|1|5", f"{NEW}|2|15")
    pairs["r3 最終（±1σ・5%） − comp_ew 最良（±2σ・10%）"] = (
        f"{NEW}|1|5",
        f"{BASE}|2|10",
    )
    pd.DataFrame(
        [
            {
                "pair": name,
                "period": p,
                "kind": kind,
                **paired_diff(m[x, kind].loc[a:b], m[y, kind].loc[a:b]),
            }
            for name, (x, y) in pairs.items()
            for p, (a, b) in PERIODS.items()
            for kind in ("gross", "net", "after_tax")
        ]
    ).to_csv(OUT / "final_diff.csv", index=False)

    dev = summary[summary["period"] == "dev"].set_index(["score", "bound", "rot_cap"])
    for s in (NEW, BASE):
        v = {
            (b, r): float(dev.loc[(s, b, r), "after_tax"]) for b in (1, 2) for r in ROTS
        }
        print(s, {k: round(x, 2) for k, x in v.items()}, "->", decide(v))


if __name__ == "__main__":
    main()
