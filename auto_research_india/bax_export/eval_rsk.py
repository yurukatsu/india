"""スタイルの傾きの制約を ±2σ から ±1σ に絞った最適化の比較（``two_axis_s_r3`` と ``comp_ew``、計 4 本）。

4 本の条件はスタイルの制約（``cs_rskidx_default``、BM との差、全スタイル一律）だけが違う（このスクリプトが確かめる）。
推定 TE の上限はどれも 5%。±2 の 2 本は :mod:`eval_bax` で評価したもの。期間・税・t の決め方も同じ。

出力（``output/``）: ``rsk_summary.csv``（期間 × 版の指標）、``rsk_diff.csv``（±1 − ±2 の対の差と、±1 での二軸 + S − ``comp_ew``）、
``rsk_attribution.csv``（要因ごとの寄与とリスク）、``rsk_constraints.csv``（制約の張り付き）、
``rsk_styles.csv``（スタイルごとの傾き・寄与・上限に当たる月）、``rsk_monthly.csv``（月次の超過）、``rsk_size.csv``（月次の Size の傾き）、
``rsk_overlap.csv``（±1 と ±2 の保有の重なり）

実行: ``uv run python -m auto_research_india.bax_export.eval_rsk``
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
    ann,
    differing_params,
    paired_diff,
)
from auto_research_india.bax_export.eval_te import evaluate_run

#: スタイルの制約（±σ）→ 出力フォルダの接尾辞
BOUNDS: dict[int, str] = {2: "", 1: "_RSK_1"}
SIZE: int = 116
#: 制約に当たったとみなす余裕（σ）
TOL: float = 0.005


def style_table(
    exposure: pd.DataFrame, contribution: pd.DataFrame, bound: float
) -> pd.DataFrame:
    """スタイルごとの傾きと寄与。

    Args:
        exposure (pd.DataFrame): 月次の傾き（BM との差、σ。日付 × ファクター ID）。
        contribution (pd.DataFrame): 月次の寄与（小数。日付 × ファクター ID）。
        bound (float): 制約の幅（±σ）。

    Returns:
        pd.DataFrame: 行がファクター ID、列は ``mean``・``min``・``max``・``at_bound``（制約に当たる月の割合）・``ann``（寄与、%/年）。

    Examples:
        >>> e = pd.DataFrame({116: [-1.0, -0.5]})
        >>> style_table(e, pd.DataFrame({116: [0.0, 0.0]}), 1.0).loc[116, "at_bound"]
        0.5
    """
    return pd.DataFrame(
        {
            "mean": exposure.mean(),
            "min": exposure.min(),
            "max": exposure.max(),
            "at_bound": (exposure.abs() >= bound - TOL).mean(),
            "ann": contribution.apply(ann),
        }
    )


def overlap(folder_a: str, folder_b: str) -> pd.Series:
    """2 本の保有の重なり（月ごとの ``Σ min(w_a, w_b)``）。

    Args:
        folder_a (str): ``bax/output`` の下のフォルダ名。
        folder_b (str): もう 1 本のフォルダ名。

    Returns:
        pd.Series: 日付 → 重なり（小数）。

    Examples:
        >>> overlap("comp_ew", "comp_ew_RSK_1").mean()  # doctest: +SKIP
    """
    a, b = (
        BaxOutput(ROOT / "bax" / "output" / f).holdings_panel("wgt_o").fillna(0)
        for f in (folder_a, folder_b)
    )
    a, b = a.align(b, fill_value=0)
    return a.where(a < b, b).sum(axis=1)


def main() -> None:
    """4 本を評価して ``output/rsk_*.csv`` に書く。"""
    keys = [(s, b) for s in (NEW, BASE) for b in BOUNDS]
    folder = {(s, b): s + BOUNDS[b] for s, b in keys}
    params = {k: BaxOutput(ROOT / "bax" / "output" / folder[k]).params for k in keys}
    for k in keys:
        bad = differing_params(params[k], params[NEW, 2])
        if bad and set(bad) != {"cs_rskidx_default"}:
            raise ValueError(f"{k}: スタイルの制約のほかにも条件が違う: {bad}")
        if params[k]["cs_rskidx_default"] != f"-{k[1]},{k[1]}":
            raise ValueError(f"{k}: {params[k]['cs_rskidx_default']}")
    with ProcessPoolExecutor(max_workers=4) as ex:
        ov = {s: ex.submit(overlap, s, s + BOUNDS[1]) for s in (NEW, BASE)}
        done = ex.map(evaluate_run, [folder[k] for k in keys])
        res = dict(zip(keys, done, strict=True))
        pd.DataFrame({s: f.result() for s, f in ov.items()}).to_csv(
            OUT / "rsk_overlap.csv"
        )
    tag = {k: {"score": k[0], "bound": k[1]} for k in keys}

    for f in ("summary", "attribution"):
        pd.DataFrame([{**tag[k], **x} for k in keys for x in res[k][f]]).to_csv(
            OUT / f"rsk_{f}.csv", index=False
        )
    pd.DataFrame([{**tag[k], **res[k]["constraints"]} for k in keys]).to_csv(
        OUT / "rsk_constraints.csv", index=False
    )
    fl = InputStore(ROOT / "input" / "msci_india_imi").factor_list(RISK_MODEL)
    names = fl.set_index("id")["name"]
    rows = []
    for k in keys:
        for p, (a, b) in PERIODS.items():
            # 傾きは前月末の値なので、リターン月にそろえてから期間で切る
            e = res[k]["styles"].copy()
            e.index = e.index + pd.offsets.MonthEnd(1)
            t = style_table(e.loc[a:b], res[k]["style_contrib"].loc[a:b], k[1])
            t.insert(0, "factor", names.reindex(t.index))
            rows.append(t.rename_axis("id").reset_index().assign(**tag[k], period=p))
    pd.concat(rows).to_csv(OUT / "rsk_styles.csv", index=False)
    pd.DataFrame({f"{s}|{b}": res[s, b]["styles"][SIZE] for s, b in keys}).to_csv(
        OUT / "rsk_size.csv"
    )
    m = pd.concat({f"{s}|{b}": res[s, b]["monthly"] for s, b in keys}, axis=1)
    m.to_csv(OUT / "rsk_monthly.csv")
    pairs = {
        f"{NEW}: ±1 − ±2": (f"{NEW}|1", f"{NEW}|2"),
        f"{BASE}: ±1 − ±2": (f"{BASE}|1", f"{BASE}|2"),
        f"±1: {NEW} − {BASE}": (f"{NEW}|1", f"{BASE}|1"),
    }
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
    ).to_csv(OUT / "rsk_diff.csv", index=False)


if __name__ == "__main__":
    main()
