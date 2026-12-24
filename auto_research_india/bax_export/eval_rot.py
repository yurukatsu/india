"""回転率の上限を 15・10・7・5%/月に変えた最適化の比較（``two_axis_s_r3`` と ``comp_ew``、計 8 本）。

8 本の条件は回転率の上限（``cs_rot``、片道・月次）だけが違う（このスクリプトが確かめる）。推定 TE の上限はどれも 5%。
15% の 2 本は :mod:`eval_bax` で評価したもの。期間・税・t の決め方も同じ。

出力（``output/``）: ``rot_summary.csv``（期間 × 版の指標）、``rot_diff.csv``（15% との対の差、7% と 5% の差と、同じ上限での二軸 + S − ``comp_ew``）、
``rot_attribution.csv``（要因ごとの寄与とリスク）、``rot_constraints.csv``（制約の張り付き）、``rot_gains.csv``（実現益の短期・長期、全部売った場合の税）、
``rot_monthly.csv``（月次の超過）、``rot_turnover.csv``（月次の回転率）、``rot_overlap.csv``（15% との保有の重なり）

実行: ``uv run python -m auto_research_india.bax_export.eval_rot``
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from alphaeval.bax import BaxOutput
from auto_research_india.bax_export.eval_bax import (
    BASE,
    NEW,
    OUT,
    PERIODS,
    ROOT,
    differing_params,
    paired_diff,
)
from auto_research_india.bax_export.eval_rsk import overlap
from auto_research_india.bax_export.eval_te import evaluate_run

#: 回転率の上限（%/月、片道）→ 出力フォルダの接尾辞
CAPS: dict[int, str] = {15: "", 10: "_TO_10", 7: "_TO_7", 5: "_TO_5"}


def gain_row(gains: pd.DataFrame) -> dict[str, float]:
    """実現益の内訳と、含み益にかかる税。

    回転率を下げると税の一部は先送りされるだけなので、期間の終わりに全部売った場合に増える税も出す。

    Args:
        gains (pd.DataFrame): 月次の ``gain_short``・``gain_long``（実現益、台帳の通貨）と、
            ``liquidation``（その月末に全部売った場合の税、NAV 比）。

    Returns:
        dict[str, float]: ``short_share`` = 正味の実現益のうち短期（保有 12 か月以内）の割合、
        ``liquidation_end`` = 期間の終わりに全部売った場合の税（NAV の %）、
        ``liquidation_ann`` = その期間中の増加分（%/年。税後の超過から引くと、清算まで含めた値になる）。

    Examples:
        >>> g = pd.DataFrame({"gain_short": [3.0, -1.0], "gain_long": [2.0, 0.0], "liquidation": [0.01, 0.02]})
        >>> gain_row(g)["short_share"], round(gain_row(g)["liquidation_ann"], 6)
        (0.5, 12.0)
    """
    g, q = gains[["gain_short", "gain_long"]].sum(), gains["liquidation"] * 100
    return {
        "short_share": float(g["gain_short"] / g.sum()),
        "liquidation_end": float(q.iloc[-1]),
        "liquidation_ann": float((q.iloc[-1] - q.iloc[0]) / (len(q) - 1) * 12),
    }


def main() -> None:
    """8 本を評価して ``output/rot_*.csv`` に書く。"""
    keys = [(s, c) for s in (NEW, BASE) for c in CAPS]
    folder = {(s, c): s + CAPS[c] for s, c in keys}
    params = {k: BaxOutput(ROOT / "bax" / "output" / folder[k]).params for k in keys}
    for k in keys:
        bad = differing_params(params[k], params[NEW, 15])
        if bad and set(bad) != {"cs_rot"}:
            raise ValueError(f"{k}: 回転率の上限のほかにも条件が違う: {bad}")
        if abs(float(params[k]["cs_rot"]) * 100 - k[1]) > 1e-9:
            raise ValueError(f"{k}: cs_rot = {params[k]['cs_rot']}")
    with ProcessPoolExecutor(max_workers=4) as ex:
        ov = {
            f"{s}|{c}": ex.submit(overlap, s, folder[s, c]) for s, c in keys if c != 15
        }
        done = ex.map(evaluate_run, [folder[k] for k in keys])
        res = dict(zip(keys, done, strict=True))
        pd.DataFrame({n: f.result() for n, f in ov.items()}).to_csv(
            OUT / "rot_overlap.csv"
        )
    tag = {k: {"score": k[0], "rot_cap": k[1]} for k in keys}

    for f in ("summary", "attribution"):
        pd.DataFrame([{**tag[k], **x} for k in keys for x in res[k][f]]).to_csv(
            OUT / f"rot_{f}.csv", index=False
        )
    pd.DataFrame([{**tag[k], **res[k]["constraints"]} for k in keys]).to_csv(
        OUT / "rot_constraints.csv", index=False
    )
    pd.DataFrame(
        [
            {**tag[k], "period": p, **gain_row(res[k]["gains"].loc[a:b])}
            for k in keys
            for p, (a, b) in PERIODS.items()
        ]
    ).to_csv(OUT / "rot_gains.csv", index=False)
    pd.DataFrame({f"{s}|{c}": res[s, c]["rot"] for s, c in keys}).to_csv(
        OUT / "rot_turnover.csv"
    )
    m = pd.concat({f"{s}|{c}": res[s, c]["monthly"] for s, c in keys}, axis=1)
    m.to_csv(OUT / "rot_monthly.csv")
    pairs = {
        f"{s}: {c}% − 15%": (f"{s}|{c}", f"{s}|15")
        for s in (NEW, BASE)
        for c in CAPS
        if c != 15
    }
    pairs |= {f"{s}: 5% − 7%": (f"{s}|5", f"{s}|7") for s in (NEW, BASE)}
    pairs |= {f"{c}%: {NEW} − {BASE}": (f"{NEW}|{c}", f"{BASE}|{c}") for c in CAPS}
    # それぞれ開発期間の税後が最も高い上限どうし
    pairs["best: r3 5% − comp_ew 10%"] = (f"{NEW}|5", f"{BASE}|10")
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
    ).to_csv(OUT / "rot_diff.csv", index=False)


if __name__ == "__main__":
    main()
