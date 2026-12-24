"""t026 の確認（結果を読む前に満たすこと）。成績は計算しない。

1. **同一性**（計画の IDENTITY GUARD）: 上限を外した組み立て（``capped_portfolio(mode="off")``）が、t014 と
   9 スコアの保存済みのウェイトを完全に再現する（最大の差 ≤ 1e-12）。診断に使う t020（0.80 / 0.50）も確かめる。
2. **比べる相手の再現**: 保存済みのウェイトを今の評価（``evaluate``）で計算し直し、保存済みの monthly.csv と
   月ごとに一致する（開発期間の ``at_excess_rs``・``at_excess``・``impact``。CSV は有効数字 6 桁なので、
   絶対差と相対差の小さい方 < 1e-5）。
3. **上限の仕組みの試運転**（t014、本命の設定）: 例外なく組める（水位合わせの約束は :mod:`.cap` が毎月
   確かめ、破れたら例外で止まる）。上限にかかった件数・ADV の無い件数・選び直し・配りきれない月を表示する。
4. **参考**（確認ではない）: 売買代金を無限大にして 5% だけを上限にした版が、t014 と数値誤差の範囲で
   一致するか（水位合わせが ``enforce_cap`` と同じ配り方になることの確かめ）。

t014 の 1・2 が通らなければ ``pass=False``（誤りとして直す。本番は走らない）。9 スコアや t020 で 1 か 2 が
通らなければ、そのスコアは 0.90 / 0.70（t020 は 0.80 / 0.50）で組み直した版を比べる相手にし
（``base_saved=False``）、食い違いを記録する。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t026_feasibility_cap.guards``
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import evaluate_many, trial_monthly
from auto_research.t026_feasibility_cap.cap import capped_portfolio
from auto_research.t026_feasibility_cap.run import (
    OUT,
    PANEL,
    T020_BUILD,
    capped_by_year,
    forbid_training,
    load_scores,
    overshoot,
    saved_weights,
)

#: 同一性の許容誤差（ウェイト）
WEIGHT_TOL = 1e-12
#: 保存済みの CSV との一致の許容誤差（絶対差と相対差の小さい方）
CSV_TOL = 1e-5
#: 保存済みの CSV と比べる列
CSV_COLS: tuple[str, ...] = ("at_excess_rs", "at_excess", "impact")


def weight_gap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """2 つのウェイトのパネルの最大の差（月・銘柄を外側で揃え、無い所は 0）。

    Args:
        a (pd.DataFrame): スコア月 × 銘柄のウェイト。
        b (pd.DataFrame): スコア月 × 銘柄のウェイト。

    Returns:
        float: ``max |a − b|``。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> weight_gap(pd.DataFrame({"x": [0.5]}, index=idx), pd.DataFrame({"y": [0.5]}, index=idx))
        0.5
    """
    x, y = a.align(b, fill_value=0.0)
    return float((x.fillna(0.0) - y.fillna(0.0)).abs().to_numpy().max())


def csv_gap(fresh: pd.DataFrame, saved: pd.DataFrame, col: str) -> float:
    """今の評価と保存済みの CSV の、開発期間の月ごとの差（絶対差と相対差の小さい方）の最大。

    Args:
        fresh (pd.DataFrame): 今の評価の月次系列。
        saved (pd.DataFrame): 保存済みの monthly.csv。
        col (str): 比べる列。

    Returns:
        float: 差の最大。どちらかに欠損がある月があれば ``inf``。

    Examples:
        >>> idx = pd.to_datetime(["2010-01-31"])
        >>> x = pd.DataFrame({"a": [1.0]}, index=idx)
        >>> csv_gap(x, x * (1 + 1e-7), "a") < 1e-5
        True
    """
    a = fresh[col].loc[config.EVAL_START : config.DEV_END]
    b = saved[col].reindex(a.index)
    if a.isna().any() or b.isna().any():
        return float("inf")
    d = (a - b).abs()
    with np.errstate(all="ignore"):
        rel = d / b.abs()
    return float(np.fmin(d, rel).max())


def mechanics(t014: pd.DataFrame) -> dict[str, object]:
    """本命の設定（20 日、2.5 億ドル）で t014 を組んでみて、仕組みの数を返す（成績は見ない）。

    Args:
        t014 (pd.DataFrame): t014 の本命スコア。

    Returns:
        dict[str, object]: 開発期間の合計（新規の買い・上限にかかった件数など）、暦年ごとの件数、
        最初の月の記録、``enforce_cap`` による上限の超え方、かかった秒数。

    Examples:
        >>> mechanics(t014)["dev"]["n_capped"]  # doctest: +SKIP
    """
    t0 = time.time()
    build = capped_portfolio(t014)
    secs = time.time() - t0
    by_year = capped_by_year(build)
    first = build.months.iloc[0]
    return {
        "seconds": secs,
        "dev": by_year.loc["dev"].round(4).to_dict(),
        "by_year_n_capped": by_year["n_capped"].to_dict(),
        "by_year_share": by_year["share"].round(4).to_dict(),
        "first_month": {k: float(v) for k, v in first.items()},
        "fallback_months": float(build.months["fallback"].sum()),
        "overshoot": overshoot(build),
    }


def main() -> int:
    """確認を走らせ、``output/guards.json`` と ``guards.txt`` を書く。

    Returns:
        int: 終了コード（t014 の確認が通れば 0、通らなければ 1）。
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    scores = load_scores()
    t014 = scores["t014"]
    specs = {
        "t014": (t014, 0.9, 0.7),
        **{k: (scores[k], 0.9, 0.7) for k in PANEL},
        "t020": (t014, *T020_BUILD),
    }

    # 1. 同一性
    identity: dict[str, float] = {}
    timing: dict[str, float] = {}
    for k, (score, enter, exit) in specs.items():
        t0 = time.time()
        w = capped_portfolio(score, enter, exit, mode="off").weights
        timing[k] = time.time() - t0
        identity[k] = weight_gap(w, saved_weights(k))
        print(f"identity {k}: max|dw|={identity[k]:.3g} ({timing[k]:.0f}s)", flush=True)

    # 2. 比べる相手の再現（保存済みのウェイト → 今の評価 → 保存済みの CSV）
    fresh = evaluate_many({k: saved_weights(k) for k in specs}, n_jobs=4)
    gaps = {
        k: {c: csv_gap(fresh[k].monthly, trial_monthly(k), c) for c in CSV_COLS}
        for k in specs
    }
    for k, g in gaps.items():
        print(f"csv {k}: " + " ".join(f"{c}={v:.2g}" for c, v in g.items()), flush=True)

    # 3. 仕組みの試運転
    mech = mechanics(t014)
    print(json.dumps(mech, indent=1, default=str), flush=True)

    # 4. 参考: 5% だけの上限
    inf_adv = pd.DataFrame(
        np.inf, index=data.score_months(), columns=data.members().columns
    )
    five = capped_portfolio(t014, adv_usd=inf_adv)
    five_gap = weight_gap(five.weights, saved_weights("t014"))
    n_over5 = int((five.events["w0"] > config.MAX_WEIGHT).sum())
    print(
        f"5% だけの上限: max|dw| vs t014 = {five_gap:.3g}（新規の w0 が 5% 超: {n_over5} 件）",
        flush=True,
    )

    ok_id = {k: bool(v <= WEIGHT_TOL) for k, v in identity.items()}
    ok_csv = {k: bool(all(v < CSV_TOL for v in g.values())) for k, g in gaps.items()}
    base_saved = {k: ok_id[k] and ok_csv[k] for k in PANEL}
    passed = ok_id["t014"] and ok_csv["t014"]
    out = {
        "pass": passed,
        "identity": identity,
        "identity_ok": ok_id,
        "csv_gap": gaps,
        "csv_ok": ok_csv,
        "base_saved": base_saved,
        "t020_base_saved": ok_id["t020"] and ok_csv["t020"],
        "five_pct_gap": five_gap,
        "five_pct_new_over5": n_over5,
        "mechanics": mech,
        "build_seconds": timing,
        "tolerances": {"weight": WEIGHT_TOL, "csv": CSV_TOL},
    }
    (OUT / "guards.json").write_text(json.dumps(out, indent=1, default=str))
    lines = [
        f"pass={passed}",
        *[
            f"identity {k}: max|dw|={identity[k]:.3g} ok={ok_id[k]}; csv "
            + " ".join(f"{c}={v:.2g}" for c, v in gaps[k].items())
            + f" ok={ok_csv[k]}"
            for k in specs
        ],
        f"panel bases from saved monthly.csv: {sum(base_saved.values())}/{len(PANEL)}",
        f"five-percent-only cap vs t014: max|dw|={five_gap:.3g} (new w0 > 5%: {n_over5})",
        f"mechanics (t014, 20d, $250M): {json.dumps(mech['dev'])}",
        f"overshoot after enforce_cap: {json.dumps(mech['overshoot'])}",
    ]
    (OUT / "guards.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
