"""t028 の事後の点検（本命の結果を見た後に足した。判定にも診断にも使わない）。

t021 の版の差（−2.3）と、リッジだけ 4 世代平均にした診断（−1.5）が大きかったので、計算の誤りでないことを
確かめ、どこで差が生じたかを見る。学習はしない（キャッシュを読むだけ）。

1. **世代の予測の一致**: 四半期の学習の 12 月の世代の予測（1〜12 か月先）が、年 1 回の学習（確認 1 で
   ``ml.walkforward`` と完全に一致したもの）の同じ世代の予測と一致する。
2. **平均の手計算**: 4 世代平均のスコアが、該当する 4 世代のパーセンタイルの手計算の平均と一致する。
3. **スコアの近さ**: 月ごとの順位相関（4 世代平均と年 1 回、隣り合う世代どうし）。
4. **参考: ロング・ショート**: 5 分位の上下差と翌月の順位 IC（:func:`ls_reference`）。

結果は ``output/checks.txt`` と ``output/checks_*.csv`` に書く。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t028_vintage_average.checks``
"""

from __future__ import annotations

import warnings
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common.evaluate import ls_reference
from auto_research.t028_vintage_average.report import by_group, dev_slice
from auto_research.t028_vintage_average.vintage import (
    N_VINTAGES,
    ORIGINAL,
    STEP_MONTHS,
    average_vintages,
    blend,
    cache_key,
    month_number,
    original_score,
)

OUT = Path(__file__).resolve().parent / "output"


def load_pct(learner: str, spec: str, step: int, k: int, extend: int = 0) -> pd.Series:
    """キャッシュ済みの世代ごとのパーセンタイルを読む（無ければ例外。学習はしない）。

    Args:
        learner (str): ``"ridge"`` か ``"lgbm"``。
        spec (str): スコア。
        step (int): 学び直しの間隔（月）。
        k (int): 平均する世代の数。
        extend (int): 先の予測の月数。

    Returns:
        pd.Series: （世代, 月, 銘柄）→ パーセンタイル。
    """
    return original_score(cache_key(learner, spec, step, k, extend))["pct"]


def dec_vintages_match(q: pd.Series, a: pd.Series) -> dict[str, float]:
    """四半期の学習の 12 月の世代と、年 1 回の学習の同じ世代の、1〜12 か月先の予測が一致するか。

    Args:
        q (pd.Series): 四半期の学習のパーセンタイル。
        a (pd.Series): 年 1 回の学習のパーセンタイル（翌々年まで予測したもの）。

    Returns:
        dict[str, float]: 比べた行数、差の最大、一致したか（1.0 / 0.0）。
    """
    age_a = np.asarray(month_number(a.index.get_level_values("month"))) - np.asarray(
        month_number(a.index.get_level_values("vintage"))
    )
    a12 = a[age_a <= 12]
    qd = q[q.index.get_level_values("vintage").month == 12]
    common = qd.index.intersection(a12.index)
    diff = (qd.reindex(common) - a12.reindex(common)).abs()
    return {
        "rows_q_dec": float(len(qd)),
        "rows_annual_1_12": float(len(a12)),
        "rows_compared": float(len(common)),
        "max_abs_diff": float(diff.max()),
        "exact": float(len(common) == len(qd) == len(a12) and diff.max() == 0.0),
    }


def manual_average(pct: pd.Series, months: list[str]) -> float:
    """いくつかの月で、4 世代平均を手で計算し、:func:`average_vintages` との差の最大を返す。

    Args:
        pct (pd.Series): 世代ごとのパーセンタイル。
        months (list[str]): 確かめる月末。

    Returns:
        float: 差の最大。
    """
    score, _ = average_vintages(pct, N_VINTAGES, STEP_MONTHS)
    worst = 0.0
    for m in months:
        t = pd.Timestamp(m)
        vins = [t - pd.offsets.MonthEnd(k) for k in range(1, 13)]
        vins = [v for v in vins if v.month in (3, 6, 9, 12)]
        assert len(vins) == 4, (m, vins)
        parts = [pct.xs((v, t), level=["vintage", "month"]) for v in vins]
        man = pd.concat(parts, axis=1).mean(axis=1)
        got = score.loc[t].dropna()
        worst = max(worst, float((man.reindex(got.index) - got).abs().max()))
    return worst


def month_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """2 つのスコアの、月ごとの順位相関（開発期間、両方にスコアのある銘柄）。

    Args:
        a (pd.DataFrame): 月末 × 銘柄。
        b (pd.DataFrame): 月末 × 銘柄。

    Returns:
        pd.Series: 月末 → 順位相関。
    """
    months = dev_slice(a).index.intersection(b.index)
    out = {}
    for m in months:
        x, y = a.loc[m], b.loc[m]
        ok = x.notna() & y.notna()
        out[m] = float(x[ok].rank().corr(y[ok].rank()))
    return pd.Series(out)


def adjacent_vintage_corr(pct: pd.Series) -> pd.Series:
    """隣り合う世代（3 か月違い）の、同じ月の予測の順位相関を、新しい方の世代ごとに平均する。

    Args:
        pct (pd.Series): 世代ごとのパーセンタイル（四半期）。

    Returns:
        pd.Series: 世代 → 順位相関の平均（新しい方の世代の暦月で年 1 回の入れ替えを見分ける）。
    """
    wide = pct.unstack("bid")
    vins = sorted(set(wide.index.get_level_values("vintage")))
    out = {}
    for prev, cur in pairwise(vins):
        a, b = wide.xs(prev, level="vintage"), wide.xs(cur, level="vintage")
        common = a.index.intersection(b.index)
        cs = []
        for m in common:
            x, y = a.loc[m], b.loc[m]
            ok = x.notna() & y.notna()
            cs.append(x[ok].rank().corr(y[ok].rank()))
        if cs:
            out[cur] = float(np.mean(cs))
    return pd.Series(out)


def main() -> None:
    """点検 1〜4 を回して書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    lines = ["t028 post-hoc checks (after the main result; not used in the decision)"]
    q = {
        (lr, sp): load_pct(lr, sp, 3, 4)
        for lr in ("ridge", "lgbm")
        for sp in ("t014", "t021")
        if not (lr == "lgbm" and sp == "t021")
    }
    ann = {lr: load_pct(lr, "t014", 12, 1, 12) for lr in ("ridge", "lgbm")}
    # 1. 12 月の世代の一致
    for lr in ("ridge", "lgbm"):
        res = dec_vintages_match(q[(lr, "t014")], ann[lr])
        lines.append(f"(1) Dec vintages, quarterly vs annual run, t014 {lr}: {res}")
    # 2. 平均の手計算
    sample = ["2009-01-31", "2013-05-31", "2016-10-31", "2021-12-31"]
    for key, pct in q.items():
        lines.append(
            f"(2) manual 4-vintage mean vs average_vintages {key}: "
            f"max_abs_diff={manual_average(pct, sample):.3g}"
        )
    # 3. スコアの近さ
    orig = {
        "t014_ridge": original_score(ORIGINAL["t014"][0]),
        "t014_lgbm": original_score(ORIGINAL["t014"][1]),
        "t021_ridge": original_score(ORIGINAL["t021"][0]),
    }
    k4 = {
        "t014_ridge": average_vintages(q[("ridge", "t014")], 4, 3)[0],
        "t014_lgbm": average_vintages(q[("lgbm", "t014")], 4, 3)[0],
        "t021_ridge": average_vintages(q[("ridge", "t021")], 4, 3)[0],
    }
    k1 = {
        "t014_ridge": average_vintages(q[("ridge", "t014")], 1, 3)[0],
        "t014_lgbm": average_vintages(q[("lgbm", "t014")], 1, 3)[0],
    }
    corr = {f"k4_vs_annual_{k}": by_group(month_corr(k4[k], orig[k])) for k in k4}
    corr.update({f"k1_vs_annual_{k}": by_group(month_corr(k1[k], orig[k])) for k in k1})
    corr_df = pd.DataFrame(corr).T
    corr_df.round(4).to_csv(OUT / "checks_score_corr.csv")
    lines.append(
        "(3) monthly rank correlation with the annual score (dev, by month group):"
    )
    lines.append(corr_df.round(3).to_string())
    adj = {f"{lr}_{sp}": adjacent_vintage_corr(p) for (lr, sp), p in q.items()}
    adj_tab = pd.DataFrame(
        {
            k: {
                "new_vintage_dec": float(v[v.index.month == 12].mean()),
                "new_vintage_mar_jun_sep": float(v[v.index.month != 12].mean()),
                "all": float(v.mean()),
            }
            for k, v in adj.items()
        }
    ).T
    adj_tab.round(4).to_csv(OUT / "checks_adjacent_vintage_corr.csv")
    lines.append(
        "(3b) rank correlation between adjacent vintages' predictions of the same month:"
    )
    lines.append(adj_tab.round(3).to_string())
    # 4. ロング・ショート（参考）
    scores = {
        "t014_main_annual": blend(orig["t014_ridge"], orig["t014_lgbm"]),
        "t014_main_k4": blend(k4["t014_ridge"], k4["t014_lgbm"]),
        "t014_ridge_annual": orig["t014_ridge"],
        "t014_ridge_k4": k4["t014_ridge"],
        "t014_ridge_k1": k1["t014_ridge"],
        "t014_lgbm_annual": orig["t014_lgbm"],
        "t014_lgbm_k4": k4["t014_lgbm"],
        "t021_main_annual": blend(orig["t021_ridge"], orig["t014_lgbm"]),
        "t021_main_k4": blend(k4["t021_ridge"], k4["t014_lgbm"]),
        "t021_ridge_annual": orig["t021_ridge"],
        "t021_ridge_k4": k4["t021_ridge"],
    }
    ls = pd.DataFrame({k: ls_reference(s) for k, s in scores.items()}).T
    ls.round(4).to_csv(OUT / "checks_ls_reference.csv")
    lines.append("(4) long-short reference (Q5-Q1 %/yr, NW t, IC1):")
    lines.append(ls.round(3).to_string())
    text = "\n".join(lines) + "\n"
    (OUT / "checks.txt").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
