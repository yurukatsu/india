"""s16: RepRisk の新しい使い方（第 4 ラウンド）。

計画（[PLAN_round4.md](../../PLAN_round4.md)）の 3 つを計算する。

1. 9 本のシグナル（と参考の ``ref:rev1``）の単独の強さ（:func:`auto_research_india.common.standalone.scan`）。
2. A の対比: ニュースなしの負け組 − ニュースありの負け組（翌月の EW、%/年）。
   基準（事前）: NW t ≥ 2.0、3 サブ期間のうち 2 つ以上で正。
3. E: RRI = 0（遅い側）と RRI > 0（速い側）でのファンダメンタルズの効き方（s14 と同じ指標・基準）。

出力（``output/``）:

- ``standalone.csv`` / ``standalone_monthly.pkl``: 単独の評価
- ``contrast.csv`` / ``contrast_monthly.csv``: A の対比
- ``conditional.csv`` / ``conditional_monthly.pkl``: E
- ``counts.csv``: 各フラグ・部分集合の開発期間の月平均の銘柄数

実行: ``uv run python -m auto_research_india.analysis.s16_reprisk.run``
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config
from auto_research_india.common import conditional as cd
from auto_research_india.common import sig_reprisk as rr
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
DEV = slice(config.EVAL_START, config.DEV_END)


def _stat(x: pd.Series) -> tuple[float, float]:
    """開発期間の平均（%/年）と NW t（24 か月未満は NaN）。

    Args:
        x (pd.Series): 月次の系列（小数）。

    Returns:
        tuple[float, float]: (平均 %/年, t)。
    """
    x = x.loc[DEV].dropna()
    if len(x) < 24:
        return np.nan, np.nan
    return float(x.mean() * 1200), float(newey_west_t(x, config.NW_LAGS))


def _subperiods(x: pd.Series, row: dict[str, object], prefix: str) -> int:
    """サブ期間ごとの平均を ``row`` に書き、正の期間の数（24 か月以上の期間だけ）を返す。

    Args:
        x (pd.Series): 月次の系列。
        row (dict[str, object]): 書き込む行。
        prefix (str): 列名の頭。

    Returns:
        int: 正のサブ期間の数。
    """
    wins = 0
    for label, (a, b) in config.SUB_PERIODS.items():
        y = x.loc[pd.Timestamp(a) : pd.Timestamp(b)].dropna()
        row[f"{prefix}_{label}"] = float(y.mean() * 1200) if len(y) else np.nan
        wins += int(len(y) >= 24 and y.mean() > 0)
    return wins


def contrast() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A の対比を計算する。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (1 行の表, 月次系列)。
    """
    c = rr.loser_contrast()
    row: dict[str, object] = {"name": "quiet_loser - news_loser"}
    for k in ("quiet", "news", "diff"):
        row[k], row[f"{k}_t"] = _stat(c[k])
    row["quiet_vs_ew"], row["quiet_vs_ew_t"] = _stat(c["quiet"] - c["ew"])
    row["news_vs_ew"], row["news_vs_ew_t"] = _stat(c["news"] - c["ew"])
    row["n_months"] = float(c["diff"].loc[DEV].notna().sum())
    row["n_quiet"] = float(c["n_quiet"].loc[DEV].mean())
    row["n_news"] = float(c["n_news"].loc[DEV].mean())
    wins = _subperiods(c["diff"], row, "diff")
    row["wins"] = float(wins)
    ok = row["diff_t"] >= 2.0 and wins >= 2
    row["verdict"] = "works" if ok else "no"
    return pd.DataFrame([row]), c


def conditional() -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """E: RRI = 0 と RRI > 0 でのファンダメンタルズの効き方を計算する（s14 と同じ）。

    Returns:
        tuple[pd.DataFrame, dict]: (表, 月次系列)。
    """
    slow, fast = rr.rri_split()
    rows, monthly = [], {}
    for sig in cd.FUNDAMENTALS:
        score = cd.fundamental(sig)
        s = cd.within_spread(score, slow)
        f = cd.within_spread(score, fast)
        d = (s - f).where(s.notna() & f.notna())
        monthly[("rri", sig)] = pd.DataFrame({"slow": s, "fast": f, "diff": d})
        row: dict[str, object] = {"split": "rri", "signal": sig}
        for k, x in (("slow", s), ("fast", f), ("diff", d)):
            row[k], row[f"{k}_t"] = _stat(x)
        row["n_months"] = float(d.loc[DEV].notna().sum())
        wins = _subperiods(d, row, "diff")
        row["wins"] = float(wins)
        ok = (row["diff_t"] >= 2.0) and wins >= 2 and (row["slow_t"] >= 2.0)
        row["verdict"] = "works" if ok else "no"
        rows.append(row)
    return pd.DataFrame(rows), monthly


def counts() -> pd.DataFrame:
    """フラグと部分集合の、開発期間の月平均の銘柄数。

    Returns:
        pd.DataFrame: 列 ``name``・``n_per_month``・``months_with_any``。
    """
    p = rr.panels()
    r = rr.raw()
    slow, fast = rr.rri_split()
    items = {k: v for k, v in p.items() if v.dtypes.eq(bool).all()}
    items.update(
        {"news": r["news"], "quiet": r["quiet"], "rri==0": slow, "rri>0": fast}
    )
    rows = []
    for k, v in items.items():
        n = v.loc[DEV].sum(axis=1)
        rows.append(
            {
                "name": k,
                "n_per_month": float(n.mean()),
                "months_with_any": int((n > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """3 つを計算して ``output/`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    cnt = counts()
    cnt.to_csv(OUT / "counts.csv", index=False)
    print(cnt.round(1).to_string(index=False))

    ct, cm = contrast()
    ct.to_csv(OUT / "contrast.csv", index=False)
    cm.to_csv(OUT / "contrast_monthly.csv")
    print(ct.round(2).T.to_string())

    cond, cmon = conditional()
    cond.to_csv(OUT / "conditional.csv", index=False)
    with open(OUT / "conditional_monthly.pkl", "wb") as fh:
        pickle.dump(cmon, fh)
    print(cond.round(2).to_string(index=False))

    table, monthly = sa.scan(rr.specs(), n_jobs=2)
    sa.save_scan(table, monthly, OUT)
    cols = [c for c in sa.MAIN_COLS if c in table.columns]
    print(table[cols].round(2).to_string())


if __name__ == "__main__":
    main()
