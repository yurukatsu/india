"""a11: 第 7 ラウンドの新しい観点のシグナルを、t014 のスコアに対して測る（開発期間だけ）。

各シグナル（:mod:`auto_research.common.angles`）について、スコア月ごとに次を測り、開発期間で平均する。

- ``coverage``: ユニバースのうち値のある割合。
- ``corr_t014``: t014 の本命スコアとの順位相関。
- ``ic1`` / ``ic1_t``: 翌月リターンとの順位相関（IC）と、その Newey–West t（ラグ 6）。
- ``pic1`` / ``pic1_t``: t014 のスコア（パーセンタイル）で横断面に回帰した残りの IC（t014 に足して効くか）。
- ``zone_ic1`` / ``zone_ic1_t``: t014 のスコア 0.7 以上（保有が入る範囲）の銘柄だけの IC。ロングオンリーで
  効くかはここで決まる。
- ``ic3`` / ``zone_ic3``: 3 か月先リターン（重なりあり）の IC。

判定には使わない。第 7 ラウンドのトライを選ぶ材料（README §12.1）。

実行: ``uv run python -m auto_research.analysis.a11_new_angles.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import angles, config, data
from auto_research.common.portfolio import cs_pct
from auto_research.common.round5 import forbid_training, load_scores

OUT = Path(__file__).resolve().parent / "output"


def forward(h: int) -> pd.DataFrame:
    """スコア月 ``t`` から ``h`` か月先までの累積リターン（行 ``t`` に置く）。

    Args:
        h (int): 月数。

    Returns:
        pd.DataFrame: 月末 × 銘柄。

    Examples:
        >>> forward(1).shape[0] > 0  # doctest: +SKIP
        True
    """
    r = data.returns()
    lr = np.log1p(r.clip(lower=-0.95))
    return np.expm1(sum(lr.shift(-k) for k in range(1, h + 1)))


def _rank_ic(a: pd.Series, b: pd.Series, min_n: int = 30) -> float:
    """2 つの系列の順位相関（共通の銘柄が ``min_n`` 未満なら NaN）。"""
    ok = a.notna() & b.notna()
    if ok.sum() < min_n:
        return np.nan
    return float(a[ok].rank().corr(b[ok].rank()))


def measure(
    sig: pd.DataFrame, base: pd.DataFrame, f1: pd.DataFrame, f3: pd.DataFrame
) -> dict[str, float]:
    """1 つのシグナルの指標を測る。

    Args:
        sig (pd.DataFrame): シグナル（月末 × 銘柄）。
        base (pd.DataFrame): t014 のスコア（パーセンタイル）。
        f1 (pd.DataFrame): 翌月リターン。
        f3 (pd.DataFrame): 3 か月先リターン。

    Returns:
        dict[str, float]: 指標。

    Examples:
        >>> measure(sig, base, forward(1), forward(3))["ic1"]  # doctest: +SKIP
    """
    months = data.score_months(config.EVAL_START)
    mem = data.members()
    rows = []
    for t in months:
        m = mem.loc[t]
        s = sig.loc[t].reindex(m.index)[m] if t in sig.index else pd.Series(dtype=float)
        b = base.loc[t].reindex(m.index)[m]
        if s.notna().sum() < 30:
            rows.append({"month": t})
            continue
        y1, y3 = f1.loc[t].reindex(s.index), f3.loc[t].reindex(s.index)
        sp = s.rank(pct=True)
        ok = sp.notna() & b.notna()
        X = np.column_stack([np.ones(ok.sum()), b[ok].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, sp[ok].to_numpy(), rcond=None)
        resid = pd.Series(sp[ok].to_numpy() - X @ beta, index=sp[ok].index)
        zone = b >= 0.7
        rows.append(
            {
                "month": t,
                "coverage": s.notna().mean(),
                "corr_t014": _rank_ic(s, b),
                "ic1": _rank_ic(s, y1),
                "pic1": _rank_ic(resid, y1),
                "zone_ic1": _rank_ic(s[zone], y1[zone]),
                "ic3": _rank_ic(s, y3),
                "zone_ic3": _rank_ic(s[zone], y3[zone]),
            }
        )
    df = pd.DataFrame(rows).set_index("month")
    out = {k: float(df[k].mean()) for k in df.columns}
    for k in ("ic1", "pic1", "zone_ic1"):
        out[f"{k}_t"] = float(newey_west_t(df[k].dropna(), lags=6))
    for k in ("ic3", "zone_ic3"):
        out[f"{k}_t"] = float(newey_west_t(df[k].dropna(), lags=6))
    out["n_months"] = int(df["ic1"].notna().sum())
    return out


def main() -> None:
    """測って ``output/scan.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    OUT.mkdir(parents=True, exist_ok=True)
    base = cs_pct(load_scores()["t014"])
    f1, f3 = forward(1), forward(3)
    sigs = angles.all_signals()
    res = {name: measure(s, base, f1, f3) for name, s in sigs.items()}
    tab = pd.DataFrame(res).T
    cols = [
        "coverage", "corr_t014", "ic1", "ic1_t", "pic1", "pic1_t", "zone_ic1",
        "zone_ic1_t", "ic3", "ic3_t", "zone_ic3", "zone_ic3_t", "n_months",
    ]  # fmt: skip
    tab = tab[cols]
    tab.to_csv(OUT / "scan.csv", float_format="%.4f")
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
