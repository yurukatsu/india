"""t058 の診断: 小型株の波は続くか、t014 の銘柄を選ぶ力はどのサイズにあるか（開発期間だけ）。

- 逆風・順風の月に分けて、小型 − 大型・中型の等ウェイトの翌月リターンを見る。
- 小型の中と大型・中型の中で、t014 のスコアの上位 20% が同じ区分の平均に勝つ大きさと、翌月リターンとの順位相関を見る。

結果を見た後に書いた診断で、採否には使わない。

実行: ``uv run python -m auto_research.t058_size_regime.diag``（10 秒ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research.common.round5 import load_scores
from auto_research.common.round10 import size_headwind

OUT = Path(__file__).resolve().parent / "output"


def row_spearman(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """月ごとの順位相関（両方に値のある銘柄だけ）を返す。

    Args:
        a (pd.DataFrame): 月末 × 銘柄。
        b (pd.DataFrame): 月末 × 銘柄（``a`` と同じ形）。

    Returns:
        pd.Series: 月 → 順位相関。

    Examples:
        >>> a = pd.DataFrame([[1.0, 2.0, 3.0]]); b = pd.DataFrame([[2.0, 4.0, 9.0]])
        >>> row_spearman(a, b).round(3).tolist()
        [1.0]
    """
    ok = a.notna() & b.notna()
    ra = a.where(ok).rank(axis=1)
    rb = b.where(ok).rank(axis=1)
    ra = ra.sub(ra.mean(axis=1), axis=0)
    rb = rb.sub(rb.mean(axis=1), axis=0)
    return (ra * rb).sum(axis=1) / np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))


def main() -> None:
    """2 つの表を作って保存する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    mem = data.members()
    size = data.monthly("size").reindex(index=mem.index, columns=mem.columns)
    r = data.returns("rtn").reindex(index=mem.index, columns=mem.columns)
    masks = {"large_mid": mem & (size <= 2), "small": mem & (size == 3)}
    prev = {k: m.shift(1).fillna(False).astype(bool) for k, m in masks.items()}
    ew = {k: r.where(m).mean(axis=1) for k, m in prev.items()}
    spread = (ew["small"] - ew["large_mid"]).shift(-1)
    last = config.DEV_END - pd.offsets.MonthEnd(1)
    idx = spread.loc[config.EVAL_START : last].index
    rows = []
    for win in (12, 6):
        head = size_headwind(win).reindex(idx)
        for label, m in (("headwind", head), ("tailwind", ~head)):
            x = spread.reindex(idx)[m]
            rows.append(
                {
                    "window": win,
                    "regime": label,
                    "months": len(x),
                    "small_minus_large_next_month_pct": x.mean() * 100,
                    "t": newey_west_t(x, config.NW_LAGS),
                }
            )
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "diag_size_spread.csv", index=False, float_format="%.3f")
    print(a.round(3).to_string(index=False))
    score = load_scores()["t014"].reindex(index=mem.index, columns=mem.columns)
    fwd = r.shift(-1)
    rows = []
    for k, m in masks.items():
        p = score.where(m).loc[idx]
        f = fwd.where(m).loc[idx]
        top = f.where(p.rank(axis=1, pct=True) >= 0.8).mean(axis=1)
        gap = top - f.where(p.notna()).mean(axis=1)
        ic = row_spearman(p, f)
        rows.append(
            {
                "group": k,
                "names": p.notna().sum(axis=1).mean(),
                "top20_minus_group_pct_yr": gap.mean() * 1200,
                "top20_t": newey_west_t(gap, config.NW_LAGS),
                "ic": ic.mean(),
                "ic_t": newey_west_t(ic, config.NW_LAGS),
            }
        )
    b = pd.DataFrame(rows)
    b.to_csv(OUT / "diag_selection_by_size.csv", index=False, float_format="%.3f")
    print(b.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
