"""s07 の補足（事後の確認。判定には使わない）: 値幅制限のフラグの効果は、どの銘柄から来ているか。

``ret:lc_12m`` / ``ret:uc_12m``（直近 252 営業日に下限 / 上限に張り付いた日が 1 日以上。向き −1 = 避ける）の
フラグ銘柄を、張り付いた時期で分ける。

| 行 | 中身 |
| --- | --- |
| ``all`` | フラグ銘柄すべて（評価の部品の ``q5_ew`` の符号を反転したものと一致する） |
| ``hit_in_month_t`` | スコア月 t の中に張り付いた日がある |
| ``hit_in_month_t_tradable`` | 月 t に張り付いたが、月 t の最終営業日は張り付いたまま引けていない |
| ``earlier_only`` | 張り付きは月 t より前（直近 252 営業日の中）だけ |
| ``locked_last_day`` | 月 t の最終営業日に張り付いたまま引けた（下限なら買い手がおらず、その引けでは売れない） |
| ``not_locked_last_day`` | ``all`` から ``locked_last_day`` を除いたもの |

列は、フラグ銘柄の翌月リターンの等ウェイト − ユニバース等ウェイト（税・コスト控除前、%/年、Newey–West t ラグ 6、
開発期間 2009-01〜2021-12）、平均の銘柄数、サブ期間の平均。

時点: 張り付きの日は ``data/daynight/daily_flags`` のビット 16（その日の非調整の終値・高値・安値と前日終値で判定）を、
:mod:`auto_research.common.features` と同じ封印つきの読み込み（最終スコア月まで）で読み、日次リターンの符号で
上限 / 下限に分ける（``uc_12m`` / ``lc_12m`` と同じ）。分け方はどれも月 t の引けまでの情報で決まる。

実行: ``uv run python -m auto_research_india.analysis.s07_retail_standalone.limit_check``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research.common.features import _daynight_flags, price_features
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 値幅制限の張り付き日のビット（``data/daynight/daily_flags``）
LIMIT_BIT: int = 16


def limit_days(side: int) -> pd.DataFrame:
    """上限（``side=+1``）/ 下限（``side=−1``）に張り付いた日（営業日 × 銘柄の真偽）。

    Args:
        side (int): +1（上限、その日のリターンが正）/ −1（下限、負）。

    Returns:
        pd.DataFrame: 営業日 × 銘柄の真偽（最終スコア月の月末まで）。

    Examples:
        >>> lc = limit_days(-1)  # doctest: +SKIP
    """
    ret = data.daily("ret")
    flags = _daynight_flags().reindex(index=ret.index, columns=ret.columns)
    hit = (flags.fillna(0).astype(np.int16) & LIMIT_BIT) > 0
    return hit & (ret * side > 0)


def monthly_hits(
    hit: pd.DataFrame, months: pd.DatetimeIndex, columns: pd.Index
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """日次の張り付きを、月の中にあったか・月の最終営業日に張り付いたまま引けたかに直す。

    Args:
        hit (pd.DataFrame): 営業日 × 銘柄の真偽。
        months (pd.DatetimeIndex): スコア月（月末）。
        columns (pd.Index): 銘柄。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: ``(月の中にあった, 最終営業日に張り付いていた)``。どちらも月末 × 銘柄の真偽。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-27", "2020-02-28"])
        >>> h = pd.DataFrame({"A": [True, False, False, True]}, index=idx)
        >>> m = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> a, b = monthly_hits(h, pd.DatetimeIndex(m), pd.Index(["A"]))
        >>> a["A"].tolist(), b["A"].tolist()
        ([True, True], [False, True])
    """
    me = data.to_month_end(hit.index)
    in_month = hit.groupby(me).any()
    last = data.month_end_last_day(hit.index)
    on_last = hit.loc[last.to_numpy()]
    on_last.index = last.index
    fix = {"index": months, "columns": columns}
    return (
        in_month.reindex(**fix).fillna(False).astype(bool),
        on_last.reindex(**fix).fillna(False).astype(bool),
    )


def excess_stats(mask: pd.DataFrame) -> dict[str, float]:
    """``mask`` の銘柄の翌月リターンの等ウェイト − ユニバース等ウェイト（開発期間の要約）。

    Args:
        mask (pd.DataFrame): スコア月 × 銘柄の真偽（構成銘柄に絞ったもの）。

    Returns:
        dict[str, float]: ``n_avg``・``excess``（%/年）・``t``・``n_months`` とサブ期間ごとの ``excess``。

    Examples:
        >>> excess_stats(flag)  # doctest: +SKIP
    """
    mem, nxt = sa._base()
    r0 = np.nan_to_num(nxt.to_numpy(dtype=float))
    ew = sa._group_mean(r0, mem.to_numpy())
    m = mask.reindex_like(mem).fillna(False).astype(bool) & mem
    g = pd.Series(sa._group_mean(r0, m.to_numpy()) - ew, index=mem.index)
    dev = g.loc[config.EVAL_START : config.DEV_END]
    x = dev.dropna()
    out = {
        "n_avg": float(m.sum(axis=1).loc[config.EVAL_START : config.DEV_END].mean()),
        "excess": float(x.mean() * 1200) if len(x) else np.nan,
        "t": float(newey_west_t(x, config.NW_LAGS)) if len(x) > 2 else np.nan,
        "n_months": float(len(x)),
    }
    for label, (a, b) in config.SUB_PERIODS.items():
        s = dev.loc[pd.Timestamp(a) : pd.Timestamp(b)].dropna()
        out[f"excess_{label}"] = float(s.mean() * 1200) if len(s) else np.nan
    return out


def main() -> None:
    """2 つのフラグを張り付いた時期で分け、``output/limit_check.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    mem, _ = sa._base()
    pf = price_features()
    rows = {}
    for side, name in ((1, "uc_12m"), (-1, "lc_12m")):
        in_month, on_last = monthly_hits(limit_days(side), mem.index, mem.columns)
        flag = (pf[name].reindex(index=mem.index, columns=mem.columns) > 0) & mem
        parts = {
            "all": flag,
            "hit_in_month_t": flag & in_month,
            "hit_in_month_t_tradable": flag & in_month & ~on_last,
            "earlier_only": flag & ~in_month,
            "locked_last_day": flag & on_last,
            "not_locked_last_day": flag & ~on_last,
        }
        for label, mask in parts.items():
            rows[(f"ret:{name}", label)] = excess_stats(mask)
    table = pd.DataFrame(rows).T
    table.index.names = ["signal", "subset"]
    table.round(4).to_csv(OUT / "limit_check.csv")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
