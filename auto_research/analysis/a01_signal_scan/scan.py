"""シグナルの総当たり検証（開発期間）: 1・3・6・12 か月先の順位 IC、上位 20% − EW、順位の持続性。

税後の運用では保有を長くするほど有利（売買コストと短期税率を避けられる）なので、1 か月先だけでなく
**12 か月先まで効くか**と、**順位がどれだけ持続するか（回転率の目安）**をシグナルごとに測る。

- 素材: core 123 本、日次データ由来の自前の特徴量 26 本（``common/features.py``）、保有者構成 13 本、
  予想改訂（``revision_ntm``、1 か月ラグ版）、RepRisk。
- 先のリターン: 補正済みの GEMLT ``rtn``（ユニバースから外れた月も ``fwd_rtn_1m`` で補う）を基本に、
  それでも無い月は日次の価格リターンで補い、それも無ければ 0（上場廃止など）。``h`` か月の複利。
- 期間: スコア月 2007-01〜（2022-01 − h か月）。t 値は Newey–West（ラグ h）。

実行: ``uv run python -m auto_research.analysis.a01_signal_scan.scan``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import data
from auto_research.common.features import price_features

OUT = Path(__file__).resolve().parent / "output"
HORIZONS = (1, 3, 6, 12)
START = pd.Timestamp("2007-01-31")
SHAREHOLDINGS = [
    "cmpy_pct",
    "d12_ff",
    "d12_foreign",
    "d12_invst",
    "d12_promoter",
    "d3_ff",
    "d3_promoter",
    "emply_pct",
    "ff_pct",
    "foreign_pct",
    "govt_pct",
    "invst_pct",
    "promoter_pct",
]


def load_signals() -> dict[str, pd.DataFrame]:
    """検証するシグナルを集める（ユニバース外は NaN）。

    Returns:
        dict[str, pd.DataFrame]: ``{グループ}:{名前}`` → スコア月 × 銘柄。

    Examples:
        >>> sig = load_signals()  # doctest: +SKIP
    """
    sig: dict[str, pd.DataFrame] = {}
    for name in data.core_names():
        sig[f"core:{name}"] = data.mask_universe(data.core(name))
    for name, panel in price_features().items():
        sig[f"px:{name}"] = data.mask_universe(panel)
    for name in SHAREHOLDINGS:
        sig[f"sh:{name}"] = data.mask_universe(data.alpha(f"shareholdings/{name}"))
    sig["rev:revision_ntm"] = data.mask_universe(data.alpha("revision/revision_ntm"))
    sig["rep:rri"] = data.mask_universe(data.alpha("reprisk/repr_current_rri"))
    return sig


def full_returns() -> pd.DataFrame:
    """先のリターンの計算に使う月次リターン（GEMLT を日次の価格リターンで補う）を返す。

    Returns:
        pd.DataFrame: 月末 × 銘柄の月次リターン。

    Examples:
        >>> full_returns().index.max() == config.last_return_month()  # doctest: +SKIP
        True
    """
    r = data.returns("rtn")
    px = price_features()["rev_1m"]
    cols = r.columns.union(px.columns)
    return r.reindex(columns=cols).combine_first(px.reindex(columns=cols))


def forward_returns(r: pd.DataFrame, h: int) -> pd.DataFrame:
    """スコア月 ``t`` から ``h`` か月先までの複利リターンを返す（``t+1`` のリターンが無ければ NaN）。

    Args:
        r (pd.DataFrame): 月次リターン。
        h (int): 月数。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。``t + h`` が最終リターン月を超える月は NaN。

    Examples:
        >>> forward_returns(full_returns(), 12)  # doctest: +SKIP
    """
    growth = np.log1p(r.fillna(0.0).clip(lower=-0.99))
    fwd = growth[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1)
    fwd = np.expm1(fwd)
    first = r.shift(-1).notna()
    fwd = fwd.where(first)
    last_ok = r.index.max() - pd.offsets.MonthEnd(h)
    return fwd.loc[fwd.index <= last_ok]


def rank_ic(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """月ごとの順位 IC（Spearman）を返す。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄。
        fwd (pd.DataFrame): スコア月 × 銘柄の先のリターン。

    Returns:
        pd.Series: スコア月 → IC（有効銘柄が 20 未満の月は NaN）。

    Examples:
        >>> rank_ic(score, fwd)  # doctest: +SKIP
    """
    s, f = score.align(fwd, join="inner")
    ok = s.notna() & f.notna()
    rs = s.where(ok).rank(axis=1)
    rf = f.where(ok).rank(axis=1)
    rs = rs.sub(rs.mean(axis=1), axis=0)
    rf = rf.sub(rf.mean(axis=1), axis=0)
    num = (rs * rf).sum(axis=1)
    den = np.sqrt((rs**2).sum(axis=1) * (rf**2).sum(axis=1))
    ic = num / den
    return ic.where(ok.sum(axis=1) >= 20)


def top_minus_ew(score: pd.DataFrame, fwd: pd.DataFrame, top: float = 0.2) -> pd.Series:
    """上位 ``top`` の等ウェイト平均 − 有効銘柄の等ウェイト平均（先のリターン）。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄。
        fwd (pd.DataFrame): 先のリターン。
        top (float): 上位の割合。

    Returns:
        pd.Series: スコア月 → 差。

    Examples:
        >>> top_minus_ew(score, fwd)  # doctest: +SKIP
    """
    s, f = score.align(fwd, join="inner")
    ok = s.notna() & f.notna()
    pct = s.where(ok).rank(axis=1, pct=True)
    in_top = pct > 1 - top
    return f.where(in_top).mean(axis=1) - f.where(ok).mean(axis=1)


def persistence(score: pd.DataFrame, lag: int) -> float:
    """順位の自己相関（``lag`` か月）の平均を返す。

    Args:
        score (pd.DataFrame): スコア月 × 銘柄。
        lag (int): ラグ（月）。

    Returns:
        float: 平均の順位相関。

    Examples:
        >>> persistence(score, 1)  # doctest: +SKIP
    """
    return float(rank_ic(score, score.shift(lag)).mean())


def scan() -> pd.DataFrame:
    """全シグナルの指標表を作る。

    Returns:
        pd.DataFrame: 行 = シグナル、列 = 指標。

    Examples:
        >>> table = scan()  # doctest: +SKIP
    """
    sig = load_signals()
    r = full_returns()
    fwd = {h: forward_returns(r, h).loc[START:] for h in HORIZONS}
    rows = {}
    for name, panel in sig.items():
        panel = panel.loc[START:]
        row: dict[str, float] = {
            "coverage": float(
                panel.notna()
                .sum(axis=1)
                .div(data.members().loc[START:].sum(axis=1))
                .mean()
            )
        }
        if row["coverage"] < 0.3:
            continue
        for h in HORIZONS:
            ic = rank_ic(panel, fwd[h])
            row[f"ic{h}"] = float(ic.mean())
            row[f"ic{h}_t"] = newey_west_t(ic.dropna(), h)
            tm = top_minus_ew(panel, fwd[h])
            row[f"top{h}"] = float(tm.mean() * 12 / h * 100)
        ic12 = rank_ic(panel, fwd[12])
        row["ic12_0713"] = float(ic12.loc[:"2013-12-31"].mean())
        row["ic12_1420"] = float(ic12.loc["2014-01-31":].mean())
        row["ic1_0713"] = float(rank_ic(panel, fwd[1]).loc[:"2013-12-31"].mean())
        row["ic1_1421"] = float(rank_ic(panel, fwd[1]).loc["2014-01-31":].mean())
        row["auto1"] = persistence(panel, 1)
        row["auto12"] = persistence(panel, 12)
        rows[name] = row
    table = pd.DataFrame(rows).T
    table["abs_ic12"] = table["ic12"].abs()
    return table.sort_values("abs_ic12", ascending=False)


def main() -> None:
    """検証を実行して ``output/signal_scan.csv`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    table = scan()
    table.round(4).to_csv(OUT / "signal_scan.csv")
    cols = [
        "coverage",
        "ic1",
        "ic1_t",
        "ic3",
        "ic6",
        "ic12",
        "ic12_t",
        "top1",
        "top12",
        "ic12_0713",
        "ic12_1420",
        "auto1",
        "auto12",
    ]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(table[cols].head(80).round(3))


if __name__ == "__main__":
    main()
