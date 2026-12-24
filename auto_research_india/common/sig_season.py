"""季節のシグナル（第 2 ラウンド s09。各シグナルを単独のロングオンリーで評価する）。

インドの会計年度（4 月〜翌 3 月）と、2 月の連邦予算（2017 年からは 2 月 1 日。2016 年までは原則 2 月の最終営業日で、
選挙の年は 2 月が暫定予算）に結び付いた季節性を、年に 1 か月だけ有効なシグナルにする
（[PLAN_round2.md](../PLAN_round2.md) の s09）。有効でない月は、順位のシグナルは NaN、フラグは全部 False にする。
評価の部品（:mod:`auto_research_india.common.standalone`）は、有効な銘柄が 60 未満の月（順位）・フラグ銘柄が
無い月（フラグ）を「シグナルなし」として指標から除き、ロングオンリーではユニバース等ウェイトを持つ。
判定は計画どおり有効な月 10 以上・サブ期間 3 か月以上で行う（``Spec(min_active=10, min_sub=3)``）。

| 名前 | 種類 | 向き | 定義 | 仮説（インドの構造） |
| --- | --- | --- | --- | --- |
| ``sea:fy_loser`` | rank | +1 | 3 月のスコア月だけ: −（その年度の 4〜3 月の 12 か月の複利リターン ``P[t]/P[t−12] − 1``）。ほかの月は NaN | 年度末（3 月）の節税の損出し（STCG と相殺する売り）→ 4 月の戻り |
| ``sea:budget_psu`` | flag | −1 | 1 月のスコア月だけ: PSU（``own:psu`` = 1、政府 ≥ 50%）。ほかの月は全部 False | 2 月の予算（政府の売り出し・配当の目標）での PSU の売り |

時点の扱い:

- ``sea:fy_loser`` の 12 か月のリターンは、:func:`auto_research.common.features.price_features` の月末の価格指数で
  ``(1 + mom_12_1) × (1 + rev_1m) − 1 = P[t]/P[t−12] − 1``（月 ``t−11``〜``t`` = 4 月〜3 月。``t`` の最終営業日の
  引けまで）。ユニバースに入る前の月も日次の価格から測れる（GEMLT のリターンはユニバースの月しか無い）。
- ``sea:budget_psu`` の PSU は :func:`auto_research_india.common.structure.ownership_signals` の ``own:psu``
  （保有者構成は 1 か月ラグ済み）。1 月末のスコア月で組み、2 月（予算の月）のリターンで測る。

Examples:
    >>> from auto_research_india.common import sig_season as ss
    >>> specs = ss.specs()  # doctest: +SKIP
    >>> [s.name for s in specs]  # doctest: +SKIP
    ['sea:fy_loser', 'sea:budget_psu']
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research.common.features import price_features

from . import standalone as sa
from .structure import ownership_signals

#: 系統の名前（``Spec.family``）
FAMILY: str = "season"
#: 会計年度の最後の月（3 月のスコア月 = 4 月のリターン）
FY_END_MONTH: int = 3
#: 予算の前のスコア月（1 月末に組み、予算の月 = 2 月のリターンを得る）
BUDGET_SCORE_MONTH: int = 1
#: 季節性のシグナルの判定に要る有効な月数とサブ期間の月数（計画の 2 節）
MIN_ACTIVE: int = 10
MIN_SUB: int = 3

#: シグナルの定義（名前、種類、向き、有効なスコア月、仮説）
SIGNALS: list[tuple[str, str, int, int, str]] = [
    ("sea:fy_loser", "rank", 1, FY_END_MONTH, "年度末（3 月）の節税の損出し → 4 月の戻り"),
    ("sea:budget_psu", "flag", -1, BUDGET_SCORE_MONTH, "2 月の予算での PSU の売り"),
]  # fmt: skip


def trailing_12m(pf: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """月 ``t−11``〜``t`` の 12 か月の複利リターン ``P[t]/P[t−12] − 1``（月末 × 全 BID）。

    Args:
        pf (dict[str, pd.DataFrame] | None): :func:`price_features` の辞書（``mom_12_1`` = ``P[t−1]/P[t−12] − 1``、
            ``rev_1m`` = ``P[t]/P[t−1] − 1``）。None なら読む。

    Returns:
        pd.DataFrame: 月末 × 銘柄の 12 か月リターン（どちらかが欠損なら NaN）。

    Examples:
        >>> idx = pd.to_datetime(["2020-03-31"])
        >>> pf = {"mom_12_1": pd.DataFrame({"a": [0.1]}, index=idx), "rev_1m": pd.DataFrame({"a": [-0.5]}, index=idx)}
        >>> round(float(trailing_12m(pf).iloc[0, 0]), 4)
        -0.45
    """
    pf = price_features() if pf is None else pf
    mom, rev = pf["mom_12_1"], pf["rev_1m"].reindex_like(pf["mom_12_1"])
    return (1.0 + mom) * (1.0 + rev) - 1.0


def only_month(panel: pd.DataFrame, month: int) -> pd.DataFrame:
    """暦の月が ``month`` のスコア月だけ値を残し、ほかの月を NaN にする（順位のシグナル）。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄の値。
        month (int): 残す暦の月（1〜12）。

    Returns:
        pd.DataFrame: 同じ形のパネル。

    Examples:
        >>> idx = pd.to_datetime(["2020-02-29", "2020-03-31"])
        >>> only_month(pd.DataFrame({"a": [1.0, 2.0]}, index=idx), 3)["a"].tolist()
        [nan, 2.0]
    """
    keep = pd.DatetimeIndex(panel.index).month == month
    out = panel.astype(float).copy()
    out.loc[~keep] = np.nan
    return out


def only_month_flag(flag: pd.DataFrame, month: int) -> pd.DataFrame:
    """暦の月が ``month`` のスコア月だけフラグを残し、ほかの月を全部 False にする（フラグのシグナル）。

    Args:
        flag (pd.DataFrame): 月末 × 銘柄の真偽（欠損は False とみなす）。
        month (int): 残す暦の月（1〜12）。

    Returns:
        pd.DataFrame: 同じ形の bool のパネル。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31", "2020-02-29"])
        >>> only_month_flag(pd.DataFrame({"a": [True, True]}, index=idx), 1)["a"].tolist()
        [True, False]
    """
    keep = pd.DatetimeIndex(flag.index).month == month
    f = flag.fillna(False).astype(bool)
    return f & pd.DataFrame(
        np.repeat(keep[:, None], f.shape[1], axis=1), index=f.index, columns=f.columns
    )


def fy_loser_all() -> pd.DataFrame:
    """−（12 か月の複利リターン）をすべての月で返す（``sea:fy_loser`` の元。季節の対照に使う）。

    Returns:
        pd.DataFrame: 月末 × 銘柄（高いほど年度の負け組）。

    Examples:
        >>> x = fy_loser_all()  # doctest: +SKIP
    """
    return -trailing_12m()


def psu_all() -> pd.DataFrame:
    """PSU のフラグ（``own:psu`` = 1）をすべての月で返す（``sea:budget_psu`` の元。季節の対照に使う）。

    Returns:
        pd.DataFrame: 月末 × 銘柄の bool。

    Examples:
        >>> f = psu_all()  # doctest: +SKIP
    """
    return ownership_signals()["own:psu"] == 1


def season_panels() -> dict[str, pd.DataFrame]:
    """季節のシグナルのパネル（有効な月だけ値・フラグがある）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄。

    Examples:
        >>> p = season_panels()  # doctest: +SKIP
        >>> p["sea:budget_psu"].loc["2015-02-28"].any()  # doctest: +SKIP
        False
    """
    return {
        "sea:fy_loser": only_month(fy_loser_all(), FY_END_MONTH),
        "sea:budget_psu": only_month_flag(psu_all(), BUDGET_SCORE_MONTH),
    }


def specs() -> list[sa.Spec]:
    """s09 の評価に渡すシグナルの一覧（有効な月 10 以上・サブ期間 3 か月以上で判定）。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順。

    Examples:
        >>> [s.min_active for s in specs()]  # doctest: +SKIP
        [10, 10]
    """
    p = season_panels()
    return [
        sa.Spec(
            name,
            FAMILY,
            p[name],
            sign=sign,
            kind=kind,
            hypothesis=hyp,
            min_active=MIN_ACTIVE,
            min_sub=MIN_SUB,
        )
        for name, kind, sign, _, hyp in SIGNALS
    ]


# --------------------------------------------------------------------------- 季節の対照（判定には使わない）
def by_calendar_month(
    series: pd.Series, target: int, lags: int = config.NW_LAGS
) -> pd.DataFrame:
    """月次の系列（スコア月の index）を、スコア月の暦の月ごとに要約する。

    Args:
        series (pd.Series): スコア月 → 値（例: Q5 − EW の月次。小数）。
        target (int): 対象の暦の月（``"target"`` と ``"other"`` の行に使う）。
        lags (int): ``"other"`` の Newey–West のラグ。

    Returns:
        pd.DataFrame: 行 = 暦の月 1〜12・``"target"``・``"other"``、列 ``n``・``mean_pct``（%/月）・``t``
        （暦の月ごとは単純な t、``"other"`` は NW の t）。

    Examples:
        >>> idx = pd.date_range("2010-01-31", periods=24, freq=pd.offsets.MonthEnd())
        >>> s = pd.Series(np.where(idx.month == 3, 0.02, 0.0) + 0.001 * (np.arange(24) % 3), index=idx)
        >>> int(by_calendar_month(s, 3).loc["target", "n"])
        2
    """
    x = series.dropna()
    rows: dict[object, dict[str, float]] = {}
    for m in range(1, 13):
        v = x[x.index.month == m]
        n = len(v)
        sd = float(v.std(ddof=1)) if n > 1 else np.nan
        t = float(v.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else np.nan
        rows[m] = {"n": float(n), "mean_pct": float(v.mean() * 100), "t": t}
    rows["target"] = dict(rows[target])
    o = x[x.index.month != target]
    rows["other"] = {
        "n": float(len(o)),
        "mean_pct": float(o.mean() * 100),
        "t": float(newey_west_t(o, lags)) if len(o) > 2 else np.nan,
    }
    return pd.DataFrame(rows).T


def season_contrast() -> pd.DataFrame:
    """季節のシグナルの元（すべての月）を同じ部品で測り、対象の月とほかの月の Q5 − EW を比べる（開発期間）。

    ``sea:fy_loser`` の元は 12 か月の負け組の上位 20%（:func:`standalone.rank_frame`）、``sea:budget_psu`` の元は
    PSU を避ける（:func:`standalone.flag_frame`、向き −1）。対象の月（3 月 / 1 月のスコア月）が特別かを見る
    （判定には使わない。結果を見る前に決めた対照）。

    Returns:
        pd.DataFrame: 行 = (シグナル, 暦の月 / target / other)、列 ``n``・``mean_pct``・``t``・``mean_sec_pct``・
        ``mean_size_pct``（%/月）。

    Examples:
        >>> c = season_contrast()  # doctest: +SKIP
    """
    frames = {
        "sea:fy_loser": (
            sa.rank_frame(data.mask_universe(fy_loser_all())),
            FY_END_MONTH,
        ),
        "sea:budget_psu": (sa.flag_frame(psu_all(), -1), BUDGET_SCORE_MONTH),
    }
    out = []
    for name, (f, target) in frames.items():
        f = f.loc[config.EVAL_START : config.DEV_END]
        t = by_calendar_month(f["q5_ew"], target)
        for col in ("q5_ew_sec", "q5_ew_size"):
            t[f"mean_{col.split('_')[-1]}_pct"] = by_calendar_month(f[col], target)[
                "mean_pct"
            ]
        t.index = pd.MultiIndex.from_product([[name], t.index.astype(str)])
        out.append(t)
    return pd.concat(out)
