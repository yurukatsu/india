"""i009 の事後の確認: t014 の新規の買いに、構造の赤信号（i008 の 7 本の印）の立った銘柄がどれだけあり、
その銘柄の翌月の成績がどうだったか。

i009 の本命（t014 の新規の買いから赤信号の銘柄を外す）が t014 とほとんど変わらなかった（+0.09%/年）理由を、
保存済みのウェイトから確かめる。印の重なり（何割の新規の買いに印が立つか）と、印の立った新規の買いの翌月の
対 EW（税・コスト控除前）を、印の無い新規の買いと比べる。

出力（``output/``）: ``entry_flags.csv``（印ごとの重なり）、``entry_returns.csv``（翌月の対 EW）。

実行: ``uv run python -m auto_research_india.i009_two_axis_ref.diag``（1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import ARI_DIR
from auto_research_india.i008_structure_screen.run import CIRCUIT, HOLDER, red_flags

OUT = Path(__file__).resolve().parent / "output"
#: t014 のウェイト（auto_research の出力）
T014_WEIGHTS = (
    ARI_DIR.parent
    / "auto_research"
    / "t014_linear_tree_blend"
    / "output"
    / "weights.pkl"
)


def new_buys(weights: pd.DataFrame) -> pd.DataFrame:
    """新規の買い（その月に持ち、前の月に持っていなかった銘柄）。

    前の月との比較は、期間で切る前のウェイトで行う（切った最初の月の保有を、すべて新規と数えないため）。

    Args:
        weights (pd.DataFrame): スコア月 × 銘柄のウェイト。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の真偽。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31", "2015-02-28"])
        >>> w = pd.DataFrame([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5]], index=idx, columns=list("abc"))
        >>> new_buys(w).astype(int).values.tolist()
        [[1, 1, 0], [0, 0, 1]]
    """
    held = weights.fillna(0.0) > 0
    return held & ~held.shift(1, fill_value=False)


def overlap_table(
    new: pd.DataFrame, held: pd.DataFrame, flags: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """印ごとの、新規の買い・保有のうち印の立った割合。

    Args:
        new (pd.DataFrame): 新規の買い（スコア月 × 銘柄の真偽）。
        held (pd.DataFrame): 保有（同じ形の真偽）。
        flags (dict[str, pd.DataFrame]): 印の名前 → 同じ形の真偽。

    Returns:
        pd.DataFrame: 行 = 印、列 = ``new_share``（新規の買いのうち）・``held_share``（保有のうち）・
        ``new_per_month``（印の立った新規の買いの 1 か月平均）。

    Examples:
        >>> idx = pd.to_datetime(["2015-01-31"])
        >>> n = pd.DataFrame([[True, True, False]], index=idx, columns=list("abc"))
        >>> f = {"x": pd.DataFrame([[True, False, True]], index=idx, columns=list("abc"))}
        >>> overlap_table(n, n, f).loc["x", "new_share"]
        0.5
    """
    rows = {}
    for name, fl in flags.items():
        rows[name] = {
            "new_share": float((new & fl).to_numpy().sum() / new.to_numpy().sum()),
            "held_share": float((held & fl).to_numpy().sum() / held.to_numpy().sum()),
            "new_per_month": float((new & fl).sum(axis=1).mean()),
        }
    return pd.DataFrame(rows).T


def entry_returns(
    new: pd.DataFrame,
    flags: dict[str, pd.DataFrame],
    members: pd.DataFrame,
    nxt: pd.DataFrame,
) -> pd.DataFrame:
    """新規の買いの翌月の対 EW を、印の有無で分けて比べる（税・コスト控除前）。

    Args:
        new (pd.DataFrame): 新規の買い（スコア月 × 銘柄の真偽）。
        flags (dict[str, pd.DataFrame]): 印の名前 → 同じ形の真偽（``"any"`` は 7 本のどれか）。
        members (pd.DataFrame): スコア月 × 銘柄の構成銘柄。
        nxt (pd.DataFrame): スコア月 × 銘柄の翌月のリターン（欠損は 0 とみなす）。

    Returns:
        pd.DataFrame: 行 = 印、列 = ``n``（銘柄月の数）・``flagged``（印の立った新規の買いの翌月の対 EW の平均、
        %/年）・``unflagged``（印の無い新規の買い）・``diff``（月ごとの平均の差の平均、%/年。両方ある月だけ）・
        ``diff_t``（その NW t）・``n_months``。

    Examples:
        >>> res = entry_returns(new, {"any": flags_any}, mem, nxt)  # doctest: +SKIP
    """
    r = nxt.reindex_like(new).fillna(0.0)
    mem = members.reindex_like(new).fillna(False).astype(bool)
    ew = r.where(mem).mean(axis=1)
    ex = r.sub(ew, axis=0)
    rows = {}
    for name, fl in flags.items():
        a, b = new & fl, new & ~fl
        ma, mb = ex.where(a).mean(axis=1), ex.where(b).mean(axis=1)
        d = (ma - mb).dropna()
        rows[name] = {
            "n": int(a.to_numpy().sum()),
            "flagged": float(ex.where(a).stack().mean() * 1200),
            "unflagged": float(ex.where(b).stack().mean() * 1200),
            "diff": float(d.mean() * 1200) if len(d) else np.nan,
            "diff_t": float(newey_west_t(d, config.NW_LAGS)) if len(d) > 24 else np.nan,
            "n_months": len(d),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """集計して保存する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    w_all = pd.read_pickle(T014_WEIGHTS)
    new_all = new_buys(w_all)
    dev = slice(config.EVAL_START, config.DEV_END)
    new = new_all.loc[dev]
    held = (w_all.fillna(0.0) > 0).loc[dev]
    table = axis.load_scans()
    names = CIRCUIT + HOLDER
    flags = {
        "any": red_flags(names, table).reindex_like(new).fillna(False).astype(bool),
        **{
            n: red_flags((n,), table).reindex_like(new).fillna(False).astype(bool)
            for n in names
        },
    }
    ov = overlap_table(new, held, flags)
    ov.loc["(all)", ["new_per_month", "held_per_month"]] = [
        float(new.sum(axis=1).mean()),
        float(held.sum(axis=1).mean()),
    ]
    ov.round(4).to_csv(OUT / "entry_flags.csv")
    print(ov.round(3).to_string())
    mem, nxt = sa._base()
    er = entry_returns(new, flags, mem.loc[dev], nxt.loc[dev])
    er.round(4).to_csv(OUT / "entry_returns.csv")
    print(er.round(2).to_string())


if __name__ == "__main__":
    main()
