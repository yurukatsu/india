"""a16 の追加: 税前の超過を、大型・中型の銘柄選択、小型の銘柄選択、小型を持つこと自体に分ける。

t063〜t066 の判定の後に足した診断で、採否には使わない。BM（MSCI India）は大型・中型だけなので、月ごとの超過は
次の 3 つの和になる（売買コスト・税・インパクトを引く前）。

- ``lm_pick``: 大型・中型の保有が BM を上回った分 = Σ w(r − BM)
- ``small_pick``: 小型の保有が、小型の等ウェイト平均を上回った分 = Σ w(r − 小型の平均)
- ``small_hold``: 小型を持つこと自体の損得 = 小型の合計ウェイト × (小型の平均 − BM)

実行: ``uv run python -m auto_research.analysis.a16_er_frontier.by_size``（数秒）
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research.common.features import size_bucket

from .run import OUT, saved_weights

#: 見る戦略
TRIALS: tuple[str, ...] = ("t014", "t032", "t062", "t063", "t064", "t065", "t066")
PARTS: tuple[str, ...] = ("lm_pick", "small_pick", "small_hold")


def split_excess(weights: pd.DataFrame) -> pd.DataFrame:
    """月ごとの税前の超過を 3 つに分ける。

    Args:
        weights (pd.DataFrame): 判断月 × 銘柄のウェイト（合計 1）。

    Returns:
        pd.DataFrame: 判断月 × (``lm_pick``, ``small_pick``, ``small_hold``, ``small_w``, ``excess``)。
        最初の 3 列の和が ``excess``（保有 − BM）。

    Examples:
        >>> x = split_excess(w)  # doctest: +SKIP
        >>> float((x[list(PARTS)].sum(axis=1) - x["excess"]).abs().max()) < 1e-12  # doctest: +SKIP
        True
    """
    months = weights.index[
        (weights.index >= config.EVAL_START) & (weights.index <= config.DEV_END)
    ]
    rtn = data.returns("rtn")
    bm = data.benchmark().reindex(index=months).fillna(0.0)
    # 小型の平均はユニバース全体で取る（戦略が一度でも持った銘柄だけで取ると、後から選んだ平均になる）
    cols = rtn.columns.union(weights.columns).union(bm.columns)
    size = data.mask_universe(size_bucket()).reindex(index=months, columns=cols)
    small = (size == 3).to_numpy()
    w = weights.reindex(index=months, columns=cols).fillna(0.0).to_numpy()
    b = bm.reindex(columns=cols).fillna(0.0).to_numpy()
    r = rtn.reindex(index=months + pd.offsets.MonthEnd(1), columns=cols)
    r_small = r.where(small).mean(axis=1).to_numpy()[:, None]
    r = r.fillna(0.0).to_numpy()
    r_bm = (b * r).sum(axis=1, keepdims=True) / b.sum(axis=1, keepdims=True)
    ws = np.where(small, w, 0.0)
    wl = np.where(small, 0.0, w)
    return pd.DataFrame(
        {
            "lm_pick": (wl * (r - r_bm)).sum(axis=1),
            "small_pick": (ws * (r - r_small)).sum(axis=1),
            "small_hold": (ws * (r_small - r_bm)).sum(axis=1),
            "small_w": ws.sum(axis=1),
            "excess": (w * (r - r_bm)).sum(axis=1),
        },
        index=months,
    )


def main() -> None:
    """戦略ごとに 3 つの寄与（%/年）と NW の t を表にする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for t in TRIALS:
        x = split_excess(saved_weights(t))
        row = {"small_w": float(x["small_w"].mean())}
        for c in (*PARTS, "excess"):
            row[c] = float(x[c].mean() * 1200)
            row[f"{c}_t"] = float(newey_west_t(x[c], config.NW_LAGS))
        # 大型・中型 1 単位あたり、小型 1 単位あたりの銘柄選択の力
        row["lm_per_w"] = row["lm_pick"] / (1.0 - row["small_w"])
        row["small_per_w"] = row["small_pick"] / row["small_w"]
        for i, (a, b) in enumerate(config.SUB_PERIODS.values(), 1):
            row[f"lm_sub{i}"] = float(x.loc[a:b, "lm_pick"].mean() * 1200)
            row[f"small_sub{i}"] = float(x.loc[a:b, "small_pick"].mean() * 1200)
        rows[t] = row
    out = pd.DataFrame(rows).T
    out.to_csv(OUT / "by_size.csv", float_format="%.4f")
    print(out.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
