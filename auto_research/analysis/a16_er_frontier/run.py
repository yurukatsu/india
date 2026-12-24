"""a16: 期待リターン → 最適化の、TE と運用額ごとの成績。今の推奨を BM で薄めた版と、同じ TE で比べる。

t063〜t066 の判定の後に走らせる分析で、採否には使わない（README §18.2 に、結果を見る前に書いた）。

- 最適化: λ（1、2、4、8、16）× 運用額（なし、2,500 万、2.5 億ドル）× 期待リターン（a15 の式、t057 の式）の 30 通り。
  解くときと比べるときの運用額は同じ。
- 相手: t014・t032・t062 と、それぞれを BM（MSCI India）の袖で薄めて、最適化と実現 TE をそろえた版（5% 刻み）。

値は「税後超過（2009-01 で切り捨てた台帳）− その運用額のインパクト」（%/年、開発期間）。BM を持つ袖は 1 銘柄 5% の
上限を超える月があるので、上限の確認はしない（参照用）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.analysis.a16_er_frontier.run``
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.analysis.a14_t062_neighbors.run import (
    evaluate_unchecked,
    index_weights,
)
from auto_research.common import config
from auto_research.common.evaluate import Evaluation
from auto_research.common.round5 import forbid_training, load_scores
from auto_research.common.round10 import build_many
from auto_research.common.round11 import ErSpec, diff_stats, er_build, net_series
from auto_research.common.taxbuild import combine_sleeves

OUT = Path(__file__).resolve().parent / "output"
#: 能動分散の重み
LAMS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
#: 運用額（USD）
AUMS: dict[str, float | None] = {"none": None, "25m": 25e6, "250m": 250e6}
#: 期待リターンの式
FORMS: dict[str, dict[str, object]] = {
    "er": {"form": "er", "psu_floor": 0.5},
    "ic": {"form": "ic", "psu_floor": None},
}
#: 比べる相手
REFS: tuple[str, ...] = ("t014", "t032", "t062")
#: 薄める割合の刻み
STEPS = 20


def saved_weights(trial: str) -> pd.DataFrame:
    """トライの保存済みのウェイトを読む。

    Args:
        trial (str): トライ ID。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> saved_weights("t062").sum(axis=1).round(6).unique()  # doctest: +SKIP
        array([1.])
    """
    return pd.read_pickle(min(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl")))


def diluted(weights: pd.DataFrame, parts: int) -> pd.DataFrame:
    """資本の ``parts / STEPS`` を戦略に、残りを BM に置き、間で売買しない版を作る。

    Args:
        weights (pd.DataFrame): 戦略のウェイト。
        parts (int): 戦略に置く割合（``STEPS`` 分のいくつ）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Examples:
        >>> diluted(w, 10).sum(axis=1).round(6).unique()  # doctest: +SKIP
        array([1.])
    """
    return combine_sleeves([weights] * parts + [index_weights()] * (STEPS - parts))


def nearest_parts(te: float, te_ref: float) -> int:
    """相手を薄めて TE をそろえるときの、戦略に置く割合（``STEPS`` 分のいくつ）を返す。

    Args:
        te (float): そろえる TE。
        te_ref (float): 相手の TE。

    Returns:
        int: 1〜``STEPS``。

    Examples:
        >>> nearest_parts(5.0, 10.0), nearest_parts(12.0, 10.0)
        (10, 20)
    """
    return int(np.clip(round(STEPS * te / te_ref), 1, STEPS))


def level_row(ev: Evaluation, w: pd.DataFrame) -> dict[str, float]:
    """1 つのポートフォリオの、TE・税・回転率と、運用額ごとの控除後の超過。

    Args:
        ev (Evaluation): 評価。
        w (pd.DataFrame): ウェイト。

    Returns:
        dict[str, float]: ``te``・``ir``・``gross``（税後超過）・``tax``・``turnover``・``n``・``bm_out`` と
        ``net_25m``・``net_250m``（%/年）。

    Examples:
        >>> level_row(ev, w)["te"]  # doctest: +SKIP
    """
    m = ev.metrics
    row = {
        "te": m["dev_te"],
        "gross": m["dev_at_excess_rs"],
        "tax": m["dev_tax_drag_rs"],
        "turnover": m["dev_turnover"],
        "n": m["dev_n_hold"],
        "bm_out": m["dev_bm_out"],
    }
    for label, aum in AUMS.items():
        if aum is None:
            continue
        x = net_series(ev, w, aum).loc[config.EVAL_START : config.DEV_END]
        row[f"net_{label}"] = float(x.mean() * 1200)
    return row


def main() -> None:
    """30 通りの最適化と、薄めた相手を評価して、表を書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    score = load_scores()["t014"]
    specs = {
        f"{f}|{a}|{lam:g}": ErSpec(aum=aum, lam=lam, **kw)  # type: ignore[arg-type]
        for f, kw in FORMS.items()
        for a, aum in AUMS.items()
        for lam in LAMS
    }
    built = build_many(
        {k: ((lambda s, sp=sp: er_build(s, sp)), score) for k, sp in specs.items()}
    )
    ws = {k: w for k, (w, _) in built.items()}
    refs = {k: saved_weights(k) for k in REFS}
    evals = evaluate_unchecked({**ws, **refs, "bm": index_weights()})
    ws_all = {**ws, **refs, "bm": index_weights()}
    levels = pd.DataFrame({k: level_row(evals[k], ws_all[k]) for k in ws_all}).T
    levels.to_csv(OUT / "levels.csv", float_format="%.4f")
    print(levels.round(2).to_string(), flush=True)

    # 最適化と同じ TE まで薄めた相手（相手の TE の方が低いときは、薄めずに 100% で比べる）
    need: dict[str, tuple[str, int]] = {}
    for k in ws:
        for r in REFS:
            p = nearest_parts(evals[k].metrics["dev_te"], evals[r].metrics["dev_te"])
            need[f"{r}@{p}"] = (r, p)
    mix = {k: diluted(refs[r], p) for k, (r, p) in need.items()}
    ev_mix = evaluate_unchecked(mix)
    rows = {}
    for k, w in ws.items():
        aum = AUMS[k.split("|")[1]]
        x = net_series(evals[k], w, aum)
        for r in REFS:
            p = nearest_parts(evals[k].metrics["dev_te"], evals[r].metrics["dev_te"])
            name = f"{r}@{p}"
            y = net_series(ev_mix[name], mix[name], aum)
            d = diff_stats(x - y)
            rows[(k, r)] = {
                "share": p / STEPS,
                "te": evals[k].metrics["dev_te"],
                "te_ref": ev_mix[name].metrics["dev_te"],
                "net": float(x.loc[config.EVAL_START : config.DEV_END].mean() * 1200),
                "net_ref": float(
                    y.loc[config.EVAL_START : config.DEV_END].mean() * 1200
                ),
                **{
                    c: d[c]
                    for c in ("diff", "diff_t", "wins", "from_2009_03_t", "drop_best3")
                },
            }
    same = pd.DataFrame(rows).T
    same.index.names = ["optimizer", "ref"]
    same.to_csv(OUT / "same_te.csv", float_format="%.4f")
    print(same.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
