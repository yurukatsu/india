"""a16 の追加: 期待リターンの式のどの部分が効いたかを、同じ TE・同じ運用額のまま 1 段ずつ足して分ける。

t063〜t065 の判定の後に足した診断で、採否には使わない。推定 TE の上限は、それぞれの相手（t062・t032・t014）の
道筋にそろえる。段は次のとおり。

1. ``ic``: t057 の式（IC × 固有ボラ × z、事前値 36 か月）。国有企業の下限なし。
2. ``one``: 固有ボラに比例させず、1 本の傾き（事前値 120 か月、荒れた月を軽く数える）。
3. ``size``: 傾きを規模別（大型・中型と小型）に分ける。
4. ``psu``: 国有企業の項を足す。
5. ``floor``: 国有企業の下限（BM の半分）を足す（= t063〜t065 の本命）。

あわせて、t066 の「運用額を売買代金に比例させた」比較を、相手の t057 の袖も同じ運用額で解き直して確かめる
（:func:`scaled_both`）。

実行: ``uv run python -m auto_research.tools.slot -- uv run python -m auto_research.analysis.a16_er_frontier.ladder``
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import evaluate_many
from auto_research.common.round5 import forbid_training, load_scores
from auto_research.common.round10 import build_many
from auto_research.common.round11 import (
    ErSpec,
    diff_stats,
    er_build,
    net_series,
    scaled_aum,
    te_path,
)
from auto_research.common.taxbuild import combine_sleeves

from .run import OUT, saved_weights

#: トライ → (TE をそろえる相手, 運用額)
SLOTS: dict[str, tuple[str, float | None]] = {
    "t063": ("t062", 250e6),
    "t064": ("t032", 25e6),
    "t065": ("t014", None),
}
#: 段 → 設定
STEPS_ER: dict[str, dict[str, object]] = {
    "ic": {"form": "ic", "psu_floor": None},
    "one": {"by_size": False, "psu": False, "psu_floor": None},
    "size": {"psu": False, "psu_floor": None},
    "psu": {"psu_floor": None},
    "floor": {},
}
#: 比べる組（後 − 前）
PAIRS: tuple[tuple[str, str], ...] = (
    ("one", "ic"),
    ("size", "one"),
    ("psu", "size"),
    ("floor", "psu"),
    ("floor", "ic"),
)


def scaled_both() -> pd.DataFrame:
    """t066 の比例運用額の比較を、相手の最適化の袖（t057）も同じ運用額で解き直して確かめる。

    Returns:
        pd.DataFrame: 組 → :func:`round11.diff_stats` の各値。

    Examples:
        >>> scaled_both().loc["t066_scaled-t062_scaled", "diff"]  # doctest: +SKIP
    """
    score = load_scores()["t014"]
    specs = {
        "t062": ErSpec(form="ic", lam=4.0, psu_floor=None, aum_scaled=True),
        "t066": ErSpec(lam=4.0, aum_scaled=True),
    }
    built = build_many(
        {k: ((lambda s, sp=sp: er_build(s, sp)), score) for k, sp in specs.items()}
    )
    ws = {"t062": saved_weights("t062")}
    for k, (w, _) in built.items():
        ws[f"{k}_scaled"] = combine_sleeves(
            [saved_weights("t032"), w, saved_weights("t059")]
        )
    evals = evaluate_many(ws)
    aum = scaled_aum(250e6)
    nets = {k: net_series(evals[k], ws[k], aum) for k in ws}
    pairs = (
        ("t066_scaled", "t062"),
        ("t066_scaled", "t062_scaled"),
        ("t062_scaled", "t062"),
    )
    return pd.DataFrame({f"{a}-{b}": diff_stats(nets[a] - nets[b]) for a, b in pairs}).T


def main() -> None:
    """15 通りを組んで評価し、段どうしの控除後の差を表にする。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    forbid_training()
    score = load_scores()["t014"]
    refs = {b: te_path(saved_weights(b)) for b, _ in SLOTS.values()}
    tasks = {}
    for slot, (base, aum) in SLOTS.items():
        for step, kw in STEPS_ER.items():
            spec = replace(ErSpec(aum=aum), **kw)  # type: ignore[arg-type]
            tasks[f"{slot}|{step}"] = (
                (lambda s, sp=spec, r=refs[base]: er_build(s, sp, r)),
                score,
            )
    ws = {k: w for k, (w, _) in build_many(tasks).items()}
    evals = evaluate_many(ws)
    rows = {}
    for slot, (_, aum) in SLOTS.items():
        nets = {
            s: net_series(evals[f"{slot}|{s}"], ws[f"{slot}|{s}"], aum)
            for s in STEPS_ER
        }
        for a, b in PAIRS:
            d = diff_stats(nets[a] - nets[b])
            win = slice(config.EVAL_START, config.DEV_END)
            rows[(slot, f"{a}-{b}")] = {
                "net_from": float(nets[b].loc[win].mean() * 1200),
                "net_to": float(nets[a].loc[win].mean() * 1200),
                "te_from": evals[f"{slot}|{b}"].metrics["dev_te"],
                "te_to": evals[f"{slot}|{a}"].metrics["dev_te"],
                **d,
            }
    out = pd.DataFrame(rows).T
    out.index.names = ["slot", "step"]
    out.to_csv(OUT / "formula_ladder.csv", float_format="%.4f")
    print(out.round(2).to_string(), flush=True)

    both = scaled_both()
    both.to_csv(OUT / "t066_scaled_both.csv", float_format="%.4f")
    print(both.round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
