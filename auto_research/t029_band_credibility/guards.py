"""t029 の確認（結果を読む前に通す。README の確認 1・2・5・6）。

- 確認 1: 各スコアの ``hysteresis_portfolio(score, 0.9, 0.7, "drift")`` が、保存済みの本命のウェイトと
  一致する（Part A の 9 スコアと t014）。
- 確認 2: t014 の (0.90, 0.70) が t014 の、(0.80, 0.50) が t020 の保存済みのウェイトと一致する。
- 確認 5: 帯の経路を組む関数（:func:`run.path_portfolio`）は、帯を一定にすると ``hysteresis_portfolio`` と
  完全に一致する。
- 確認 6: 作り直した本来の帯のウェイトを評価し直すと、保存済みの ``monthly.csv`` の ``at_excess_rs``・
  ``at_excess`` と一致する（6 桁で保存されているので、絶対差と相対差の小さいほうが 1e-5 未満）。

新しい格子の点や広い帯の成績は計算しない（本来の帯の作り直しと、t020 の再現だけ）。結果は
``output/guards.txt`` に書く。必ず通るべき確認（2・5 と t014 の 6）が通らなければ終了コード 1。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t029_band_credibility.guards``
"""

from __future__ import annotations

import sys
import time
import warnings

import pandas as pd

from auto_research.common.evaluate import evaluate_many
from auto_research.t029_band_credibility.run import (
    BASE,
    N_JOBS,
    OUT,
    PANEL,
    WIDE,
    build_many,
    identity_guards,
    load_scores,
    point_name,
    reproduction_guards,
)


def main() -> int:
    """確認 1・2・5・6 を行い、``output/guards.txt`` に書く。

    Returns:
        int: 終了コード（必ず通るべき確認がすべて通れば 0、通らなければ 1）。
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scores = load_scores()
    print(f"scores loaded in {time.time() - t0:.0f}s", flush=True)
    keys = (*PANEL, "t014")
    tasks = {point_name(k, *BASE): (k, *BASE) for k in keys}
    tasks[point_name("t014", *WIDE)] = ("t014", *WIDE)
    t1 = time.time()
    weights = build_many(tasks, scores)
    print(f"built {len(weights)} portfolios in {time.time() - t1:.0f}s", flush=True)
    guards, _ = identity_guards(weights, scores["t014"])
    t2 = time.time()
    evals = evaluate_many(
        {point_name(k, *BASE): weights[point_name(k, *BASE)] for k in keys},
        n_jobs=N_JOBS,
    )
    print(f"evaluated {len(evals)} portfolios in {time.time() - t2:.0f}s", flush=True)
    repro, ok = reproduction_guards(evals, keys)
    hard_ok = bool(guards.loc[guards["hard"].astype(bool), "ok"].astype(bool).all())
    hard_ok = hard_ok and ok["t014"]
    with pd.option_context("display.width", 200):
        text = (
            "identity guards (max |weight diff|; hard = must pass):\n"
            + guards.to_string(float_format=lambda x: f"{x:.3g}")
            + "\n\nreproduction guards (fresh evaluation vs saved monthly.csv, "
            "min(abs, rel) diff):\n"
            + repro.to_string(float_format=lambda x: f"{x:.3g}")
            + f"\n\nall hard guards passed: {hard_ok}\n"
            + "soft failures (rebuild differs from saved main): "
            + ", ".join(
                k
                for k in keys
                if not (bool(guards.loc[f"rebuild_{k}_vs_saved", "ok"]) and ok[k])
            )
            + "\n"
        )
    (OUT / "guards.txt").write_text(text)
    print(text, flush=True)
    print(f"total {time.time() - t0:.0f}s", flush=True)
    return 0 if hard_ok else 1


if __name__ == "__main__":
    sys.exit(main())
