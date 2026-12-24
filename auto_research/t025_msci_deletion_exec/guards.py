"""t025 の確認（本計算の前に通す。上書きした評価の成績は読まない）。

- (a) 再現
  - 評価の写し :func:`overlay.evaluate_exec` に元の表の写しを渡すと、共通の ``evaluate()`` で t014 の
    保存済みウェイトを評価し直したものと、月次のすべての列・すべての指標で一致する（差 < 1e-12）。
  - 同じものが、t014 の保存済みの ``monthly.csv`` と保存の桁（``%.6g``）の範囲で一致する
    （各値の ``min(絶対差, 相対差)`` < 1e-5）。
  - 上書きした表を渡しても ``bm`` と ``ew`` は変わらない（差 < 1e-12。ほかの列は見ない）。
- (b) 手で計算した 1 件のイベント: ``tests/test_t025.py``（この確認の前に ``pytest`` で通す）。
- (c) 封印: 読み込んだイベントの行の日付がすべて 2021-12-31 以前。上書きした (月, 銘柄) はすべて
  2021-12 以前で、使った日付（S・T・d_t）も 2021-12-31 以前。封印が解かれていない。
- 計画に足した確認
  - 上書きで変わったセルが、監査の表の ``applied`` の行と一致する。キャッシュされた元の表は変わらない。
  - 9 スコア・t020・i003 の保存済みウェイトを元の表で評価し直すと、保存済みの ``monthly.csv`` と
    保存の桁の範囲で一致する（パネルとの差が、上書きだけの差になる）。

結果は ``output/guards.json``（``passed`` と、確認したコードのハッシュ）。``run.py`` はこれを見てから走る。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t025_msci_deletion_exec.guards``
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import evaluate
from auto_research.t025_msci_deletion_exec import events as ev_mod
from auto_research.t025_msci_deletion_exec import overlay as ov
from auto_research.t025_msci_deletion_exec.saved import (
    GUARDS_JSON,
    PANEL,
    STACK,
    column_diffs,
    saved_monthly,
    saved_weights,
    source_hash,
)

#: 共通の評価との一致の許容差
TOL_EXACT: float = 1e-12
#: 保存済みの monthly.csv（%.6g）との一致の許容差
TOL_SAVED: float = 1e-5


def overlay_cells_ok(
    rtn_port: pd.DataFrame,
    rtn: pd.DataFrame,
    audit: pd.DataFrame,
    next_month: bool = False,
) -> dict[str, object]:
    """上書きで変わったセルが監査の ``applied`` の行と一致し、すべて封印の内側かを確かめる。

    Args:
        rtn_port (pd.DataFrame): 上書きした表。
        rtn (pd.DataFrame): 上書きする前の表。
        audit (pd.DataFrame): 監査の表（列 ``t``・``bid``・``status``。日付の列 ``S``・``T``・``d_t``・``T1``
            があれば、それも封印の内側かを確かめる）。
        next_month (bool): True なら、書き換えるのは t の翌月の行（診断 (b) の採用）。

    Returns:
        dict[str, object]: ``n_changed``・``n_applied``・``same_cells``・``rows_sealed``・``dates_sealed``・``ok``。

    Examples:
        >>> overlay_cells_ok(rtn_port, rtn, audit)["ok"]  # doctest: +SKIP
        True
    """
    changed = ov.changed_cells(rtn_port, rtn)
    app = audit[audit["status"] == ov.APPLIED]
    shift = pd.offsets.MonthEnd(1) if next_month else pd.offsets.MonthEnd(0)
    applied = {
        (pd.Timestamp(t) + shift, b) for t, b in zip(app["t"], app["bid"], strict=True)
    }
    rows_sealed = all(t <= config.DEV_END for t, _ in changed)
    date_cols = [c for c in ("S", "T", "d_t", "T1") if c in app.columns]
    dates_sealed = bool(
        all((pd.to_datetime(app[c]) <= config.DEV_END).all() for c in date_cols)
    )
    same = changed == applied
    return {
        "n_changed": len(changed),
        "n_applied": len(applied),
        "same_cells": same,
        "rows_sealed": rows_sealed,
        "dates_sealed": dates_sealed,
        "ok": bool(same and rows_sealed and dates_sealed),
    }


def main() -> None:
    """確認をすべて行い、``output/guards.json`` に書く。1 つでも通らなければ終了コード 1。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    if config.unsealed():
        raise SystemExit(
            "封印が解かれています（AUTO_RESEARCH_UNSEAL）。t025 は封印中だけ走らせる"
        )
    GUARDS_JSON.parent.mkdir(parents=True, exist_ok=True)
    checks: dict[str, object] = {}

    # (c) 封印: イベントの表
    rev, eff = ev_mod.load_events()
    rev_max = max(rev["known"].max(), rev["date"].max())
    eff_max = max(eff["known"].max(), eff["effective"].max(), eff["last_day"].max())
    checks["c_events"] = {
        "review_rows": len(rev),
        "review_max_date": str(rev_max.date()),
        "effective_rows": len(eff),
        "effective_max_date": str(eff_max.date()),
        "ok": bool(rev_max <= config.DEV_END and eff_max <= config.DEV_END),
    }
    ret = data.daily("ret")
    checks["c_daily_max_date"] = {
        "max": str(ret.index.max().date()),
        "ok": bool(ret.index.max() <= config.DEV_END),
    }

    # 上書きした表（本命・診断 (a)・診断 (c)・診断 (b)）と、元の表が変わらないこと
    rtn = data.returns("rtn")
    snapshot = rtn.copy()
    rtn_port, audit, cal = ov.deletion_overlay(ev_mod.SELL_LAG)
    rtn_t5, audit_t5, _ = ov.deletion_overlay(ev_mod.DIAG_SELL_LAG)
    rtn_c, audit_c, _ = ov.coverage_overlay()
    w14 = saved_weights("t014")
    w14c = ov.check_weights(w14)
    _, _, days = ov.daily_inputs()
    adds = rev[rev["kind"].isin(ov.ADD_KINDS)]
    rtn_b, audit_b = ov.additions_returns(w14c, rtn_port, ret, adds, cal, days)
    checks["overlay_main"] = overlay_cells_ok(rtn_port, rtn, audit)
    checks["overlay_t5"] = overlay_cells_ok(rtn_t5, rtn, audit_t5)
    checks["overlay_coverage"] = overlay_cells_ok(rtn_c, rtn, audit_c)
    checks["overlay_additions"] = overlay_cells_ok(
        rtn_b, rtn_port, audit_b, next_month=True
    )
    checks["cache_not_mutated"] = {
        "ok": len(ov.changed_cells(data.returns("rtn"), snapshot)) == 0
    }
    checks["calendar"] = {
        "months": len(cal),
        "all_apply": bool(cal["apply"].all()),
        "T_le_d_t": bool((cal["T"] <= cal["d_t"]).all()),
        "ok": bool((cal["T"] <= cal["d_t"]).all()),
    }
    checks["audit_counts"] = audit["status"].value_counts().to_dict()
    # 保有中の除外銘柄は、t のウェイトが必ず 0（t のリバランスで全部売る）
    held14 = ov.held_events(audit, w14c)
    checks["held_sold_at_t"] = {
        "t014_held_events": len(held14),
        "ok": bool((held14["w_t"] == 0).all()),
    }

    # (a) 再現: 共通の evaluate と、保存済みの monthly.csv
    ev_common = evaluate(w14, "t014_common")
    ev_id = ov.evaluate_exec(w14, "t014_identity", rtn.copy())
    d_exact = column_diffs(ev_id.monthly, ev_common.monthly)
    same_cols = list(ev_id.monthly.columns) == list(ev_common.monthly.columns)
    keys = sorted(set(ev_id.metrics) | set(ev_common.metrics))
    m_diff = 0.0
    for k in keys:
        a, b = ev_id.metrics.get(k, np.nan), ev_common.metrics.get(k, np.nan)
        if np.isnan(a) and np.isnan(b):
            continue
        m_diff = max(m_diff, abs(a - b) if np.isfinite(a - b) else np.inf)
    checks["a_exact_vs_common"] = {
        "max_abs_diff": float(d_exact.max()),
        "worst_column": str(d_exact.idxmax()),
        "same_columns": same_cols,
        "metrics_max_abs_diff": m_diff,
        "ok": bool(same_cols and d_exact.max() < TOL_EXACT and m_diff < TOL_EXACT),
    }
    d_saved = column_diffs(ev_id.monthly, saved_monthly("t014"), relative=True)
    checks["a_saved_t014"] = {
        "max_min_abs_rel_diff": float(d_saved.max()),
        "worst_column": str(d_saved.idxmax()),
        "ok": bool(d_saved.max() < TOL_SAVED),
    }
    ev_over = ov.evaluate_exec(w14, "t014_overlay_bm_ew", rtn_port)
    d_bm = column_diffs(ev_over.monthly[["bm", "ew"]], ev_common.monthly[["bm", "ew"]])
    checks["a_bm_ew_unchanged"] = {
        "max_abs_diff": float(d_bm.max()),
        "ok": bool(d_bm.max() < TOL_EXACT),
    }
    del ev_over

    # 計画に足した確認: 9 スコア・t020・i003 の保存済みの monthly.csv の再現
    items = {k: (saved_weights(k), rtn.copy()) for k in (*PANEL, *STACK)}
    evs = ov.evaluate_many_exec(items, n_jobs=4)
    rep = {}
    for k in items:
        d = column_diffs(evs[k].monthly, saved_monthly(k), relative=True)
        rep[k] = {
            "max_min_abs_rel_diff": float(d.max()),
            "worst_column": str(d.idxmax()),
            "ok": bool(d.max() < TOL_SAVED),
        }
    checks["panel_saved_reproduction"] = rep

    flags = []
    for v in checks.values():
        if isinstance(v, dict) and "ok" in v:
            flags.append(bool(v["ok"]))
        elif isinstance(v, dict):
            flags += [bool(x["ok"]) for x in v.values() if isinstance(x, dict)]
    passed = all(flags)
    out = {"passed": passed, "source_hash": source_hash(), "checks": checks}
    GUARDS_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
