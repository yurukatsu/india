"""t025: MSCI の定期見直しで小型株指数からの除外が決まった保有銘柄を、発表の翌営業日に売る（本計算）。

t014 の保存済みウェイトのまま、除外の売りの執行日だけを変える（README の「戦略」）。

- 除外 (i, t) で、効力発生日 T の 9 営業日前 S の終値で売り、判断日 d_t まで MSCI India のプロキシ
  （``cw_msci``）に置き、0.40% を 1 回払う。月次リターンを
  ``R′ = (1 + R)(1 + B(S, d_t])(1 − 0.004) / (1 + r_i(S, d_t]) − 1`` に置き換えた表を、ポートフォリオの
  リターン・リバランス前のウェイト・3 つの税台帳に使う（:mod:`.overlay`）。
- 採用の条件（結果を見る前に決めた。4 つすべて。判定は切り捨てた台帳 ``at_excess_rs`` の差）:
  1. t014 との差: 平均 > 0、NW t ≥ 1、サブ期間 2/3 以上で正。
  2. 9 スコアに同じ上書き: 保存済みの monthly.csv との差が 7/9 以上で正（当たるイベントが無いスコアは合格）、
     差の平均 > 0。
  3. t014 の開発期間のイベントの、前月末ウェイトで加重した「避けた超過」 −(r_i − B) > 0。
  4. t014 との差 − 早めの売りごとに 5,000 万ドルのインパクト 1 回分 ≥ 0（2.5 億ドルも示す）。
- 診断（採否に使わない、t014 だけ）: (a) T−5 で売る、(b) 採用銘柄の買いを T の翌営業日に、(c) 見直し月に
  ユニバースから外れた保有銘柄すべて。t030 のための情報: i003 と t020 に同じ上書き。

``output/guards.json`` の確認が通っていて、確認したコードのハッシュが今のコードと同じときだけ走る。

実行: ``uv run python -m auto_research.tools.slot -- python -m auto_research.t025_msci_deletion_exec.run``
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    drifted_weights,
    trial_monthly,
)
from auto_research.t025_msci_deletion_exec import events as ev_mod
from auto_research.t025_msci_deletion_exec import overlay as ov
from auto_research.t025_msci_deletion_exec.saved import (
    GUARDS_JSON,
    PANEL,
    STACK,
    saved_monthly,
    saved_weights,
    source_hash,
    t014_score,
)

TRIAL = "t025"
NAME = "msci_deletion_exec"
PARENT = "t014"
SUMMARY = (
    "t014 のウェイトのまま、MSCI の定期見直しで小型株指数からの除外が決まった保有銘柄を、効力発生日の"
    " 9 営業日前（発表の翌営業日）の終値で売り、月末まで MSCI India に置く（0.40% のコスト）"
)
OUT = Path(__file__).resolve().parent / "output"
#: 条件 2 の勝ち数の下限
MIN_WINS: int = 7
#: 条件 4 の運用額（USD）
GUARD_AUM: float = 50e6
#: 条件 4 と並べて示す運用額（USD、判定には使わない）
REPORT_AUM: float = 250e6
#: 表に出す指標
KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_tax_drag_rs",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_tax_drag",
    "dev_pretax_excess",
    "dev_cost_drag",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_n_hold",
    "dev_ex_vs_ew",
]


def check_guards() -> dict[str, object]:
    """``output/guards.json`` を読み、確認が通っていて、コードのハッシュが今と同じかを確かめる。

    Returns:
        dict[str, object]: ``guards.json`` の中身。

    Raises:
        SystemExit: 確認が無い・通っていない・コードが変わっている・封印が解かれているとき。

    Examples:
        >>> check_guards()["passed"]  # doctest: +SKIP
        True
    """
    if config.unsealed():
        raise SystemExit("封印が解かれています（AUTO_RESEARCH_UNSEAL）")
    if not GUARDS_JSON.exists():
        raise SystemExit("確認（guards.py）をまだ走らせていません")
    g = json.loads(GUARDS_JSON.read_text())
    if not g.get("passed"):
        raise SystemExit("確認（guards.py）が通っていません")
    if g.get("source_hash") != source_hash():
        raise SystemExit("確認の後にコードが変わりました。guards.py を走らせ直す")
    return g


def guard_lines(g: dict[str, object]) -> str:
    """``guards.json`` の各確認の合否と主な値を、``decision.txt`` 用の行にする。

    Args:
        g (dict[str, object]): ``guards.json`` の中身。

    Returns:
        str: 1 確認 1 行（末尾に改行）。

    Examples:
        >>> guard_lines({"passed": True, "source_hash": "x", "checks": {"a": {"ok": True}}})
        'guards: passed=True source_hash=x\\n    a: ok=True\\n'
    """
    out = f"guards: passed={g['passed']} source_hash={g['source_hash']}\n"
    for name, v in dict(g["checks"]).items():
        if not isinstance(v, dict):
            continue
        if "ok" in v:
            vals = ", ".join(f"{k}={x}" for k, x in v.items() if k != "ok")
            out += f"    {name}: ok={v['ok']}" + (f" ({vals})" if vals else "") + "\n"
        elif all(isinstance(x, dict) and "ok" in x for x in v.values()):
            n_ok = sum(bool(x["ok"]) for x in v.values())
            worst = max(float(x.get("max_min_abs_rel_diff", 0.0)) for x in v.values())
            out += f"    {name}: ok={n_ok}/{len(v)} (worst={worst:.3g})\n"
        else:
            out += f"    {name}: {v}\n"
    return out


def diff_row(ev: Evaluation, base: pd.DataFrame) -> dict[str, float]:
    """親の保存済みの月次との差（切り捨てた台帳と従来の台帳）。

    Args:
        ev (Evaluation): 上書きした評価。
        base (pd.DataFrame): 親の保存済みの月次。

    Returns:
        dict[str, float]: ``diff_rs``・``diff_rs_t``・``wins_rs``・``diff_legacy``・``diff_legacy_t``・
        ``wins_legacy``。

    Examples:
        >>> diff_row(ev, trial_monthly("t014"))["diff_rs"]  # doctest: +SKIP
    """
    rs = compare_monthly(ev.monthly, base, "at_excess_rs")
    old = compare_monthly(ev.monthly, base)
    return {
        "diff_rs": rs["dev_diff_parent_rs"],
        "diff_rs_t": rs["dev_diff_parent_rs_t"],
        "wins_rs": rs["dev_sub_wins_rs"],
        "diff_legacy": old["dev_diff_parent"],
        "diff_legacy_t": old["dev_diff_parent_t"],
        "wins_legacy": old["dev_sub_wins"],
    }


def sub_diffs(ev: Evaluation, base: pd.DataFrame, col: str) -> dict[str, float]:
    """サブ期間ごとの差の平均（%/年）。

    Args:
        ev (Evaluation): 上書きした評価。
        base (pd.DataFrame): 親の保存済みの月次。
        col (str): 比べる列（``at_excess_rs`` など）。

    Returns:
        dict[str, float]: サブ期間の名前 → 差の平均（%/年）。

    Examples:
        >>> sub_diffs(ev, trial_monthly("t014"), "at_excess_rs")  # doctest: +SKIP
    """
    d = ev.monthly[col] - base[col].reindex(ev.monthly.index)
    return {
        k: float(d.loc[pd.Timestamp(a) : pd.Timestamp(b)].mean() * 1200)
        for k, (a, b) in config.SUB_PERIODS.items()
    }


def applied_held(audit: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """ポートフォリオが保有していて（w_{t−1,i} > 0）、上書きを当てた開発期間のイベント。

    Args:
        audit (pd.DataFrame): 監査の表。
        weights (pd.DataFrame): ウェイト。

    Returns:
        pd.DataFrame: :func:`overlay.held_events` の行のうち ``applied`` かつ t が開発期間のもの。

    Examples:
        >>> len(applied_held(audit, w14))  # doctest: +SKIP
    """
    h = ov.held_events(audit, weights)
    dev = (h["t"] > config.EVAL_START) & (h["t"] <= config.DEV_END)
    return h[(h["status"] == ov.APPLIED) & dev].reset_index(drop=True)


def yearly_counts(audit: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """年ごとの件数（全体の除外イベントと、t014 の保有中のもの）。

    Args:
        audit (pd.DataFrame): 全体の監査の表。
        held (pd.DataFrame): t014 が保有していた行（:func:`overlay.held_events`）。

    Returns:
        pd.DataFrame: 年 × 件数（``events``・``applied``・``excl_missing``・``excl_mismatch``・
        ``t014_held``・``t014_applied``・``t014_excluded``）と、t014 の加重平均の避けた超過（%）。

    Examples:
        >>> yearly_counts(audit, held)  # doctest: +SKIP
    """
    y = audit["t"].dt.year
    hy = held["t"].dt.year
    app = held[held["status"] == ov.APPLIED]
    w_avoid = (app["weight"] * app["avoided"]).groupby(app["t"].dt.year).sum()
    w_sum = app["weight"].groupby(app["t"].dt.year).sum()
    out = pd.DataFrame(
        {
            "events": audit.groupby(y).size(),
            "applied": (audit["status"] == ov.APPLIED).groupby(y).sum(),
            "excl_missing": (audit["status"] == ov.EXCL_MISSING).groupby(y).sum(),
            "excl_mismatch": (audit["status"] == ov.EXCL_MISMATCH).groupby(y).sum(),
            "t014_held": held.groupby(hy).size(),
            "t014_applied": (held["status"] == ov.APPLIED).groupby(hy).sum(),
            "t014_excluded": held["excluded"].groupby(hy).sum(),
            "t014_wavg_avoided_pct": w_avoid / w_sum * 100,
        }
    )
    out[out.columns[:-1]] = out[out.columns[:-1]].fillna(0).astype(int)
    return out


def main() -> None:
    """上書きを作り、t014・9 スコア・診断・積み重ねの情報を評価し、採否を決めて記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    pd.set_option("display.width", 220)
    guards = check_guards()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. 上書きした表（本命、診断 (a)・(b)・(c)）
    rev, _ = ev_mod.load_events()
    ret, _, days = ov.daily_inputs()
    rtn_port, audit, cal = ov.deletion_overlay(ev_mod.SELL_LAG)
    rtn_t5, audit_t5, _ = ov.deletion_overlay(ev_mod.DIAG_SELL_LAG)
    rtn_c, audit_c, _ = ov.coverage_overlay()
    w14 = ov.check_weights(saved_weights(PARENT))
    adds = rev[rev["kind"].isin(ov.ADD_KINDS)]
    rtn_b, audit_b = ov.additions_returns(w14, rtn_port, ret, adds, cal, days)

    # 2. 評価（9 スコア・積み重ねの情報・診断）と本命
    panel_w = {k: saved_weights(k) for k in (*PANEL, *STACK)}
    items: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {
        k: (w, rtn_port) for k, w in panel_w.items()
    }
    diag_items = {
        "t014_sell_T5": (w14, rtn_t5),
        "t014_with_additions": (w14, rtn_b),
        "t014_coverage_proxy": (w14, rtn_c),
    }
    evs = ov.evaluate_many_exec({**items, **diag_items}, n_jobs=4)
    ev_main = ov.evaluate_exec(w14, NAME, rtn_port)
    base14 = trial_monthly(PARENT)

    # 条件 1: t014 との差
    d14 = diff_row(ev_main, base14)
    c1 = d14["diff_rs"] > 0 and d14["diff_rs_t"] >= 1 and d14["wins_rs"] >= 2

    # 条件 2: 9 スコア
    rows = {}
    for k in PANEL:
        base = saved_monthly(k)
        n_app = len(applied_held(audit, panel_w[k]))
        r = diff_row(evs[k], base)
        r.update(
            {
                "base_rs": float(
                    base["at_excess_rs"].loc[config.EVAL_START : config.DEV_END].mean()
                    * 1200
                ),
                "overlay_rs": evs[k].metrics["dev_at_excess_rs"],
                "n_events": n_app,
                "pass": bool(n_app == 0 or r["diff_rs"] > 0),
            }
        )
        rows[k] = r
    panel = pd.DataFrame(rows).T
    panel.to_csv(OUT / "panel.csv", float_format="%.6g")
    wins = int(panel["pass"].astype(bool).sum())
    no_event = int((panel["n_events"] == 0).sum())
    panel_mean = float(panel["diff_rs"].astype(float).mean())
    c2 = wins >= MIN_WINS and panel_mean > 0

    # 条件 3: 避けた超過（t014 の保有中で上書きを当てた開発期間のイベント）
    held14 = ov.held_events(audit, w14)
    app14 = applied_held(audit, w14)
    w_avoid = float((app14["weight"] * app14["avoided"]).sum() / app14["weight"].sum())
    c3 = w_avoid > 0

    # 条件 4: 早めの売りごとに追加のインパクト
    pre = drifted_weights(ev_main.weights, rtn_port)
    liq = {}
    for aum in (GUARD_AUM, REPORT_AUM):
        extra = ov.extra_sale_impact(ev_main.weights, pre, app14, aum)
        ann = float(extra.loc[config.EVAL_START : config.DEV_END].mean() * 1200)
        liq[f"{aum / 1e6:.0f}m"] = {
            "extra_impact": ann,
            "diff_rs": d14["diff_rs"],
            "diff_rs_net": d14["diff_rs"] - ann,
        }
    liq_table = pd.DataFrame(liq).T
    liq_table.to_csv(OUT / "liquidity.csv", float_format="%.6g")
    net_guard = liq[f"{GUARD_AUM / 1e6:.0f}m"]["diff_rs_net"]
    net_report = liq[f"{REPORT_AUM / 1e6:.0f}m"]["diff_rs_net"]
    c4 = net_guard >= 0
    adopted = bool(c1 and c2 and c3 and c4)

    # 監査の表・件数・1 件あたり
    audit.to_csv(OUT / "audit_all.csv", index=False, float_format="%.6g")
    cols = ["t", "bid", "weight", "w_t", "S", "T", "d_t", "d_prev", "R", "r_i", "B"]
    cols += ["r_month", "n_missing", "avoided", "R_new", "status", "excluded"]
    held14[cols].to_csv(OUT / "audit_t014.csv", index=False, float_format="%.6g")
    yearly = yearly_counts(audit, held14)
    yearly.to_csv(OUT / "counts_by_year.csv", float_format="%.6g")
    all_app = audit[audit["status"] == ov.APPLIED]
    per_event = {
        "t014_held_events": len(held14),
        "t014_applied_events": len(app14),
        "t014_excluded_events": int(held14["excluded"].sum()),
        "t014_mean_weight": float(app14["weight"].mean()),
        "t014_mean_avoided": float(app14["avoided"].mean()),
        "t014_wavg_avoided": w_avoid,
        "t014_share_avoided_positive": float((app14["avoided"] > 0).mean()),
        "t014_w_t_max": float(held14["w_t"].max()),
        "all_events": len(audit),
        "all_applied": len(all_app),
        "all_mean_avoided": float(all_app["avoided"].mean()),
        "all_status": audit["status"].value_counts().to_dict(),
        "t5_status": audit_t5["status"].value_counts().to_dict(),
        "coverage_status": audit_c["status"].value_counts().to_dict(),
        "coverage_t014_applied": len(applied_held(audit_c, w14)),
        "additions_status": audit_b["status"].value_counts().to_dict()
        if len(audit_b)
        else {},
        "t014_event_months": int(app14["t"].nunique()),
    }
    audit_b.to_csv(OUT / "audit_additions_t014.csv", index=False, float_format="%.6g")
    ov.held_events(audit_c, w14).to_csv(
        OUT / "audit_coverage_t014.csv", index=False, float_format="%.6g"
    )
    (OUT / "events_summary.json").write_text(
        json.dumps(per_event, indent=1, ensure_ascii=False, default=str)
    )

    # 診断と積み重ねの情報（採否に使わない）
    diag = {}
    for k, ev in {
        **{k: evs[k] for k in diag_items},
        "main": ev_main,
    }.items():
        diag[k] = {
            **{m: ev.metrics.get(m, np.nan) for m in KEYS},
            **diff_row(ev, base14),
            **{
                f"sub_rs_{s}": v
                for s, v in sub_diffs(ev, base14, "at_excess_rs").items()
            },
        }
    diag_table = pd.DataFrame(diag).T
    diag_table.to_csv(OUT / "diagnostics.csv", float_format="%.6g")
    stack = {}
    for k in STACK:
        base = saved_monthly(k)
        stack[k] = {
            **diff_row(evs[k], base),
            "base_rs": float(
                base["at_excess_rs"].loc[config.EVAL_START : config.DEV_END].mean()
                * 1200
            ),
            "overlay_rs": evs[k].metrics["dev_at_excess_rs"],
            "n_events": len(applied_held(audit, panel_w[k])),
        }
    stack_table = pd.DataFrame(stack).T
    stack_table.to_csv(OUT / "stacking.csv", float_format="%.6g")

    subs = sub_diffs(ev_main, base14, "at_excess_rs")
    panel_txt = " ".join(
        f"{k}={float(panel.loc[k, 'diff_rs']):+.4f}({int(panel.loc[k, 'n_events'])})"
        for k in PANEL
    )
    decision = (
        "t025 decision (main metric: at_excess_rs, paired monthly diff vs saved t014; %/yr)\n"
        + guard_lines(guards)
        + f"(1) parent: diff_rs={d14['diff_rs']:+.4f} t={d14['diff_rs_t']:.3f} "
        f"wins={d14['wins_rs']:.0f}/3 ok={c1}\n"
        "    sub-periods: " + " ".join(f"{k}={v:+.4f}" for k, v in subs.items()) + "\n"
        f"(2) panel: wins={wins}/{len(PANEL)} (no affected event: {no_event}) "
        f"mean_diff_rs={panel_mean:+.4f} ok={c2}\n"
        f"    diff_rs(n events): {panel_txt}\n"
        f"(3) artefact: weighted avoided excess={w_avoid:+.6f} "
        f"({len(app14)} events) ok={c3}\n"
        f"(4) liquidity at ${GUARD_AUM / 1e6:.0f}M: diff_rs - extra impact = "
        f"{d14['diff_rs']:+.4f} - {liq[f'{GUARD_AUM / 1e6:.0f}m']['extra_impact']:.4f} "
        f"= {net_guard:+.4f} ok={c4}\n"
        f"    report at ${REPORT_AUM / 1e6:.0f}M (not used): "
        f"{d14['diff_rs']:+.4f} - {liq[f'{REPORT_AUM / 1e6:.0f}m']['extra_impact']:.4f} "
        f"= {net_report:+.4f}\n"
        f"legacy diff (not used): {d14['diff_legacy']:+.4f} "
        f"(t={d14['diff_legacy_t']:.3f}, wins={d14['wins_legacy']:.0f}/3)\n"
        f"adopted={adopted}\n"
    )
    (OUT / "decision.txt").write_text(decision)

    print(audit["status"].value_counts().to_string())
    print(yearly.to_string())
    print(json.dumps(per_event, indent=1, ensure_ascii=False, default=str))
    print(panel.to_string())
    print(liq_table.round(4).to_string())
    print(diag_table.round(3).to_string())
    print(stack_table.round(3).to_string())
    print(decision)

    variants = {k: evs[k] for k in diag_items}
    ov.finish_exec(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY + ("（採用）" if adopted else "（不採用）"),
        ev_main,
        OUT,
        variants=variants,
        score=t014_score(),
    )


if __name__ == "__main__":
    main()
