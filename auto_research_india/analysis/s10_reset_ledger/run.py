"""s10: 税の台帳を切り捨てた評価（auto_research の第 4 ラウンドの主指標）で、結果を確かめ直す。

背景: auto_research の a06 で、税の台帳を 2008-01 から回すと、2008 年の暴落の中で実現した短期の損が繰り越され、
2009〜13 年の益の税を消していたことが分かった（t014 では開発期間の月の 42% で税がゼロ）。実際の運用の開始時に
このような繰り越しの損は無い。auto_research は第 4 ラウンドから、2009-01-31 の売買の前に台帳を切り捨てた税後超過
（``_rs`` の列）を主指標にしている。この変更は auto_research_india の第 2 ラウンドの計画を書いた後に入った。

auto_research_india の判断（第 1 ラウンドの採否、第 2 ラウンドの判定）は、その時の主指標（従来の台帳）で決めた
ものなので変えない。ここでは、切り捨てた台帳で見ても結論が変わらないかを確かめる。

1. 第 1 ラウンドのトライ（i001〜i006）: 保存したウェイトを評価し直す。従来の指標が保存済みと一致することを
   確かめてから、``output/monthly.csv`` と ``metrics.json`` に切り捨てた台帳の列を足し、results.csv の ``_rs`` の列
   （t014 との差を含む）を埋める（auto_research の a06 と同じ手順）。
2. 第 2 ラウンドの走査: Q5 − EW の t ≥ 2 のシグナル（税後の条件で判定が変わりうるもの）を評価し直し、
   ロングオンリーの対 EW を切り捨てた台帳でも出す。``_rs`` で判定し直したときに変わるものを示す。

第 2 ラウンドのトライ（i000・i007〜i011）は、それぞれの ``run.py`` を流し直して ``_rs`` の列を埋める
（:func:`auto_research_india.common.record.compare_table` が ``_rs`` の差も出す）。

3. 感度: 切り捨てた台帳で判定を落とした部品を除いて、構造の軸（i007 の本命）を組み直す。

出力（``output/``）: ``round1_rs.csv``（第 1 ラウンドのトライ）、``signals_rs.csv``（走査のシグナル）、
``sensitivity_rs.csv``（部品を減らした構造の軸）。

実行: ``uv run python -m auto_research_india.analysis.s10_reset_ledger.run [round1|signals|sensitivity]``
（各 10 分ほど）
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config
from auto_research.common.evaluate import (
    Evaluation,
    compare_monthly,
    evaluate_many,
    update_columns,
)
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import ARI_DIR, trial_monthly

OUT = Path(__file__).resolve().parent / "output"
#: 第 1 ラウンドのトライ
ROUND1: list[str] = ["i001", "i002", "i003", "i004", "i005", "i006"]
#: results.csv に書き足す指標（auto_research の a06 と同じ）
RS_KEYS: list[str] = [
    "dev_at_excess_rs",
    "dev_at_excess_rs_t",
    "dev_tax_drag_rs",
    "dev_at_excess_rs_liq",
    "dev_at_excess_rs_2009_13",
    "dev_at_excess_rs_2014_17",
    "dev_at_excess_rs_2018_21",
]


def trial_dir(trial: str) -> Path:
    """トライ ID → フォルダ（``auto_research_india/i001_*`` など）。

    Args:
        trial (str): トライ ID。

    Returns:
        Path: フォルダ。

    Raises:
        FileNotFoundError: フォルダが 1 つに決まらないとき。

    Examples:
        >>> trial_dir("i003").name  # doctest: +SKIP
        'i003_psu_substitute'
    """
    hits = sorted(p for p in ARI_DIR.glob(f"{trial}_*") if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(f"{trial}: {hits}")
    return hits[0]


def check_reproduced(trial: str, folder: Path, ev: Evaluation) -> float:
    """従来の指標が保存済みと一致することを確かめる（何も書かない）。

    月次系列は、値（絶対・相対のずれの小さい方が 1e-5 未満）と欠損の位置の両方が一致することを求める。

    Args:
        trial (str): トライ ID。
        folder (Path): トライのフォルダ。
        ev (Evaluation): 評価し直した結果（従来の列 + 切り捨てた台帳の列）。

    Returns:
        float: 保存済みの月次系列との最大のずれ（絶対・相対の小さい方）。

    Raises:
        AssertionError: 従来の指標が保存済みと一致しないとき。

    Examples:
        >>> check_reproduced("i003", trial_dir("i003"), ev)  # doctest: +SKIP
        0.0
    """
    saved = pd.read_csv(
        folder / "output" / "monthly.csv", index_col=0, parse_dates=True
    )
    old_cols = [c for c in saved.columns if c in ev.monthly.columns]
    new = ev.monthly[old_cols].reindex(saved.index)
    assert new.index.equals(ev.monthly.index), f"{trial}: 月が保存済みと違う"
    assert new.isna().equals(saved[old_cols].isna()), (
        f"{trial}: 欠損の位置が保存済みと違う"
    )
    gap = (new - saved[old_cols]).abs().to_numpy()
    rel = gap / np.maximum(saved[old_cols].abs().to_numpy(), 1e-9)
    worst = float(np.nan_to_num(np.minimum(gap, rel), nan=0.0).max())
    assert worst < 1e-5, f"{trial}: monthly.csv が再現しない（{worst:.2e}）"
    res = pd.read_csv(config.RESULTS_CSV, dtype={"trial": str}).set_index("trial")
    old = float(res.loc[trial, "dev_at_excess"])
    assert abs(round(ev.metrics["dev_at_excess"], 4) - old) < 2e-4, (
        f"{trial}: dev_at_excess が再現しない（{ev.metrics['dev_at_excess']:.4f} vs {old:.4f}）"
    )
    return worst


def save_rs(folder: Path, ev: Evaluation) -> None:
    """``monthly.csv`` と ``metrics.json`` に、切り捨てた台帳の列を足して書き直す。

    :func:`check_reproduced` で全トライを確かめてから呼ぶ（従来の列は保存済みと同じ値のまま）。

    Args:
        folder (Path): トライのフォルダ。
        ev (Evaluation): 評価し直した結果。

    Returns:
        None

    Examples:
        >>> save_rs(trial_dir("i003"), ev)  # doctest: +SKIP
    """
    out = folder / "output"
    ev.monthly.to_csv(out / "monthly.csv", float_format="%.6g")
    mpath = out / "metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {}
    for k in RS_KEYS:
        v = ev.metrics.get(k, np.nan)
        metrics[k] = None if pd.isna(v) else float(v)
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=1))


def round1() -> pd.DataFrame:
    """第 1 ラウンドのトライを切り捨てた台帳でも評価し、results.csv の ``_rs`` の列を埋める。

    Returns:
        pd.DataFrame: 行 = トライ、列 = 2 つの台帳の税後超過と t014 との差。

    Examples:
        >>> round1()  # doctest: +SKIP
    """
    dirs = {t: trial_dir(t) for t in ROUND1}
    weights = {t: pd.read_pickle(d / "output" / "weights.pkl") for t, d in dirs.items()}
    evals = evaluate_many(weights, n_jobs=3)
    base = trial_monthly("t014")
    assert "at_excess_rs" in base.columns, "t014 の月次系列に at_excess_rs が無い"
    # 全トライの再現を確かめてから書く（途中で失敗しても、どのファイルも書き換えない）
    gaps = {t: check_reproduced(t, d, evals[t]) for t, d in dirs.items()}
    rows = {}
    for t, d in dirs.items():
        ev = evals[t]
        worst = gaps[t]
        save_rs(d, ev)
        old = compare_monthly(ev.monthly, base)
        new = compare_monthly(ev.monthly, base, "at_excess_rs")
        update_columns(t, {**{k: ev.metrics[k] for k in RS_KEYS}, **new})
        rows[t] = {
            "at_excess": ev.metrics["dev_at_excess"],
            "at_excess_rs": ev.metrics["dev_at_excess_rs"],
            "tax": ev.metrics["dev_tax_drag"],
            "tax_rs": ev.metrics["dev_tax_drag_rs"],
            **old,
            **new,
            "max_gap": worst,
        }
    return pd.DataFrame(rows).T


def strong_enough(table: pd.DataFrame) -> list[str]:
    """税後の条件で判定が変わりうるシグナル（Q5 − EW の t ≥ 2、有効な月が足りるもの）。

    Args:
        table (pd.DataFrame): :func:`auto_research_india.common.axis.load_scans` の表。

    Returns:
        list[str]: シグナル名（t の高い順）。

    Examples:
        >>> t = pd.DataFrame({"dev_q5_ew_t": [2.5, 1.0, 3.0], "verdict": ["pass", "fail", "n/a"]},
        ...                  index=["a", "b", "c"])
        >>> strong_enough(t)
        ['a']
    """
    ok = (pd.to_numeric(table["dev_q5_ew_t"], errors="coerce") >= 2.0) & (
        table["verdict"] != "n/a"
    )
    return list(table[ok].sort_values("dev_q5_ew_t", ascending=False).index)


def signals() -> pd.DataFrame:
    """走査のシグナルのうち t ≥ 2 のものを評価し直し、ロングオンリーの対 EW を 2 つの台帳で並べる。

    Returns:
        pd.DataFrame: 行 = シグナル、列 = 判定（従来 / 切り捨て）と対 EW（従来 / 切り捨て）。

    Examples:
        >>> signals()  # doctest: +SKIP
    """
    table = axis.load_scans()
    names = strong_enough(table)
    specs = [axis.spec_of(n, table) for n in names]
    tab, _ = sa.scan(specs, n_jobs=2)
    rows = {}
    for n in names:
        m = tab.loc[n].to_dict()
        m_rs = dict(m)
        if "dev_lo_vs_ew_rs" in m:
            m_rs["dev_lo_vs_ew"] = m["dev_lo_vs_ew_rs"]
        verdict_rs, reasons_rs = sa.judge(m_rs)
        rows[n] = {
            "scan": table.loc[n, "scan"],
            "kind": table.loc[n, "kind"],
            "verdict_saved": table.loc[n, "verdict"],
            "verdict": m["verdict"],
            "verdict_rs": verdict_rs,
            "reasons_rs": reasons_rs,
            "q5_ew": m.get("dev_q5_ew"),
            "q5_ew_t": m.get("dev_q5_ew_t"),
            "lo_vs_ew": m.get("dev_lo_vs_ew"),
            "lo_vs_ew_rs": m.get("dev_lo_vs_ew_rs"),
            "hy_vs_ew": m.get("dev_hy_vs_ew"),
            "hy_vs_ew_rs": m.get("dev_hy_vs_ew_rs"),
        }
    out = pd.DataFrame(rows).T
    out["changed"] = out["verdict"] != out["verdict_rs"]
    out["reproduced"] = out["verdict"] == out["verdict_saved"]
    return out


def sensitivity() -> pd.DataFrame:
    """切り捨てた台帳で判定を落とした部品を除いて、構造の軸（i007 の本命）を組み直す（感度）。

    ``output/signals_rs.csv`` で ``verdict_rs`` が pass / strong でなくなった i007 の部品を除き、残りの部品で同じ規則の
    合成・同じ組み方（上位 20% で買い、上位 40% から落ちたら売る）にして、i007 の本命と同じ月どうしで比べる。

    Returns:
        pd.DataFrame: 行 = 版（``i007_main``・``rs_components``）、列 = 部品の数・税後超過（2 つの台帳）・
            i007 の本命との差（2 つの台帳）。

    Examples:
        >>> sensitivity()  # doctest: +SKIP
    """
    from auto_research.common.evaluate import evaluate
    from auto_research_india.i007_structure_axis.run import components

    sig = pd.read_csv(OUT / "signals_rs.csv", index_col=0)
    table = axis.load_scans()
    comps, _ = components(table)
    main = comps["main"]
    dropped = [n for n in main if sig.loc[n, "verdict_rs"] not in ("pass", "strong")]
    kept = [n for n in main if n not in dropped]
    base = trial_monthly("i007")
    w = sa.topq_weights(axis.composite(kept, table), exit=sa.HY_EXIT)
    ev = evaluate(w, "rs_components")
    rows = {
        "i007_main": {
            "n_parts": len(main),
            "at_excess": float(
                base["at_excess"].loc[config.EVAL_START : config.DEV_END].mean() * 1200
            ),
            "at_excess_rs": float(
                base["at_excess_rs"].loc[config.EVAL_START : config.DEV_END].mean()
                * 1200
            ),
        },
        "rs_components": {
            "n_parts": len(kept),
            "at_excess": ev.metrics["dev_at_excess"],
            "at_excess_rs": ev.metrics["dev_at_excess_rs"],
            **compare_monthly(ev.monthly, base),
            **compare_monthly(ev.monthly, base, "at_excess_rs"),
            "dropped": "、".join(dropped),
        },
    }
    return pd.DataFrame(rows).T


def main(parts: list[str]) -> None:
    """指定した部分を実行して保存する。

    Args:
        parts (list[str]): ``"round1"`` / ``"signals"`` / ``"sensitivity"``（空なら前の 2 つ）。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    parts = parts or ["round1", "signals"]
    if "round1" in parts:
        r1 = round1()
        r1.round(4).to_csv(OUT / "round1_rs.csv")
        print(r1.round(3).to_string())
    if "signals" in parts:
        sg = signals()
        sg.to_csv(OUT / "signals_rs.csv")
        print(sg.to_string())
    if "sensitivity" in parts:
        se = sensitivity()
        se.to_csv(OUT / "sensitivity_rs.csv")
        print(se.to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
