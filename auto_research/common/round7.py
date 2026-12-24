"""第 7 ラウンドの共通部品: スコアの上乗せ・負け銘柄の拒否・学び直したスコア・族 (b) の判定。

- :func:`overlay`: ``cs_pct((1 − λ) × スコアのパーセンタイル + λ × シグナルのパーセンタイル)``。シグナルが
  無い銘柄はスコアのまま（合成の重みを残りで割り直す）。
- :func:`veto`: 負け銘柄の予測が上位 ``q`` の銘柄のスコアを 0.85 以下に抑える（新規には買わないが、
  保有中なら売りの基準 0.70 を割るまで持つ）。
- :func:`model_scores`: 目的変数・特徴量を替えて、t014 と同じ手順（リッジ + LightGBM 回帰、3 か月先、
  毎年末に学び直す）で学んだスコア。
- :func:`decide_b`: 族 (b)（学び直した新しいスコア）の判定。

Examples:
    >>> from auto_research.common.round7 import overlay
    >>> s = overlay(score, sig, 0.2)  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from . import ml
from .evaluate import Evaluation
from .portfolio import combine, cs_pct
from .round5 import paired

#: 拒否で抑えるスコアの上限（買いの基準 0.90 未満、売りの基準 0.70 以上）
VETO_CAP = 0.85


def overlay(score: pd.DataFrame, sig: pd.DataFrame, lam: float) -> pd.DataFrame:
    """スコアにシグナルを重み ``lam`` で上乗せする。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        sig (pd.DataFrame): 月末 × 銘柄のシグナル（大きいほど良い）。
        lam (float): シグナルの重み（0〜1）。

    Returns:
        pd.DataFrame: 合成したスコアのパーセンタイル。シグナルが無い銘柄はスコアのパーセンタイルのまま。

    Examples:
        >>> s = overlay(score, seas_same, 0.2)  # doctest: +SKIP
    """
    base = cs_pct(score)
    s = cs_pct(sig.reindex(index=base.index, columns=base.columns))
    mixed = combine(
        {"base": base, "sig": s}, {"base": 1.0 - lam, "sig": lam}, min_valid=0.0
    )
    return cs_pct(mixed.where(base.notna()))


def veto(score: pd.DataFrame, loser: pd.DataFrame, q: float) -> pd.DataFrame:
    """負け銘柄の予測が各月の上位 ``q`` の銘柄のスコアを :data:`VETO_CAP` 以下に抑える。

    Args:
        score (pd.DataFrame): 月末 × 銘柄のスコア。
        loser (pd.DataFrame): 月末 × 銘柄の「負け銘柄になる」予測（大きいほど負けやすい）。
        q (float): 拒否する割合（0.2 なら上位 20%）。

    Returns:
        pd.DataFrame: スコアのパーセンタイル（拒否した銘柄は :data:`VETO_CAP` 以下）。

    Examples:
        >>> v = veto(score, loser, 0.2)  # doctest: +SKIP
    """
    base = cs_pct(score)
    lp = cs_pct(loser.reindex(index=base.index, columns=base.columns))
    hit = lp >= 1.0 - q
    return base.where(~hit, np.minimum(base, VETO_CAP))


def _file_tag(path: Path) -> str:
    """ファイルの MD5 の先頭 6 桁（学習のキャッシュ名に付ける）。"""
    return hashlib.md5(path.read_bytes()).hexdigest()[:6]


def model_scores(
    name: str,
    build_xy: Callable[[], tuple[pd.DataFrame, pd.Series]],
    extra_files: tuple[Path, ...] = (),
) -> dict[str, pd.DataFrame]:
    """t014 と同じ手順（リッジ + LightGBM 回帰、3 か月先、毎年末に学び直す）でスコアを学ぶ。

    Args:
        name (str): キャッシュ名。
        build_xy (Callable[[], tuple[pd.DataFrame, pd.Series]]): 特徴量と目的変数を作る関数。
        extra_files (tuple[Path, ...]): キャッシュ名に MD5 を付けるファイル（特徴量のコードなど、
            :func:`ml.code_hash` に含まれないもの）。

    Returns:
        dict[str, pd.DataFrame]: ``main``（2 つの等ウェイト合成）、``ridge``、``lgbm``。

    Examples:
        >>> sc = model_scores("tail", lambda: (X, y))  # doctest: +SKIP
    """
    tag = "_".join([name, *(_file_tag(p) for p in extra_files)])
    return ml.blend(tag, build_xy, h=3)


def decide_b(
    evals: dict[str, Evaluation],
    ws: dict[str, pd.DataFrame],
    name: str = "main",
    blend_name: str = "blend",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """族 (b) の判定（t014 との差、期末に全部売った税、5,000 万ドルのインパクト、t014 との合成）。

    Args:
        evals (dict[str, Evaluation]): キー ``"t014_base"``、``"t014_{name}"``、``"t014_{blend_name}"`` を含む評価。
        ws (dict[str, pd.DataFrame]): 同じキーのウェイト。
        name (str): 本命の版の名前。
        blend_name (str): t014 と等ウェイトで合成した版の名前。

    Returns:
        tuple[pd.DataFrame, dict[str, object]]: 版ごとの差の表と判定の結果。

    Examples:
        >>> table, verdict = decide_b(evals, ws)  # doctest: +SKIP
    """
    base = "t014_base"
    rows = {}
    for n in (name, blend_name):
        key = f"t014_{n}"
        rows[n] = {
            "base_rs": evals[base].metrics["dev_at_excess_rs"],
            "new_rs": evals[key].metrics["dev_at_excess_rs"],
            **paired(evals[key], evals[base], ws[key], ws[base]),
            "tax_new": evals[key].metrics["dev_tax_drag_rs"],
            "turnover_new": evals[key].metrics["dev_turnover"],
        }
    table = pd.DataFrame(rows).T.astype(float)
    me, bl = table.loc[name], table.loc[blend_name]
    c1 = bool(me["diff"] > 0 and me["diff_t"] >= 1 and me["wins"] >= 2)
    c3 = bool(me["diff_liq"] >= 0)
    c4 = bool(me["diff_net50"] >= 0)
    c5 = bool(bl["diff"] >= 0)
    primary = c1 and c3 and c4 and c5
    verdict: dict[str, object] = {
        "c1_parent": c1,
        "diff": float(me["diff"]),
        "diff_t": float(me["diff_t"]),
        "wins": float(me["wins"]),
        "c3_liq": c3,
        "diff_liq": float(me["diff_liq"]),
        "c4_impact50": c4,
        "diff_net50": float(me["diff_net50"]),
        "c5_blend": c5,
        "blend_diff": float(bl["diff"]),
        "blend_diff_t": float(bl["diff_t"]),
        "primary": primary,
        "adopted_as": "main" if primary else "none",
        "adopted": primary,
    }
    return table, verdict


def run_family_a(
    trial: str,
    name: str,
    summary: str,
    builders: dict[str, Callable[[pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]],
    out: Path,
    score_fn: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, object]:
    """族 (a) のトライを走らせる: 10 スコアで組み、評価し、判定し、t014 × 本命を記録する。

    Args:
        trial (str): トライ ID。
        name (str): フォルダ名の後半。
        summary (str): results.csv の要約。
        builders (dict[str, Callable]): 名前 → スコアから (ウェイト, 記録) を作る関数。``"main"`` が本命、
            ほかは診断（t014 にだけ当てる）。
        out (Path): 出力先。
        score_fn (Callable | None): t014 のスコアから本命のスコアを作る関数（ロング・ショートの参考指標に
            使う）。``None`` なら t014 のスコアのまま。

    Returns:
        dict[str, object]: 判定の結果。

    Examples:
        >>> run_family_a("t035", "seasonality", "...", {"main": b}, Path("out"))  # doctest: +SKIP
    """
    import json

    from .evaluate import finish_trial
    from .round5 import decide, load_scores, run_panel, variant_table, write_decision

    out.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    evals, ws, _ = run_panel(builders, scores)
    table, verdict = decide(evals, ws, "main")
    table.to_csv(out / "panel.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)
    vt = variant_table(evals, ws, list(builders))
    vt.to_csv(out / "variants_vs_t014.csv", float_format="%.4f")
    print(vt.round(3).T.to_string(), flush=True)
    write_decision(verdict, out / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        trial,
        name,
        "t014",
        summary,
        ws["t014_main"],
        out,
        variants={k: evals[f"t014_{k}"] for k in builders if k != "main"},
        score=(score_fn or (lambda x: x))(scores["t014"]),
    )
    return verdict


def run_family_b(
    trial: str,
    name: str,
    summary: str,
    new: dict[str, pd.DataFrame],
    out: Path,
    diags: dict[str, pd.DataFrame] | None = None,
) -> dict[str, object]:
    """族 (b) のトライを走らせる: t014 の組み方で組み、評価し、判定し、本命を記録する。

    Args:
        trial (str): トライ ID。
        name (str): フォルダ名の後半。
        summary (str): results.csv の要約。
        new (dict[str, pd.DataFrame]): :func:`model_scores` の結果（``main``・``ridge``・``lgbm``）。
        out (Path): 出力先。
        diags (dict[str, pd.DataFrame] | None): 診断のスコア（名前 → スコア。``diag_{名前}`` として並べる）。
            ``None`` なら ``new`` の ``ridge``・``lgbm``（今までどおり）。

    Returns:
        dict[str, object]: 判定の結果。

    Examples:
        >>> run_family_b("t039", "right_tail", "...", model_scores("tail", xy), Path("out"))  # doctest: +SKIP
    """
    import json

    from .evaluate import evaluate_many, finish_trial
    from .round5 import check_base, load_scores, variant_table, write_decision
    from .taxbuild import tax_build

    out.mkdir(parents=True, exist_ok=True)
    t014 = load_scores()["t014"]
    blend = combine({"t014": cs_pct(t014), "new": cs_pct(new["main"])})
    if diags is None:
        diags = {"ridge": new["ridge"], "lgbm": new["lgbm"]}
    sc = {
        "base": t014,
        "main": new["main"],
        "blend": blend,
        **{f"diag_{k}": v for k, v in diags.items()},
    }
    ws = {f"t014_{k}": tax_build(s)[0] for k, s in sc.items()}
    check_base(ws["t014_base"])
    evals = evaluate_many(ws, n_jobs=5)
    table, verdict = decide_b(evals, ws)
    table.to_csv(out / "versions.csv", float_format="%.4f")
    print(table.round(3).to_string(), flush=True)
    names = [k for k in sc if k != "base"]
    vt = variant_table(evals, ws, names)
    vt.to_csv(out / "variants_vs_t014.csv", float_format="%.4f")
    print(vt.round(3).T.to_string(), flush=True)
    write_decision(verdict, out / "decision.txt")
    print(json.dumps(verdict, indent=1, default=str), flush=True)
    finish_trial(
        trial,
        name,
        "t014",
        summary,
        ws["t014_main"],
        out,
        variants={k: evals[f"t014_{k}"] for k in names if k != "main"},
        score=new["main"],
    )
    return verdict
