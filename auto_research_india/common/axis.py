"""構造の軸の合成（第 2 ラウンド）: 単独の評価で pass / strong のシグナルを、事前に決めた規則で合成する。

規則（[PLAN_round2.md](../PLAN_round2.md) の 4 節、結果を見る前に決めた）:

1. 系統ごとの走査（``analysis/s04``〜``s09`` の ``output/standalone.csv``）から、判定が ``strong`` か ``pass`` の
   シグナルを集める。
2. 向きをそろえたパーセンタイルにする。連続値はユニバース内の中央順位パーセンタイル（向き × 値）、フラグは
   向き +1 のフラグ銘柄 = 1、向き −1 のフラグ銘柄 = 0、フラグなし = 0.5（その月にフラグが 1 つも無ければ欠損）。
3. 横断面の順位相関の平均（開発期間）が 0.7 を超える組は、Q5 − EW の t が高い方だけを残す。
4. 残ったものの等ウェイト平均（その銘柄で値のある部品だけで平均する）。

Examples:
    >>> from auto_research_india.common import axis
    >>> table = axis.load_scans()  # doctest: +SKIP
    >>> names = axis.select(table)  # doctest: +SKIP
    >>> score = axis.composite(names)  # doctest: +SKIP
"""

from __future__ import annotations

import importlib
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, data

from . import standalone as sa
from .record import ARI_DIR

#: 走査のフォルダ → シグナルを作るモジュール（``auto_research_india.common`` の下）
SCANS: dict[str, str] = {
    "s04_own_standalone": "sig_ownership",
    "s05_hier_standalone": "sig_hier",
    "s06_event_standalone": "sig_events",
    "s07_retail_standalone": "sig_retail",
    "s08_group_standalone": "sig_groups",
    "s09_season_standalone": "sig_season",
}
#: 合成に入れる判定
KEEP_VERDICTS: tuple[str, ...] = ("strong", "pass")
#: これを超える相関の組は片方だけ残す
MAX_CORR: float = 0.7


def load_scans(root: Path = ARI_DIR / "analysis") -> pd.DataFrame:
    """系統ごとの走査の表をまとめて読む。

    Args:
        root (Path): ``analysis`` フォルダ。

    Returns:
        pd.DataFrame: 行 = シグナル（インデックスは名前）、列 = 走査の列 + ``scan``（フォルダ名）。

    Examples:
        >>> t = load_scans()  # doctest: +SKIP
        >>> t["verdict"].value_counts()  # doctest: +SKIP
    """
    frames = []
    for folder in SCANS:
        path = root / folder / "output" / "standalone.csv"
        if path.exists():
            # 判定の "n/a" を欠損にしない（pandas の既定の欠損の綴りに含まれる）
            t = pd.read_csv(path, index_col=0, keep_default_na=False, na_values=[""])
            t["scan"] = folder
            frames.append(t)
    if not frames:
        raise FileNotFoundError(root)
    return pd.concat(frames)


@cache
def _specs(module: str) -> dict[str, sa.Spec]:
    """モジュールの ``specs()`` を名前 → Spec の辞書で返す（キャッシュ）。

    Args:
        module (str): ``auto_research_india.common`` の下のモジュール名。

    Returns:
        dict[str, sa.Spec]: 名前 → Spec。
    """
    mod = importlib.import_module(f"auto_research_india.common.{module}")
    return {s.name: s for s in mod.specs()}


def spec_of(name: str, table: pd.DataFrame) -> sa.Spec:
    """名前から Spec を取り出す（走査の表の ``scan`` 列でモジュールを決める）。

    Args:
        name (str): シグナル名。
        table (pd.DataFrame): :func:`load_scans` の表。

    Returns:
        sa.Spec: シグナル。

    Examples:
        >>> spec_of("own:psu", load_scans()).sign  # doctest: +SKIP
        -1
    """
    module = SCANS[str(table.loc[name, "scan"])]
    return _specs(module)[name]


def signed_pct(spec: sa.Spec) -> pd.DataFrame:
    """向きをそろえたパーセンタイル（規則の 2）。

    Args:
        spec (sa.Spec): シグナル。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の 0〜1（構成銘柄のみ、欠損は NaN）。

    Examples:
        >>> p = signed_pct(spec)  # doctest: +SKIP
    """
    p = sa._signed_panel(spec)
    if spec.kind == "flag":
        mem, _ = sa._base()
        any_flag = p.any(axis=1)
        hit = 1.0 if spec.sign > 0 else 0.0
        out = pd.DataFrame(
            np.where(p.to_numpy(), hit, 0.5), index=p.index, columns=p.columns
        )
        out = out.where(mem)
        out.loc[~any_flag] = np.nan
        return out
    return sa._pct(p)


def mean_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """2 つのパネルの横断面の順位相関の、開発期間の平均。

    Args:
        a (pd.DataFrame): スコア月 × 銘柄。
        b (pd.DataFrame): 同上。

    Returns:
        float: 平均の相関（共通の有効な銘柄が 20 未満の月は除く）。

    Examples:
        >>> x = pd.DataFrame([[1.0, 2.0, 3.0] * 10], index=pd.to_datetime(["2015-01-31"]))
        >>> round(mean_corr(x, x), 6)
        1.0
    """
    a = a.loc[config.EVAL_START : config.DEV_END]
    b = b.reindex_like(a)
    ok = a.notna() & b.notna()
    c = a.where(ok).rank(axis=1).corrwith(b.where(ok).rank(axis=1), axis=1)
    c = c[ok.sum(axis=1) >= 20]
    return float(c.mean()) if len(c) else np.nan


def select(
    table: pd.DataFrame,
    verdicts: tuple[str, ...] = KEEP_VERDICTS,
    max_corr: float = MAX_CORR,
) -> tuple[list[str], pd.DataFrame]:
    """合成に入れるシグナルを選ぶ（規則の 1 と 3）。

    Args:
        table (pd.DataFrame): :func:`load_scans` の表。
        verdicts (tuple[str, ...]): 入れる判定。
        max_corr (float): 相関の上限。

    Returns:
        tuple[list[str], pd.DataFrame]: 残したシグナル名（t の高い順）と、候補どうしの相関の表。

    Examples:
        >>> names, corr = select(load_scans())  # doctest: +SKIP
    """
    cand = table[table["verdict"].isin(verdicts)].sort_values(
        "dev_q5_ew_t", ascending=False
    )
    names = list(cand.index)
    pcts = {n: signed_pct(spec_of(n, table)) for n in names}
    corr = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            corr.loc[a, b] = corr.loc[b, a] = mean_corr(pcts[a], pcts[b])
    kept: list[str] = []
    for n in names:
        if all(not (abs(corr.loc[n, k]) > max_corr) for k in kept):
            kept.append(n)
    return kept, corr


def composite(names: list[str], table: pd.DataFrame) -> pd.DataFrame:
    """向きをそろえたパーセンタイルの等ウェイト平均（規則の 4）。

    Args:
        names (list[str]): シグナル名。
        table (pd.DataFrame): :func:`load_scans` の表。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の合成スコア（0〜1、高いほど良い。どの部品も無い銘柄は NaN）。

    Examples:
        >>> s = composite(["own:psu", "ret:hi52"], load_scans())  # doctest: +SKIP
    """
    return composite_specs([spec_of(n, table) for n in names])


def composite_specs(specs: list[sa.Spec]) -> pd.DataFrame:
    """Spec の一覧から、向きをそろえたパーセンタイルの等ウェイト平均を作る（:func:`composite` の本体）。

    走査の表に無いシグナル（データの出どころを替えた版など）を部品にするときに使う。

    Args:
        specs (list[sa.Spec]): 部品。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の合成スコア（0〜1、どの部品も無い銘柄は NaN）。

    Examples:
        >>> s = composite_specs([spec_of("own:mps", load_scans())])  # doctest: +SKIP
    """
    parts = [signed_pct(sp) for sp in specs]
    stack = np.stack([p.to_numpy(dtype=float) for p in parts])
    cnt = np.isfinite(stack).sum(axis=0)
    avg = np.where(cnt > 0, np.nansum(stack, axis=0) / np.maximum(cnt, 1), np.nan)
    ref = parts[0]
    out = pd.DataFrame(avg, index=ref.index, columns=ref.columns)
    return out.where(data.members().reindex_like(out).fillna(False))
