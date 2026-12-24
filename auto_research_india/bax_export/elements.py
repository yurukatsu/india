"""「二軸 + S」（``two_axis_s_r3``）の要素ごとのスコアを、bax の alpha 入力の形式で書き出す。

要素だけで最適化したときの成績を比べるためのもの。入力は次の 5 本で、3 本を新しく作り、2 本は既存のスリーブをそのまま使う。

=================== ============================ ======================================
要素                 スコア（``composite/`` の下） 中身
=================== ============================ ======================================
財務規律             ``sleeve_d``（既存）          D
リビジョン           ``sleeve_a_fill``             A。値の無い構成銘柄を 0（中立）で埋めたもの
インド市場 合成前    ``sleeve_b``（既存）          B（モメンタム + CGO）
インド市場 S 単体    ``axis_s_r3``                 S（10 シグナルの平均、``rev3r`` 版）
インド市場 合成後    ``axis_bs_r3``                B : S = 0.5 : 0.5（``two_axis_s_r3`` の中の比率）
=================== ============================ ======================================

値は各月の構成銘柄の中の Blom 正規スコア（``two_axis_s_r3`` と同じ尺度）。封印の扱いは :mod:`.run` と同じで、
2026-07 まで作る。``--check`` は、封印中の別のプロセスで作った値と 2021-12 までを突き合わせる。

実行::

    uv run python -m auto_research_india.bax_export.elements           # 書き出し
    uv run python -m auto_research_india.bax_export.elements --check   # 封印中の値との突き合わせも行う
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd

from auto_research_india.bax_export import run as bx

#: S から作る要素のスコア名 → 部品の重み（:data:`run.WEIGHTS` のキー）
BLENDS: dict[str, dict[str, float]] = {
    "axis_s_r3": {"S": 1.0},
    "axis_bs_r3": {"b": 0.5, "S": 0.5},
}
#: 予想改訂の欠けを 0 で埋めたスコアの名前
FILLED_A: str = "sleeve_a_fill"
SEALED_PATH: Path = bx.CHECK_DIR / "sealed_elements.pkl"


def fill_neutral(z: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """値の無い構成銘柄を 0（正規スコアの平均 = 中立）で埋め、構成銘柄でない銘柄は NaN にする。

    Args:
        z (pd.DataFrame): スコア月 × 銘柄の正規スコア。
        members (pd.DataFrame): スコア月 × 銘柄の構成銘柄の真偽。

    Returns:
        pd.DataFrame: ``members`` と同じ形。元の値がある銘柄の値は変えない。``z`` に無い月は NaN のまま。

    Examples:
        >>> i = pd.to_datetime(["2015-01-31"])
        >>> z = pd.DataFrame({"A": [1.2], "B": [float("nan")]}, index=i)
        >>> m = pd.DataFrame({"A": [True], "B": [True], "C": [True], "D": [False]}, index=i)
        >>> fill_neutral(z, m).iloc[0].tolist()
        [1.2, 0.0, 0.0, nan]
    """
    m = members.fillna(False).astype(bool)
    x = z.reindex(index=m.index, columns=m.columns)
    has_month = x.notna().any(axis=1)
    return x.fillna(0.0).where(m).where(has_month, axis=0)


def build() -> dict[str, pd.DataFrame]:
    """新しく書き出す 3 本の正規スコアを作る。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → スコア月 × 銘柄（構成銘柄のみ、高いほど良い）。

    Examples:
        >>> build()["axis_s_r3"]  # doctest: +SKIP
    """
    from auto_research.common import data
    from auto_research_india.i010_distortion_axis_v2.run import blend

    parts = bx.build_parts("r3")
    out = {
        name: bx.blom(blend({k: parts[k] for k in w}, w)) for name, w in BLENDS.items()
    }
    a = parts["a"]
    out[FILLED_A] = fill_neutral(a, data.members().reindex(index=a.index))
    return out


def sealed_elements() -> None:
    """封印中（このプロセスでは封印を解かない）の値を作って :data:`SEALED_PATH` に保存する。"""
    SEALED_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(build(), SEALED_PATH)


def check(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """封印中に別のプロセスで作った値と、2021-12 までを突き合わせる。

    Args:
        scores (dict[str, pd.DataFrame]): 封印を解いて作った :func:`build` の出力。

    Returns:
        pd.DataFrame: スコア名 × :func:`run.compare_sealed` の項目。

    Examples:
        >>> check(build())  # doctest: +SKIP
    """
    env = {k: v for k, v in os.environ.items() if k != "AUTO_RESEARCH_UNSEAL"}
    subprocess.run(
        [sys.executable, "-m", "auto_research_india.bax_export.elements", "--sealed"],
        check=True,
        env=env,
        cwd=bx.ROOT,
    )
    sealed = pd.read_pickle(SEALED_PATH)
    return pd.DataFrame(
        {n: bx.compare_sealed(x, sealed[n]) for n, x in scores.items()}
    ).T.rename_axis("score")


def main(argv: list[str] | None = None) -> None:
    """書き出し（``--check`` で封印中の値との突き合わせ、``--sealed`` は突き合わせ用の内部の呼び出し）。

    Args:
        argv (list[str] | None): コマンドラインの引数。
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("--sealed", action="store_true")
    args = p.parse_args(argv)
    warnings.simplefilter("ignore", category=RuntimeWarning)
    if args.sealed:
        sealed_elements()
        return
    bx.extend_to(bx.END)
    scores = build()
    for name, z in scores.items():
        months = bx.write_values(z, bx.COMPOSITE_DIR / name, name)
        print(f"{name}: {len(months)} files, {months[0]}–{months[-1]}")
    if args.check:
        res = check(scores)
        res.to_csv(SEALED_PATH.with_suffix(".csv"))
        print(res.to_string())


if __name__ == "__main__":
    main()
