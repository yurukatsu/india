"""「二軸 + S」（i011 の本命）を bax の alpha 入力の形式で書き出す。

スコア（i011 と同じ作り方）: 構成銘柄の中のパーセンタイルの加重平均
``sleeve_a : sleeve_b : S : sleeve_d = 1 : 0.5 : 0.5 : 1``（その銘柄にある部品だけで平均）。S は構造の軸
（i007 の本命: 第 2 ラウンドで pass / strong の事前に登録した 10 本を、向きをそろえたパーセンタイルの等ウェイトで
合成したもの）。書き出す値は、各月の構成銘柄の中で Blom 正規スコアにしたもの（``composite/comp_ew`` と同じ尺度。
順位は変わらない）。

出力: ``input/msci_india_imi/alpha/composite/two_axis_s/YYYYMM.dat``（``#bid two_axis_s`` + 空白区切り、
ファイル ``YYYYMM`` = スコア月）。bax の ``fn_alpha`` には ``.../composite/two_axis_s/$L.dat`` を指定する。

期間: 2008-01〜2026-07。2022-01 以降は封印期間なので、ユーザーの許可（2026-12-24）を得て封印を解いて
（``AUTO_RESEARCH_UNSEAL=1``）シグナルの入力を読む。2026-07 はリターンの無い最新月で、封印の最終スコア月
（``HOLDOUT_END`` = 2026-06）より 1 か月先まで読み込みを延ばす。この延長のキャッシュは ``cache/bax_export/`` に分け、
封印中・封印解除時の既存のキャッシュと混ぜない。

確認: ``--check`` は、封印中（別のプロセス）に作ったスコアと 2021-12 までが一致するかを見る（先読みの確認）。

実行::

    uv run python -m auto_research_india.bax_export.run            # 書き出し（20 分ほど）
    uv run python -m auto_research_india.bax_export.run --check    # 封印中の値との突き合わせ（さらに 20 分ほど）
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

NAME: str = "two_axis_s"
#: 版 → スコア名。``r3`` は S の ``hier:peer_rev`` を ``core/rev3r`` から作った版（:mod:`.peer_rev_core`）に差し替えたもの
VARIANTS: dict[str, str] = {"main": NAME, "r3": "two_axis_s_r3"}
#: 書き出す最後のスコア月
END: pd.Timestamp = pd.Timestamp("2026-07-31")
#: 部品の重み（i011 の本命）
WEIGHTS: dict[str, float] = {"a": 1.0, "b": 0.5, "S": 0.5, "d": 1.0}
#: S の部品（i007 の本命。選び直した結果がこれと違えば止める）
S_COMPONENTS: frozenset[str] = frozenset(
    {
        "ev:lc_hit",
        "ev:uc_hit",
        "ret:lc_12m",
        "tax:st_gain",
        "hier:peer_rev",
        "ev:news_up",
        "ev:prom_cut",
        "ret:uc_12m",
        "own:mps",
        "own:prom_sell3",
    }
)
ROOT = Path(__file__).resolve().parents[2]
COMPOSITE_DIR = ROOT / "input" / "msci_india_imi" / "alpha" / "composite"
OUT_DIR = COMPOSITE_DIR / NAME
CHECK_DIR = Path(__file__).resolve().parent / "output"


def check_path(variant: str) -> Path:
    """封印中のスコアの保存先（``main`` は ``sealed_score.pkl``、ほかは ``sealed_score_{variant}.pkl``）。

    Args:
        variant (str): :data:`VARIANTS` のキー。

    Returns:
        Path: 保存先。

    Examples:
        >>> check_path("r3").name
        'sealed_score_r3.pkl'
    """
    stem = "sealed_score" if variant == "main" else f"sealed_score_{variant}"
    return CHECK_DIR / f"{stem}.pkl"


def blom(values: pd.DataFrame) -> pd.DataFrame:
    """各行（月）の中で Blom 正規スコア Φ⁻¹((rank − 3/8) / (n + 1/4)) にする（同順位は平均順位、NaN はそのまま）。

    Args:
        values (pd.DataFrame): 月 × 銘柄のスコア。

    Returns:
        pd.DataFrame: 同じ形の正規スコア。

    Examples:
        >>> df = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [np.nan]})
        >>> blom(df).round(3).iloc[0].tolist()
        [-0.869, 0.0, 0.869, nan]
    """
    ranks = values.rank(axis=1, method="average")
    n = values.notna().sum(axis=1)
    u = ranks.sub(3.0 / 8.0).div(n.add(1.0 / 4.0), axis=0)
    return pd.DataFrame(
        norm.ppf(u.to_numpy(dtype=float)), index=values.index, columns=values.columns
    )


def extend_to(end: pd.Timestamp) -> None:
    """封印を解き、読み込みの最終スコア月を ``end`` まで延ばし、キャッシュを別のフォルダに分ける。

    ``auto_research`` の ``config.HOLDOUT_END`` と、``auto_research_india`` のキャッシュの置き場所を書き換える
    （このプロセスの中だけ）。シグナルのモジュールを使う前に呼ぶこと。

    Args:
        end (pd.Timestamp): 読み込む最後のスコア月。

    Examples:
        >>> extend_to(pd.Timestamp("2026-07-31"))  # doctest: +SKIP
    """
    os.environ["AUTO_RESEARCH_UNSEAL"] = "1"
    from auto_research.common import config
    from auto_research_india.common import record, sig_retail, standalone, structure

    config.HOLDOUT_END = end
    cache = record.ARI_DIR / "cache" / "bax_export"
    for mod in (record, standalone, structure, sig_retail):
        mod.CACHE_DIR = cache


def build_parts(variant: str = "main") -> dict[str, pd.DataFrame]:
    """「二軸 + S」の部品（合成する前の sleeve_a・sleeve_b・S・sleeve_d）を作る。

    Args:
        variant (str): :data:`VARIANTS` のキー（S の版の違い）。

    Returns:
        dict[str, pd.DataFrame]: :data:`WEIGHTS` のキー → スコア月 × 銘柄（高いほど良い）。

    Raises:
        RuntimeError: S の部品が :data:`S_COMPONENTS` と違うとき。
        ValueError: ``variant`` が :data:`VARIANTS` に無いとき。

    Examples:
        >>> parts = build_parts("r3")  # doctest: +SKIP
    """
    from auto_research.common import data
    from auto_research_india.common import axis
    from auto_research_india.i007_structure_axis.run import components

    table = axis.load_scans()
    comps, _ = components(table)
    if frozenset(comps["main"]) != S_COMPONENTS:
        raise RuntimeError(f"S の部品が i007 と違う: {sorted(comps['main'])}")
    if variant == "main":
        s = axis.composite(comps["main"], table)
    elif variant == "r3":
        from auto_research_india.bax_export.peer_rev_core import (
            peer_rev3r_spec,
            s_specs,
        )

        s = axis.composite_specs(s_specs(table, peer_rev3r_spec()))
    else:
        raise ValueError(f"未知の版: {variant}")
    return {
        "a": data.alpha("composite/sleeve_a"),
        "b": data.alpha("composite/sleeve_b"),
        "S": s,
        "d": data.alpha("composite/sleeve_d"),
    }


def build_score(variant: str = "main") -> pd.DataFrame:
    """「二軸 + S」の 0〜1 のスコア（``main`` は i011 の本命と同じ）を作る。

    Args:
        variant (str): :data:`VARIANTS` のキー。

    Returns:
        pd.DataFrame: スコア月 × 銘柄（構成銘柄のみ、高いほど良い）。

    Raises:
        RuntimeError: S の部品が :data:`S_COMPONENTS` と違うとき。

    Examples:
        >>> s = build_score()  # doctest: +SKIP
    """
    from auto_research_india.i010_distortion_axis_v2.run import blend

    return blend(build_parts(variant), WEIGHTS)


def write(score: pd.DataFrame, out_dir: Path = OUT_DIR, name: str = NAME) -> list[int]:
    """Blom 化して ``out_dir/YYYYMM.dat`` に書き出す（既存のファイルは先に消す）。

    Args:
        score (pd.DataFrame): :func:`build_score` の出力。
        out_dir (Path): 出力先。
        name (str): スコア名（ヘッダー ``#bid {name}``）。

    Returns:
        list[int]: 書き出した年月。

    Examples:
        >>> write(build_score())  # doctest: +SKIP
    """
    return write_values(blom(score), out_dir, name)


def write_values(z: pd.DataFrame, out_dir: Path, name: str) -> list[int]:
    """値をそのまま ``out_dir/YYYYMM.dat`` に書き出す（既存のファイルは先に消す。値の無い月は書かない）。

    Args:
        z (pd.DataFrame): スコア月 × 銘柄の値（正規スコア）。
        out_dir (Path): 出力先。
        name (str): スコア名（ヘッダー ``#bid {name}``）。

    Returns:
        list[int]: 書き出した年月。

    Examples:
        >>> write_values(blom(build_score()), OUT_DIR, NAME)  # doctest: +SKIP
    """
    from alphaeval.dates import to_int
    from alphaeval.io import write_score_file

    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("*.dat"):
        p.unlink()
    done = []
    for date, row in z.iterrows():
        s = row.dropna()
        if s.empty:
            continue
        ym = to_int(date)
        write_score_file(out_dir / f"{ym}.dat", name, s)
        done.append(ym)
    return done


def sealed_score(variant: str = "main") -> None:
    """封印中（このプロセスでは封印を解かない）のスコアを作って :func:`check_path` に保存する。

    Args:
        variant (str): :data:`VARIANTS` のキー。
    """
    path = check_path(variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    build_score(variant).to_pickle(path)


def check(score: pd.DataFrame, variant: str = "main") -> pd.Series:
    """封印中に別のプロセスで作ったスコアと、2021-12 までを突き合わせる。

    Args:
        score (pd.DataFrame): 封印を解いて作ったスコア。
        variant (str): :data:`VARIANTS` のキー。

    Returns:
        pd.Series: ``months``・``max_abs_diff``・``n_only_one``（片方にしか値が無い銘柄・月の数）。

    Examples:
        >>> check(build_score())  # doctest: +SKIP
    """
    env = {k: v for k, v in os.environ.items() if k != "AUTO_RESEARCH_UNSEAL"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "auto_research_india.bax_export.run",
            "--sealed",
            "--variant",
            variant,
        ],
        check=True,
        env=env,
        cwd=ROOT,
    )
    return compare_sealed(score, pd.read_pickle(check_path(variant)))


def compare_sealed(score: pd.DataFrame, sealed: pd.DataFrame) -> pd.Series:
    """封印を解いて作ったスコアと封印中のスコアを、封印中の最後の月まで比べる。

    Args:
        score (pd.DataFrame): 封印を解いて作ったスコア（スコア月 × 銘柄）。
        sealed (pd.DataFrame): 封印中に作ったスコア。

    Returns:
        pd.Series: ``months``・``last_month``・``max_abs_diff``・``n_only_one``（片方にしか値が無い銘柄・月の数）。

    Examples:
        >>> i = pd.to_datetime(["2021-11-30", "2021-12-31", "2022-01-31"])
        >>> x = pd.DataFrame({"A": [0.1, 0.2, 0.3], "B": [0.5, np.nan, 0.7]}, index=i)
        >>> compare_sealed(x, x.iloc[:2]).tolist()
        [2.0, 202112.0, 0.0, 0.0]
    """
    a = score.loc[: sealed.index.max()].reindex(
        index=sealed.index, columns=sealed.columns.union(score.columns)
    )
    b = sealed.reindex(columns=a.columns)
    both = a.notna() & b.notna()
    one = a.notna() ^ b.notna()
    diff = (a - b).abs().where(both)
    return pd.Series(
        {
            "months": float(len(sealed)),
            "last_month": float(sealed.index.max().strftime("%Y%m")),
            "max_abs_diff": float(np.nanmax(diff.to_numpy())),
            "n_only_one": float(one.to_numpy().sum()),
        }
    )


def main(argv: list[str] | None = None) -> None:
    """書き出し（``--check`` で封印中の値との突き合わせ、``--sealed`` は突き合わせ用の内部の呼び出し）。

    Args:
        argv (list[str] | None): コマンドラインの引数。
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("--sealed", action="store_true")
    p.add_argument("--variant", choices=sorted(VARIANTS), default="main")
    args = p.parse_args(argv)
    warnings.simplefilter("ignore", category=RuntimeWarning)
    if args.sealed:
        sealed_score(args.variant)
        return
    extend_to(END)
    name = VARIANTS[args.variant]
    out_dir = COMPOSITE_DIR / name
    score = build_score(args.variant)
    months = write(score, out_dir, name)
    print(f"{name}: {len(months)} files, {months[0]}–{months[-1]} → {out_dir}")
    n = score.notna().sum(axis=1)
    print(n.groupby(n.index.year).mean().round(0).to_string())
    if args.check:
        res = check(score, args.variant)
        res.to_csv(check_path(args.variant).with_suffix(".csv"))
        print(res.to_string())


if __name__ == "__main__":
    main()
