"""NTM 予想改訂スコア（旧 R ワークフローの ``Revision_NTM``）を ``input`` の alpha 形式で生成する。

元データ ``data/revision/YYYYMM.csv``（``bid``, ``revision_ntm``）は R 時代の ``india_an.R`` が
``get_revision_ntm(ym, blist, 3)`` で書き出したもの。中身は直近 3 か月の予想改訂の比率
（概ね (上方修正 − 下方修正) / アナリスト数 の 3 か月平均。値域 -1〜1）とみられるが、
``get_revision_ntm`` の定義は同梱の ``india_lib.R`` に無く、対象（EPS か等）と取得時点は未確認。

元データには次の 2 つの癖があるため、``scripts/build_input.py`` の汎用変換ではなく本スクリプトで整形する。

- **欠損が 0 で埋められている**: R 側で ``replace_na(list(Revision_NTM = 0))`` している。ユニバース内の 0
  （各月 1〜2.5 割）の多くは、コアの ``rev3r`` が欠損か、``rev3r`` が通常の大きさで「改訂なし」ではない。
  そこで 0 を欠損として扱う。
- **行の存在が将来のユニバース入りを示す**: R 側は 200401〜202604 に一度でもユニバース入りした全 BID
  （``blist``）を問い合わせて 0 埋めしたため、月 t のファイルに t より後にユニバース入りする銘柄の行がある。
  各月ユニバースの構成銘柄に絞って書き出す。

| スコア | 定義 |
| --- | --- |
| ``revision_ntm`` | 月 t のファイルに ``data/revision`` の **t−1 月** の値を入れる（1 か月ラグ、推奨） |
| ``revision_ntm_t0`` | 月 t のファイルに ``data/revision`` の t 月の値を入れる（取得時点が未確認。研究用） |

``revision_ntm_t0`` は rev1r(t+1) との偏相関が rev3r(t) より大きく（2010〜19 年 0.094 対 0.020）、
月末 t より後の情報を一部含む可能性を否定できない。このため 1 か月ラグ版を本命とする。

Examples:
    全スコアを生成::

        uv run python scripts/build_revision.py

    期間を指定::

        uv run python scripts/build_revision.py --start 201001 --end 202607
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.io import InputStore, write_score_file

logger = logging.getLogger("build_revision")

DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_DATA_ROOT = Path("data")
GROUP = "revision"
SOURCE_COLUMN = "revision_ntm"

#: スコア名 → 元データからのラグ（月）
LAGS: dict[str, int] = {"revision_ntm": 1, "revision_ntm_t0": 0}

DESCRIPTIONS: dict[str, str] = {
    "revision_ntm": (
        "`data/revision` の t−1 月の値（1 か月ラグ、推奨）。直近 3 か月の予想改訂比率（-1〜1）。0 は欠損扱い"
    ),
    "revision_ntm_t0": (
        "`data/revision` の t 月の値（ラグなし）。取得時点が未確認で、rev1r(t+1) の情報を一部含む疑いがある。研究用"
    ),
}


def load_revision(data_root: Path) -> pd.DataFrame:
    """``data/revision/YYYYMM.csv`` を月 × 銘柄のパネルに読み込む（値はそのまま、0 も残す）。

    Args:
        data_root (Path): ``data/`` ディレクトリ。

    Returns:
        pd.DataFrame: ``PeriodIndex``（月次、欠けた月も含む連続した月）× BID の ``revision_ntm``。

    Raises:
        FileNotFoundError: ``data/revision`` に CSV が無い場合。
        ValueError: 同じ月に同じ ``bid`` が 2 行以上ある場合。

    Examples:
        >>> panel = load_revision(Path("data"))  # doctest: +SKIP
        >>> str(panel.index[0])  # doctest: +SKIP
        '2010-01'
    """
    files = sorted((data_root / GROUP).glob("[0-9]" * 6 + ".csv"))
    if not files:
        raise FileNotFoundError(f"{data_root / GROUP} に YYYYMM.csv がありません")
    rows: dict[pd.Period, pd.Series] = {}
    for path in files:
        df = pd.read_csv(path)
        if df["bid"].duplicated().any():
            raise ValueError(f"{path}: bid が重複しています")
        rows[pd.Period(path.stem, freq="M")] = df.set_index("bid")[
            SOURCE_COLUMN
        ].astype(float)
    panel = pd.DataFrame(rows).T.sort_index()
    full = pd.period_range(panel.index.min(), panel.index.max(), freq="M")
    return panel.reindex(full)


def build_scores(
    raw: pd.DataFrame, lags: Mapping[str, int] = LAGS
) -> dict[str, pd.DataFrame]:
    """0 埋めを欠損に戻し、スコアごとのラグをかける（ユニバースで絞る前）。

    ラグ ``k`` のスコアは、月 t に元データの t−k 月の値を入れる。元データの最終月より後にも
    ``k`` か月分の行を足すので、最終月 + ``k`` のファイルまで作られる。

    Args:
        raw (pd.DataFrame): :func:`load_revision` の月次パネル（連続した ``PeriodIndex``）。
        lags (Mapping[str, int]): スコア名 → ラグ（月、0 以上）。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → 月 × 銘柄。0・センチネル（``-1e9`` 以下）・非有限値は NaN。

    Examples:
        >>> idx = pd.period_range("2020-01", periods=2, freq="M")
        >>> raw = pd.DataFrame({"INDAAA1": [0.5, 0.0]}, index=idx)
        >>> s = build_scores(raw, {"lag1": 1, "lag0": 0})
        >>> s["lag0"]["INDAAA1"].tolist()
        [0.5, nan]
        >>> s["lag1"]["INDAAA1"].tolist()
        [nan, 0.5, nan]
    """
    clean = raw.where((raw != 0) & (raw > -1e8) & np.isfinite(raw))
    out: dict[str, pd.DataFrame] = {}
    for name, lag in lags.items():
        if lag < 0:
            raise ValueError(f"{name}: ラグは 0 以上にしてください（{lag}）")
        idx = pd.period_range(clean.index.min(), clean.index.max() + lag, freq="M")
        out[name] = clean.reindex(idx).shift(lag)
    return out


def restrict_to_universe(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """スコアを各月ユニバースの構成銘柄に絞り、ユニバースの日付（月末）に揃える。

    Args:
        panel (pd.DataFrame): ``PeriodIndex``（月次）× 銘柄のスコア。
        universe (pd.DataFrame): 月末 ``DatetimeIndex`` × 銘柄のユニバースウェイト（非構成は NaN）。

    Returns:
        pd.DataFrame: ``universe`` と同じ形のスコア（非構成銘柄・スコア欠損は NaN）。

    Examples:
        >>> idx = pd.period_range("2020-01", periods=2, freq="M")
        >>> s = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=idx)
        >>> u = pd.DataFrame(
        ...     {"A": [0.5, np.nan], "B": [0.5, 1.0]},
        ...     index=pd.to_datetime(["2020-01-31", "2020-02-29"]),
        ... )
        >>> restrict_to_universe(s, u).to_numpy().tolist()
        [[1.0, 3.0], [nan, 4.0]]
    """
    aligned = panel.reindex(
        index=universe.index.to_period("M"), columns=universe.columns
    )
    aligned.index = universe.index
    return aligned.where(universe.notna())


def write_scores(
    scores: Mapping[str, pd.DataFrame], universe: pd.DataFrame, dest_root: Path
) -> None:
    """ユニバースの構成銘柄に絞って ``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    既存の ``{dest_root}/{name}/`` は書き出し前に削除する（ラグの変更で残る古い月を消すため）。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月 × 銘柄（:func:`build_scores`）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。
        dest_root (Path): ``alpha/revision`` ディレクトリ。

    Returns:
        None

    Examples:
        >>> write_scores(scores, univ, Path("input/msci_india_imi/alpha/revision"))  # doctest: +SKIP
    """
    lines = []
    for name, panel in scores.items():
        p = restrict_to_universe(panel, universe)
        if (dest_root / name).is_dir():
            shutil.rmtree(dest_root / name)
        n, first, last, cov = 0, None, None, []
        for date, row in p.iterrows():
            v = row.dropna()
            if v.empty:
                continue
            ym = date.year * 100 + date.month
            write_score_file(dest_root / name / f"{ym}.dat", name, v)
            n += 1
            first = first or ym
            last = ym
            cov.append(len(v) / universe.loc[date].notna().sum())
        logger.info(
            "%s: %d ファイル（%s〜%s）、カバレッジ平均 %.3f",
            name,
            n,
            first,
            last,
            np.mean(cov),
        )
        lines.append(
            f"| `{name}` | {DESCRIPTIONS[name]} | {first}〜{last} | {np.mean(cov):.3f} |"
        )
    (dest_root / "README.md").write_text(
        "# 予想改訂（revision）\n\n"
        "`scripts/build_revision.py` で `data/revision`（旧 R ワークフロー `india_an.R` の "
        "`get_revision_ntm(ym, blist, 3)` の書き出し）から生成。各月ユニバースの構成銘柄に絞った素の値"
        "（高いほど上方修正が多い）。\n\n"
        "- 値は直近 3 か月の予想改訂比率（概ね (上方 − 下方) / アナリスト数 の 3 か月平均、-1〜1）とみられる。"
        "`get_revision_ntm` の定義は残っておらず、対象（EPS か等）と取得時点は未確認。\n"
        "- 元データは欠損を 0 で埋めている（ユニバース内で各月 1〜2.5 割）。0 は欠損として除外した。\n"
        "- 元データの各月ファイルには、後にユニバース入りする銘柄の行（0 埋め）も含まれる"
        "（将来情報）。ユニバースで絞って除いた。\n"
        "- ラグなし版 `revision_ntm_t0` は rev1r(t+1) との偏相関が rev3r(t) より大きく、"
        "月末 t より後の情報を一部含む可能性がある。**本命は 1 か月ラグの `revision_ntm`**。\n"
        "- コアの `rev3r` と順位相関 0.7 程度で、情報の多くは重なる。\n\n"
        "| スコア | 定義 | 期間 | カバレッジ |\n| --- | --- | --- | --- |\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``input_root``, ``data_root``, ``start``, ``end``。

    Examples:
        >>> parse_args(["--start", "201001"]).start
        201001
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--start", type=int, default=200301)
    p.add_argument("--end", type=int, default=202607)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    universe = InputStore(args.input_root).universe(args.start, args.end)
    scores = build_scores(load_revision(args.data_root))
    write_scores(scores, universe, args.input_root / "alpha" / GROUP)


if __name__ == "__main__":
    main()
