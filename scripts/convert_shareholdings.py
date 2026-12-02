"""Datastream の保有者割合（shareholdings）の生 pkl を、プロジェクト環境で読める CSV に変換する。

``data/shareholdings_raw/YYYYMM.pkl`` は pandas 3 / numpy 2 で保存されており、プロジェクト環境
（numpy 1.26 / pandas 2.1）では読めない。このスクリプトだけを一時環境（pandas 3）で実行し、
``data/shareholdings/YYYYMM.csv`` に書き出す。プロジェクトのモジュールは import しない（pandas / numpy
と標準ライブラリだけで動く）。

変換は Decimal → float を除いて無損失（行の順序・行数・欠損もそのまま）。列は小文字のスネークケースに直す。

| 元の列 | 出力列 | 型 |
| --- | --- | --- |
| ``SEDOL`` | ``sedol`` | str（7 桁） |
| ``DSQTNAME`` | ``name`` | str（``DEAD - dd/mm/yy`` を含むことがある） |
| ``INFOCODE`` | ``infocode`` | int |
| ``VALDATE`` | ``valdate`` | int ``YYYYMMDD``（欠損は空欄） |
| ``FREEFLOATPCT`` | ``free_float_pct`` | float（%） |
| ``GOVTHELDPCT`` | ``govt_held_pct`` | float（%） |
| ``EMPLYHELDPCT`` | ``emply_held_pct`` | float（%） |
| ``CMPYHELDPCT`` | ``cmpy_held_pct`` | float（%） |
| ``PENSIONFUNDHELDPCT`` | ``pension_held_pct`` | float（%） |
| ``INVSTCMPHELDPCT`` | ``invst_held_pct`` | float（%） |
| ``FOREIGNHELDPCT`` | ``foreign_held_pct`` | float（%） |
| ``OTHERHELDPCT`` | ``other_held_pct`` | float（%） |
| ``STRATHOLDPCT`` | ``strat_hold_pct`` | float（%） |
| ``LICFLAG`` | ``licflag`` | int |

Examples:
    リポジトリ直下で、一時環境（pandas 3）を使って実行する::

        uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \\
            python -I scripts/convert_shareholdings.py \\
            --src data/shareholdings_raw --dst data/shareholdings
"""

from __future__ import annotations

import argparse
import decimal
import logging
import math
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger("convert_shareholdings")

#: 元の列名 → 出力列名（割合の列）
PCT_COLUMNS: dict[str, str] = {
    "FREEFLOATPCT": "free_float_pct",
    "GOVTHELDPCT": "govt_held_pct",
    "EMPLYHELDPCT": "emply_held_pct",
    "CMPYHELDPCT": "cmpy_held_pct",
    "PENSIONFUNDHELDPCT": "pension_held_pct",
    "INVSTCMPHELDPCT": "invst_held_pct",
    "FOREIGNHELDPCT": "foreign_held_pct",
    "OTHERHELDPCT": "other_held_pct",
    "STRATHOLDPCT": "strat_hold_pct",
}

#: Decimal → float の変換で許す差（値は整数の % なので実質 0）
TOLERANCE = decimal.Decimal("1e-9")

#: 出力列の順序
OUTPUT_COLUMNS: list[str] = [
    "sedol",
    "name",
    "infocode",
    "valdate",
    *PCT_COLUMNS.values(),
    "licflag",
]


def to_float(value: object) -> float:
    """Decimal / None / 数値を float に直す（None・NaN は NaN）。

    Args:
        value (object): ``decimal.Decimal``、``None``、または数値。

    Returns:
        float: 変換後の値。

    Examples:
        >>> to_float(decimal.Decimal("35.0000000000000000000"))
        35.0
        >>> to_float(decimal.Decimal("0E-19"))
        0.0
        >>> math.isnan(to_float(None))
        True
    """
    if value is None:
        return math.nan
    if isinstance(value, decimal.Decimal):
        return math.nan if value.is_nan() else float(value)
    return float(value)


def convert_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """生の 1 か月分を出力形式に変換する。

    Args:
        raw (pd.DataFrame): ``data/shareholdings_raw/YYYYMM.pkl`` の中身。

    Returns:
        pd.DataFrame: :data:`OUTPUT_COLUMNS` の列を持つ表（行の順序は元のまま）。

    Raises:
        ValueError: Decimal → float の変換で値が変わった（丸め以上の差がある）場合。

    Examples:
        >>> raw = pd.DataFrame({
        ...     "SEDOL": ["6098496"], "DSQTNAME": ["3M INDIA"], "INFOCODE": [4994],
        ...     "VALDATE": pd.to_datetime(["2026-07-01"]),
        ...     **{c: [decimal.Decimal("75.0")] for c in PCT_COLUMNS}, "LICFLAG": [8],
        ... })
        >>> out = convert_frame(raw)
        >>> out.loc[0, ["sedol", "valdate", "strat_hold_pct"]].tolist()
        ['6098496', 20260701, 75.0]
    """
    out = pd.DataFrame(index=raw.index)
    out["sedol"] = raw["SEDOL"].astype(object)
    out["name"] = raw["DSQTNAME"].astype(object)
    out["infocode"] = raw["INFOCODE"].astype("int64")
    vd = pd.to_datetime(raw["VALDATE"])
    out["valdate"] = (
        (vd.dt.year * 10000 + vd.dt.month * 100 + vd.dt.day)
        .astype("Int64")
        .where(vd.notna())
    )
    for src, dst in PCT_COLUMNS.items():
        vals = [to_float(v) for v in raw[src].tolist()]
        for orig, conv in zip(raw[src].tolist(), vals, strict=True):
            exact = isinstance(orig, decimal.Decimal) and not orig.is_nan()
            if exact and abs(decimal.Decimal(repr(conv)) - orig) > TOLERANCE:
                raise ValueError(f"{src}: {orig} -> {conv}")
        out[dst] = vals
    out["licflag"] = raw["LICFLAG"].astype("int64")
    return out[OUTPUT_COLUMNS].reset_index(drop=True)


def convert_dir(src: Path, dst: Path) -> int:
    """``src/YYYYMM.pkl`` をすべて ``dst/YYYYMM.csv`` に変換する。

    Args:
        src (Path): 生 pkl のディレクトリ（``data/shareholdings_raw``）。
        dst (Path): 出力ディレクトリ（``data/shareholdings``）。

    Returns:
        int: 変換したファイル数。

    Examples:
        >>> convert_dir(Path("data/shareholdings_raw"), Path("data/shareholdings"))  # doctest: +SKIP
        283
    """
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in sorted(src.glob("[0-9][0-9][0-9][0-9][0-9][0-9].pkl")):
        raw = pd.read_pickle(path)
        out = convert_frame(raw)
        if len(out) != len(raw):
            raise ValueError(f"{path.name}: 行数が変わった")
        out.to_csv(dst / f"{path.stem}.csv", index=False)
        n += 1
        logger.info("%s: %d 行", path.stem, len(out))
    return n


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``src``, ``dst``。

    Examples:
        >>> parse_args(["--src", "a", "--dst", "b"]).dst
        PosixPath('b')
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=Path("data") / "shareholdings_raw")
    p.add_argument("--dst", type=Path, default=Path("data") / "shareholdings")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main(["--src", "data/shareholdings_raw"])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    n = convert_dir(args.src, args.dst)
    logger.info("%d ファイルを変換", n)


if __name__ == "__main__":
    main()
