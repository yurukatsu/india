"""Datastream の日次株価（``india.zip`` の ``india/price/YYYYMM.pkl``）を、プロジェクト環境で読める CSV に変換する。

``data/price_raw/YYYYMM.pkl`` は pandas 3 / numpy 2 で保存されており（数値は ``decimal.Decimal``）、
プロジェクト環境（numpy 1.26 / pandas 2.1）では読めない。このスクリプトだけを一時環境（pandas 3）で実行し、
``data/price/YYYYMM.csv`` に書き出す。プロジェクトのモジュールは import しない。

中身は ``data/turnover_org`` と同じ Datastream の日次価格（NSE = 132、NSE に無い銘柄は BSE = 14）を
2026-11-30 時点で取り直したもの。調整係数は取得時点の最新（以降の分割・無償増資まで反映）で、
少数の行で非調整値も訂正されている。発行済株数の列は無い（回転率は引き続き ``data/turnover``）。
出力列は ``data/turnover_org`` の列名に合わせる（``build_market_panel.load_daily_ohlc`` でそのまま読める）。

| 元の列 | 出力列 | 備考 |
| --- | --- | --- |
| ``SEDOL`` | ``sedol`` | str（7 桁） |
| ``INFOCODE`` | ``info_code`` | int |
| ``MARKETDATE`` | ``market_date`` | ``YYYY-MM-DD`` |
| ``EXCHINTCODE`` | ``exch_int_code`` | 132 = NSE、14 = BSE |
| ``ISOCURRCODE`` / ``REFPRCTYPCODE`` | ``iso_curr_code`` / ``ref_prc_typ_code`` | |
| ``UNADJ{OPEN,HIGH,LOW,CLOSE}`` | ``unadj_{open,high,low,close}`` | 非調整 |
| ``ADJTYPE`` / ``ADJDATE`` / ``ENDADJDATE`` | ``adj_type`` / ``adj_date`` / ``end_adj_date`` | |
| ``ADJFACTOR`` / ``CUMADJFACTOR`` | ``adj_factor`` / ``cum_adj_factor`` | |
| ``ADJ{OPEN,HIGH,LOW,CLOSE}`` | ``adj_{open,high,low,close}`` | 分割・無償増資を調整（配当は含まない） |
| ``VOLUME`` | ``unadj_volume`` | 非調整の出来高（``turnover_org`` の ``unadj_volume`` と一致） |
| ``BID`` / ``ASK`` / ``VWAP`` | ``unadj_bid`` / ``unadj_ask`` / ``unadj_vwap`` | |
| ``CONSOLVOL`` / ``MOSTTRDVOL`` | ``unadj_consol_volume`` / ``unadj_most_traded_volume`` | |

変換は Decimal → float を除いて無損失（行の順序・行数・欠損もそのまま）。

Examples:
    リポジトリ直下で、一時環境（pandas 3）を使って実行する::

        unzip -j data/archive/india_price.zip 'india/price/*.pkl' -d data/price_raw
        uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \\
            python -I scripts/convert_price.py --src data/price_raw --dst data/price
"""

from __future__ import annotations

import argparse
import decimal
import logging
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

logger = logging.getLogger("convert_price")

#: 元の列名 → 出力列名（数値の列、Decimal → float）
NUMERIC_COLUMNS: dict[str, str] = {
    "UNADJOPEN": "unadj_open",
    "UNADJHIGH": "unadj_high",
    "UNADJLOW": "unadj_low",
    "UNADJCLOSE": "unadj_close",
    "ADJFACTOR": "adj_factor",
    "CUMADJFACTOR": "cum_adj_factor",
    "ADJOPEN": "adj_open",
    "ADJHIGH": "adj_high",
    "ADJLOW": "adj_low",
    "ADJCLOSE": "adj_close",
    "VOLUME": "unadj_volume",
    "BID": "unadj_bid",
    "ASK": "unadj_ask",
    "VWAP": "unadj_vwap",
    "CONSOLVOL": "unadj_consol_volume",
    "MOSTTRDVOL": "unadj_most_traded_volume",
}

#: 出力列の順序
OUTPUT_COLUMNS: list[str] = [
    "sedol",
    "info_code",
    "market_date",
    "exch_int_code",
    "iso_curr_code",
    "ref_prc_typ_code",
    "unadj_open",
    "unadj_high",
    "unadj_low",
    "unadj_close",
    "adj_type",
    "adj_date",
    "end_adj_date",
    "adj_factor",
    "cum_adj_factor",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "unadj_volume",
    "unadj_bid",
    "unadj_ask",
    "unadj_vwap",
    "unadj_consol_volume",
    "unadj_most_traded_volume",
]


def to_float(value: object) -> float:
    """Decimal / None / 数値を float に直す（None・NaN は NaN）。

    Args:
        value (object): ``decimal.Decimal``、``None``、または数値。

    Returns:
        float: 変換後の値。

    Examples:
        >>> to_float(decimal.Decimal("1361.3000999999999294232"))
        1361.3001
        >>> math.isnan(to_float(None))
        True
    """
    if value is None:
        return math.nan
    if isinstance(value, decimal.Decimal):
        return math.nan if value.is_nan() else float(value)
    return float(value)


def _date_str(s: pd.Series) -> pd.Series:
    """日時の列を ``YYYY-MM-DD`` の文字列（欠損は None）にする。"""
    d = pd.to_datetime(s)
    return d.dt.strftime("%Y-%m-%d").where(d.notna(), None)


def convert_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """生の 1 か月分を出力形式に変換する。

    Args:
        raw (pd.DataFrame): ``data/price_raw/YYYYMM.pkl`` の中身。

    Returns:
        pd.DataFrame: :data:`OUTPUT_COLUMNS` の列を持つ表（行の順序は元のまま）。

    Examples:
        >>> D = decimal.Decimal
        >>> raw = pd.DataFrame({
        ...     "SEDOL": ["6058393"], "INFOCODE": [4995],
        ...     "MARKETDATE": pd.to_datetime(["2026-07-01"]), "EXCHINTCODE": [132],
        ...     "ISOCURRCODE": ["INR"], "REFPRCTYPCODE": [1], "ADJTYPE": [2],
        ...     "ADJDATE": pd.to_datetime(["1991-07-02"]), "ENDADJDATE": [pd.NaT],
        ...     **{c: [D("1.5")] for c in NUMERIC_COLUMNS}, "ADJFACTOR": [None],
        ... })
        >>> out = convert_frame(raw)
        >>> out.loc[0, ["sedol", "market_date"]].tolist()
        ['6058393', '2026-07-01']
        >>> float(out.loc[0, "adj_close"]), float(out.loc[0, "unadj_volume"])
        (1.5, 1.5)
        >>> bool(pd.isna(out.loc[0, "adj_factor"])), bool(pd.isna(out.loc[0, "end_adj_date"]))
        (True, True)
    """
    out = pd.DataFrame(index=raw.index)
    out["sedol"] = raw["SEDOL"].astype(object)
    out["info_code"] = raw["INFOCODE"].astype("Int64")
    out["market_date"] = _date_str(raw["MARKETDATE"])
    out["exch_int_code"] = raw["EXCHINTCODE"].astype("Int64")
    out["iso_curr_code"] = raw["ISOCURRCODE"].astype(object)
    out["ref_prc_typ_code"] = raw["REFPRCTYPCODE"].astype("Int64")
    out["adj_type"] = raw["ADJTYPE"].astype("Int64")
    out["adj_date"] = _date_str(raw["ADJDATE"])
    out["end_adj_date"] = _date_str(raw["ENDADJDATE"])
    for src, dst in NUMERIC_COLUMNS.items():
        out[dst] = [to_float(v) for v in raw[src].tolist()]
    return out[OUTPUT_COLUMNS].reset_index(drop=True)


def convert_file(src: Path, dst_dir: Path) -> tuple[str, int]:
    """1 ファイルを変換して ``dst_dir/{stem}.csv`` に書く。

    Args:
        src (Path): 生 pkl。
        dst_dir (Path): 出力ディレクトリ。

    Returns:
        tuple[str, int]: ファイル名の stem と行数。

    Raises:
        ValueError: 行数が変わった場合。

    Examples:
        >>> convert_file(Path("data/price_raw/202607.pkl"), Path("data/price"))  # doctest: +SKIP
        ('202607', 23334)
    """
    raw = pd.read_pickle(src)
    out = convert_frame(raw)
    if len(out) != len(raw):
        raise ValueError(f"{src.name}: 行数が変わった")
    out.to_csv(dst_dir / f"{src.stem}.csv", index=False)
    return src.stem, len(out)


def convert_dir(src: Path, dst: Path, workers: int = 8) -> int:
    """``src/YYYYMM.pkl`` をすべて ``dst/YYYYMM.csv`` に変換する。

    Args:
        src (Path): 生 pkl のディレクトリ（``data/price_raw``）。
        dst (Path): 出力ディレクトリ（``data/price``）。
        workers (int): 並列プロセス数。

    Returns:
        int: 変換したファイル数。

    Examples:
        >>> convert_dir(Path("data/price_raw"), Path("data/price"))  # doctest: +SKIP
        283
    """
    dst.mkdir(parents=True, exist_ok=True)
    paths = sorted(src.glob("[0-9][0-9][0-9][0-9][0-9][0-9].pkl"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for stem, n in ex.map(convert_file, paths, [dst] * len(paths)):
            logger.info("%s: %d 行", stem, n)
    return len(paths)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``src``, ``dst``, ``workers``。

    Examples:
        >>> parse_args(["--dst", "b"]).dst
        PosixPath('b')
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=Path("data") / "price_raw")
    p.add_argument("--dst", type=Path, default=Path("data") / "price")
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main(["--src", "data/price_raw"])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    n = convert_dir(args.src, args.dst, args.workers)
    logger.info("%d ファイルを変換", n)


if __name__ == "__main__":
    main()
