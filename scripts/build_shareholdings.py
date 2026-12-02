"""Datastream の保有者割合（shareholdings）から、保有構造の水準と変化のスコアを ``input`` の alpha 形式で生成する。

入力は ``data/shareholdings/YYYYMM.csv``（``scripts/convert_shareholdings.py`` で生 pkl から変換したもの）。
各ファイルは Datastream / Worldscope の「戦略保有（closely held）」の内訳で、値は整数の %。

- ``strat_hold_pct``（戦略保有の合計）= 政府 + 従業員・個人 + 事業会社 + 年金 + 投資会社 + その他（±1 の丸め差）
- ``free_float_pct`` = 100 − ``strat_hold_pct``
- ``foreign_held_pct`` は内訳とは別の切り口で、戦略保有のうち **外国の保有者** の分（多国籍企業の親会社など）。
  海外機関投資家（FII）の保有比率ではない。

スコア（``alpha/shareholdings/{score}/YYYYMM.dat``）は、月末 :math:`t` のファイルに **月 t − LAG のファイル**
（既定 ``LAG = 1``）の値を使う。ファイルの ``VALDATE`` は月初の日付だが、値はその月中の出来事（増資・合併の
効力発生など）を反映していることがあるため、1 か月ずらして先読みを避ける（README の「データの性質」）。

| スコア | 定義 |
| --- | --- |
| ``ff_pct`` | 浮動株比率（%） |
| ``govt_pct`` / ``cmpy_pct`` / ``emply_pct`` / ``foreign_pct`` / ``invst_pct`` | 政府 / 事業会社 / 従業員・個人 / 外国 / 投資会社の戦略保有（%） |
| ``promoter_pct`` | 政府 + 事業会社 + 従業員・個人（プロモーター＝支配株主の近似） |
| ``d3_ff`` / ``d12_ff`` | 浮動株比率の 3 / 12 か月変化（%pt） |
| ``d3_promoter`` / ``d12_promoter`` | ``promoter_pct`` の 3 / 12 か月変化（%pt） |
| ``d12_foreign`` / ``d12_invst`` | ``foreign_pct`` / ``invst_pct`` の 12 か月変化（%pt） |

変化はファイル :math:`f` とファイル :math:`f-k` の差だけで作る（後のファイルは使わない）。両端の ``INFOCODE`` が
違う組や、実際の値と仮置きの組は欠損にする。仮置き（``strat_hold_pct`` 欠損・``free_float_pct = 100``）は
過去のファイルだけを見て「戦略保有なし」か欠損かを決める（:func:`resolve_placeholders`）。

Examples:
    全スコアを生成::

        uv run python scripts/build_shareholdings.py

    1 か月ずらさない版を別の場所に書き出す（先読みの診断用）::

        uv run python scripts/build_shareholdings.py --lag 0 --dest /tmp/sh_lag0
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from build_market_panel import _resolve_sedols, load_universe_long, sedol_map

from alphaeval.dates import to_int, to_timestamp
from alphaeval.ic import ic_summary, information_coefficient
from alphaeval.io import InputStore, write_score_file

logger = logging.getLogger("build_shareholdings")

DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_DATA_ROOT = Path("data")
GROUP = "shareholdings"
RISK_MODEL = "GEMLT"

#: 使う最初のファイル。2008-05 以前は戦略保有が未収録（``free_float_pct = 100`` の仮置き）の行が
#: ユニバースの 14〜85% を占めるため使わない（2008-06 で 8%、以後 2〜4% の定常水準）。
DATA_START = 200806
#: ``VALDATE`` がファイルの月から何か月前まで許すか。系列が生きている銘柄は常に 0 で、正の値は
#: Datastream の系列が止まった（上場廃止など）ことを示す。保有構造の変化は年 1.4 回程度なので、
#: 短い途切れ（≤ 3 か月）は許し、それより古い行は捨てる。
MAX_AGE_MONTHS = 3
#: スコア月 t にファイル t − LAG を使う。
LAG = 1
#: 仮置き（``strat_hold_pct`` 欠損・``free_float_pct = 100``）を「戦略保有なし」とみなすのに必要な、
#: 実際の値が 1 つも無い過去のファイルの月数（:func:`resolve_placeholders`）。
WIDELY_HELD_WINDOW = 12

PCT_COLUMNS: list[str] = [
    "free_float_pct",
    "govt_held_pct",
    "emply_held_pct",
    "cmpy_held_pct",
    "pension_held_pct",
    "invst_held_pct",
    "foreign_held_pct",
    "other_held_pct",
    "strat_hold_pct",
]
#: 戦略保有の内訳（合計が ``strat_hold_pct``）
COMPONENT_COLUMNS: list[str] = [
    "govt_held_pct",
    "emply_held_pct",
    "cmpy_held_pct",
    "pension_held_pct",
    "invst_held_pct",
    "other_held_pct",
]
PROMOTER_COLUMNS: list[str] = ["govt_held_pct", "cmpy_held_pct", "emply_held_pct"]

#: 水準スコア名 → 列
LEVELS: dict[str, str] = {
    "ff_pct": "free_float_pct",
    "govt_pct": "govt_held_pct",
    "cmpy_pct": "cmpy_held_pct",
    "emply_pct": "emply_held_pct",
    "foreign_pct": "foreign_held_pct",
    "invst_pct": "invst_held_pct",
    "promoter_pct": "promoter_pct",
}
#: 変化スコア名 → (列, 月数)
CHANGES: dict[str, tuple[str, int]] = {
    "d3_ff": ("free_float_pct", 3),
    "d12_ff": ("free_float_pct", 12),
    "d3_promoter": ("promoter_pct", 3),
    "d12_promoter": ("promoter_pct", 12),
    "d12_foreign": ("foreign_held_pct", 12),
    "d12_invst": ("invst_held_pct", 12),
}

DESCRIPTIONS: dict[str, str] = {
    "ff_pct": "浮動株比率（%）= 100 − 戦略保有",
    "govt_pct": "政府の戦略保有（%）。PSU で高い",
    "cmpy_pct": "事業会社の戦略保有（%）。親会社・グループ会社",
    "emply_pct": "従業員・個人（創業家など）の戦略保有（%）",
    "foreign_pct": "外国の保有者の戦略保有（%）。多国籍企業の親会社など。FII ではない",
    "invst_pct": "投資会社の戦略保有（%）。5% 以上の大口の機関投資家",
    "promoter_pct": "政府 + 事業会社 + 従業員・個人（%）。プロモーターの近似",
    "d3_ff": "浮動株比率の 3 か月変化（%pt）",
    "d12_ff": "浮動株比率の 12 か月変化（%pt）",
    "d3_promoter": "promoter_pct の 3 か月変化（%pt）",
    "d12_promoter": "promoter_pct の 12 か月変化（%pt）",
    "d12_foreign": "foreign_pct の 12 か月変化（%pt）",
    "d12_invst": "invst_pct の 12 か月変化（%pt）",
}

FINDINGS = """\
## データの性質（`data/shareholdings`、2026-12 調査）

- **中身**: Datastream / Worldscope の戦略保有（closely held）の内訳。値はすべて整数の %。`LICFLAG` は全行 8。
  `strat_hold_pct` = 政府 + 従業員・個人 + 事業会社 + 年金 + 投資会社 + その他（87% の行で一致、残りは ±1 の丸め差）、
  `free_float_pct` = 100 − `strat_hold_pct`（99.8%）。`foreign_held_pct` は内訳と重なる別の切り口
  （戦略保有のうち外国の保有者の分。例: 3M India は事業会社 75 = 外国 75）で、FII の保有比率ではない。
  年金はほぼ 0（平均 0.007%）。`strat_hold_pct > 100` の行は全ファイルで 19 行（使う 200806 以降では 13 行）あり、
  欠損扱いにした。200806 以降で `free_float_pct` が欠損・`strat_hold_pct` ありの行が 27 行あり、うち 13 行は上の
  `> 100`、残り 14 行（0〜100）は `free_float_pct = 100 − strat_hold_pct` で補う。
- **収録開始と仮置き**: 2007 年以前はほぼ全行が `strat_hold_pct` 欠損・`free_float_pct = 100` の仮置き。2007-09〜2008-06 に
  収録が広がる。→ `DATA_START = 200806` から使う。`strat_hold_pct = 0` の行は 1 行も無く、「戦略保有なし」も仮置きと
  同じ形で入るため、仮置きだけでは「支配株主がいない」と「未収録」を区別できない。2009 年以降もユニバースの 2〜3% が
  仮置きで、中身は混ざっている:
  (a) 本当に支配株主のいない銘柄（Federal Bank、Karur Vysya Bank、South Indian Bank などの民間銀行、HDFC（合併前）、
  BSE、CDSL、REIT）、(b) 上場直後（例: Jio Financial Services はファイル 202307 だけ仮置き、翌月から 56%）、
  (c) 生きている系列の途中の抜け（実際の値 → 仮置き → 実際の値が 108 BID・154 回。仮置きの長さの中央値 3 か月、
  82% が 12 か月以内。例: Monsanto India 28→100→28、Route Mobile 51→100→17）、(d) 誤りと思われるもの（Aarti Industries）。
  (b)(c) を 0 とみなすと `ff_pct = 100` と 40〜90%pt の偽の変化が出て、変化スコアの裾（|変化| ≥ 20%pt）の約 1/4 を占めていた。
  → 仮置きは、同じ BID の行が 12 か月前のファイルにあり、かつ過去 12 か月のファイルに実際の値が 1 つも無いときだけ
  「戦略保有なし」（0）とし、それ以外は欠損にする（`resolve_placeholders`。過去のファイルしか見ない）。
  ユニバース内の仮置き 2,110 行のうち 1,463 行（34 BID）を 0 とみなした。変化スコアは実際の値どうし、または 0 とみなした
  仮置きどうしの組に限る（長い抜けの後に値が戻ったときの偽の変化を防ぐ）。
- **1 つの時点のダウンロード（ビンテージは 1 つ）**: 行の集合と `DSQTNAME` はダウンロード時点のもの。2003 年のファイルにも
  後年に付番された SEDOL（例: BN4MYC2）や `DEAD - 削除日` の付いた名前が入っている。同じ `INFOCODE` の複数 SEDOL は値が同じ。
  → 名前の `DEAD` で行を落とすのは先読みになるので使わない（上場廃止は `VALDATE` の古さで落とす）。
  同じ (SEDOL, VALDATE) が複数ファイルに出る 428 組は値がすべて同じだが、ビンテージが 1 つなので履歴の改訂の有無は検証できない。
- **`VALDATE`**: 系列が生きている行はファイルの月の最初の営業日（1〜3 日）。それより古い行は系列が止まった銘柄で、
  ユニバース構成銘柄では 0.5% 未満。→ `MAX_AGE_MONTHS = 3` を超える行は捨てる。
- **値の時点（先読みの注意）**: `VALDATE` は月初だが、値は **その月中の出来事を含む** ことがある。例: Vodafone Idea の
  FPO（2024-04 下旬に割当）による浮動株 37→61% がファイル 202404（`VALDATE` 2024-04-01）に出る。政府の転換株取得（2023-02）は
  202302、Yes Bank への SMBC の出資完了（2025-09）は 202509、HDFC と HDFC Bank の合併（2023-07-01 効力）は 202307 に出る。
  → ファイル t は「月 t の末までの情報」とみなすのが妥当だが、四半期末の保有状況（公表は約 3 週間後）を期末の日付で付けている
  可能性も否定できないので、**スコア月 t にはファイル t − 1 を使う**（`LAG = 1`）。
  診断: ラグ 0 / 1 / 2 で翌月 IC を比べると `d12_ff` は +0.0060（t 1.35）/ +0.0103（t 2.23）/ +0.0108（t 2.35）、
  水準スコアはほぼ同じで、ラグ 0 だけが強いという先読みの兆候は無い。
- **変化の頻度**: 戦略保有が前月から変わる確率は月 11%（銘柄あたり年 1.4 回）、変化幅の中央値 4%pt。変化は 3・6・9・12 月の
  ファイルに集中（各 3,000 件前後 vs 他の月 600 件前後）。内訳別の月次変化確率: 事業会社 4.8%、投資会社 4.4%、従業員 2.9%、
  外国 2.4%、政府 0.5%。
- **銘柄の紐付け**: キーは SEDOL。`data/universe` の SEDOL → BID 対応（`build_market_panel.sedol_map`）で、各月ユニバースの
  92〜96% がつながる。つながらない銘柄は Datastream 側に行が無い（Varun Beverages、ABB India、Marico、Ashok Leyland など
  大型株も含むので、欠損はランダムではない）。1 つの BID に複数 SEDOL の行が付くことが毎月 20〜80 件あるが、値はほぼ同じ
  （違うのは月 0〜1 件）。その月のユニバースの SEDOL → `VALDATE` の新しい順 → 欠損の少ない順で 1 行を選ぶ。
  合併・再上場の前後では、同じ BID に選ばれる行の `INFOCODE`（Datastream の系列）が替わることがある（例: Dalmia Bharat
  INDGXO1 はファイル 201901 まで旧会社 B4YNQ71、201902 から新会社 BFN2YR2）。→ 変化スコアはファイル f と f − k で
  `INFOCODE` が同じ場合だけ作る。
"""


def month_index(ym: pd.Series | pd.Index | np.ndarray) -> np.ndarray:
    """``YYYYMM`` を通し月番号（年 × 12 + 月）に変換する。

    Args:
        ym (pd.Series | pd.Index | np.ndarray): ``YYYYMM`` の整数。

    Returns:
        np.ndarray: 通し月番号。

    Examples:
        >>> month_index(np.array([202401, 202312])).tolist()
        [24289, 24288]
    """
    ym = np.asarray(ym, dtype=int)
    return (ym // 100) * 12 + ym % 100


def valdate_age(ym: pd.Series, valdate: pd.Series) -> pd.Series:
    """ファイルの月 ``ym`` と ``VALDATE``（``YYYYMMDD``）の月の差（古さ、月数）。

    Args:
        ym (pd.Series): ファイルの ``YYYYMM``。
        valdate (pd.Series): ``YYYYMMDD`` の整数。

    Returns:
        pd.Series: ``ym`` の月 − ``valdate`` の月。

    Examples:
        >>> valdate_age(pd.Series([202401, 202401]), pd.Series([20240102, 20221101])).tolist()
        [0, 14]
    """
    return pd.Series(
        month_index(ym) - month_index(valdate // 100), index=ym.index, dtype=int
    )


def load_files(data_dir: Path, start: int, end: int) -> pd.DataFrame:
    """``data/shareholdings/YYYYMM.csv`` を縦に積んで読む。

    Args:
        data_dir (Path): ``data/shareholdings`` ディレクトリ。
        start (int): 最初のファイル（``YYYYMM``、含む）。
        end (int): 最後のファイル（``YYYYMM``、含む）。

    Returns:
        pd.DataFrame: 変換後の列 + ``ym``（ファイルの ``YYYYMM``）。

    Examples:
        >>> df = load_files(Path("data/shareholdings"), 200806, 202607)  # doctest: +SKIP
    """
    frames = []
    for path in sorted(data_dir.glob("[0-9][0-9][0-9][0-9][0-9][0-9].csv")):
        ym = int(path.stem)
        if start <= ym <= end:
            df = pd.read_csv(path, dtype={"sedol": str, "name": str})
            df["ym"] = ym
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"{data_dir}: {start}〜{end} のファイルがありません")
    return pd.concat(frames, ignore_index=True)


def clean_rows(raw: pd.DataFrame, max_age: int = MAX_AGE_MONTHS) -> pd.DataFrame:
    """古い行を捨て、欠損・異常値を整え、仮置きの行に印を付ける。

    - ``VALDATE`` がファイルの月から ``max_age`` か月より古い行を捨てる（``age`` 列を付ける）。
    - ``free_float_pct`` が欠損で ``strat_hold_pct`` が 0〜100 の行は ``free_float_pct = 100 − strat_hold_pct`` で補う。
    - ``strat_hold_pct > 100`` または ``free_float_pct`` が 0〜100 の外の行は割合をすべて欠損にする。
    - ``strat_hold_pct`` が欠損で ``free_float_pct == 100`` の行は Datastream の仮置き（``placeholder = True``）。
      「戦略保有なし」なのか「未収録」なのかはこの行だけでは決まらないので、値はここでは触らず、
      BID に付け替えた後に :func:`resolve_placeholders` で過去のファイルだけを見て決める。

    ``promoter_pct`` は :func:`resolve_placeholders` で足す。

    Args:
        raw (pd.DataFrame): :func:`load_files` の出力（``ym``, ``valdate`` と割合の列）。
        max_age (int): 許す古さ（月）。

    Returns:
        pd.DataFrame: 整えた行（``age``, ``placeholder`` 付き）。

    Examples:
        >>> raw = pd.DataFrame({
        ...     "ym": [202401] * 4, "valdate": [20240102, 20230101, 20240102, 20240102],
        ...     **{c: [np.nan] * 4 for c in PCT_COLUMNS},
        ... })
        >>> raw["free_float_pct"] = [100.0, 40.0, 30.0, np.nan]
        >>> raw["strat_hold_pct"] = [np.nan, 60.0, 70.0, 21.0]
        >>> out = clean_rows(raw)
        >>> out["age"].tolist(), out["placeholder"].tolist(), out["free_float_pct"].tolist()
        ([0, 0, 0], [True, False, False], [100.0, 30.0, 79.0])
    """
    df = raw.copy()
    df["age"] = valdate_age(df["ym"], df["valdate"])
    df = df.loc[df["age"] <= max_age].copy()
    recover = df["free_float_pct"].isna() & df["strat_hold_pct"].between(0, 100)
    df.loc[recover, "free_float_pct"] = 100.0 - df.loc[recover, "strat_hold_pct"]
    bad = (df["strat_hold_pct"] > 100) | ~df["free_float_pct"].between(0, 100)
    bad &= df["free_float_pct"].notna() | df["strat_hold_pct"].notna()
    df.loc[bad, PCT_COLUMNS] = np.nan
    df["placeholder"] = df["strat_hold_pct"].isna() & (df["free_float_pct"] == 100)
    return df.reset_index(drop=True)


def resolve_placeholders(
    rows: pd.DataFrame, window: int = WIDELY_HELD_WINDOW
) -> pd.DataFrame:
    """仮置きの行を「戦略保有なし」（0）か欠損に決め、``promoter_pct`` を足す。

    仮置き（``strat_hold_pct`` 欠損・``free_float_pct = 100``）は、本当に支配株主のいない銘柄のほかに、
    上場・IPO 直後の未収録や、生きている系列の途中で 1〜数か月だけ値が抜けた行にも出る（後の 2 つを 0 とみなすと
    ``ff_pct = 100`` と 40〜90%pt の偽の変化が出る）。そこで、ファイル :math:`f` の仮置きは次の両方を満たすときだけ
    「戦略保有なし」（戦略保有と内訳を 0、浮動株 100）とし、それ以外は割合をすべて欠損にする。

    1. 同じ BID の行がファイル :math:`f - window` にある（上場直後・初出ではない）。
    2. ファイル :math:`f - window` 〜 :math:`f - 1` の同じ BID の行に、実際の ``strat_hold_pct`` が 1 つも無い。

    どちらも :math:`f` より前のファイルしか見ないので先読みにならない。

    Args:
        rows (pd.DataFrame): :func:`map_to_bid` の出力（``ym``, ``bid``, ``placeholder`` と割合の列。
            (``ym``, ``bid``) で一意）。
        window (int): 遡って確かめる月数（1 以上）。

    Returns:
        pd.DataFrame: ``rows`` と同じ行で、仮置きを埋めるか欠損にし、``promoter_pct`` を足したもの。

    Raises:
        ValueError: ``window < 1`` の場合。

    Examples:
        >>> yms = [202001 + i for i in range(6)]
        >>> rows = pd.DataFrame({"ym": yms, "bid": "A",
        ...                      **{c: np.nan for c in PCT_COLUMNS}, "placeholder": True})
        >>> rows["free_float_pct"] = 100.0
        >>> rows.loc[1, ["free_float_pct", "strat_hold_pct", "placeholder"]] = [60.0, 40.0, False]
        >>> resolve_placeholders(rows, window=2)["free_float_pct"].tolist()
        [nan, 60.0, nan, nan, 100.0, 100.0]
    """
    if window < 1:
        raise ValueError("window は 1 以上")
    df = rows.copy()
    mi = month_index(df["ym"])
    months = np.arange(mi.min(), mi.max() + 1)
    present = (
        pd.DataFrame({"m": mi, "bid": df["bid"].to_numpy(), "v": 1.0})
        .pivot(index="m", columns="bid", values="v")
        .reindex(months)
        .fillna(0.0)
    )
    real = (
        pd.DataFrame(
            {
                "m": mi,
                "bid": df["bid"].to_numpy(),
                "v": df["strat_hold_pct"].notna().astype(float).to_numpy(),
            }
        )
        .pivot(index="m", columns="bid", values="v")
        .reindex(months)
        .fillna(0.0)
    )
    old_enough = present.shift(window) == 1.0
    no_real = real.shift(1).rolling(window, min_periods=window).sum() == 0.0
    ok = (old_enough & no_real).stack()
    ok.index.names = ["m", "bid"]
    key = pd.MultiIndex.from_arrays([mi, df["bid"].to_numpy()], names=["m", "bid"])
    accept = ok.reindex(key, fill_value=False).to_numpy() & df["placeholder"].to_numpy()
    reject = df["placeholder"].to_numpy() & ~accept
    fill_cols = [*COMPONENT_COLUMNS, "foreign_held_pct", "strat_hold_pct"]
    df.loc[accept, fill_cols] = 0.0
    df.loc[accept, "free_float_pct"] = 100.0
    df.loc[reject, PCT_COLUMNS] = np.nan
    df["promoter_pct"] = df[PROMOTER_COLUMNS].sum(axis=1, skipna=False)
    return df


def map_to_bid(
    df: pd.DataFrame, mapping: pd.DataFrame, univ_sedol: pd.DataFrame
) -> pd.DataFrame:
    """SEDOL を BID に付け替え、1 つの (ファイル月, BID) に 1 行を残す。

    SEDOL → BID はファイルの月ごとに :func:`build_market_panel._resolve_sedols` で選ぶ（SEDOL が時期によって別の BID に
    使われた場合に対応）。1 つの BID に複数行が付いたら、(1) その月のユニバースの SEDOL と一致する行、(2) ``age`` の小さい行、
    (3) 割合の欠損が少ない行、の順で 1 行を選ぶ。

    Args:
        df (pd.DataFrame): ``ym``, ``sedol``, ``age`` と割合の列を持つ行（:func:`clean_rows` の出力）。
        mapping (pd.DataFrame): :func:`build_market_panel.sedol_map` の出力（``sedol, bid, first, last``）。
        univ_sedol (pd.DataFrame): ``yyyymm, bid, sedol``（各月ユニバースの SEDOL）。

    Returns:
        pd.DataFrame: ``bid`` 列付きの行（(``ym``, ``bid``) で一意）。

    Examples:
        >>> mapping = pd.DataFrame({"sedol": ["S1", "S2"], "bid": ["B", "B"],
        ...                         "first": [200001, 202001], "last": [201912, 202512]})
        >>> univ = pd.DataFrame({"yyyymm": [202101], "bid": ["B"], "sedol": ["S2"]})
        >>> df = pd.DataFrame({"ym": [202101, 202101], "sedol": ["S1", "S2"], "age": [0, 0],
        ...                    "free_float_pct": [40.0, 41.0]})
        >>> map_to_bid(df, mapping, univ)[["bid", "sedol"]].values.tolist()
        [['B', 'S2']]
    """
    univ_keys = set(
        zip(univ_sedol["yyyymm"], univ_sedol["bid"], univ_sedol["sedol"], strict=True)
    )
    pct = [c for c in df.columns if c.endswith("_pct")]
    out = []
    for ym, g in df.groupby("ym", sort=True):
        m = _resolve_sedols(mapping, int(ym))
        g = g.merge(m, on="sedol", how="inner")
        if g.empty:
            continue
        g["_univ"] = [
            (int(ym), b, s) in univ_keys
            for b, s in zip(g["bid"], g["sedol"], strict=True)
        ]
        g["_nna"] = g[pct].notna().sum(axis=1)
        g = g.sort_values(
            ["bid", "_univ", "age", "_nna", "sedol"],
            ascending=[True, False, True, False, True],
        ).drop_duplicates("bid")
        out.append(g.drop(columns=["_univ", "_nna"]))
    return pd.concat(out, ignore_index=True)


def to_panel(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """縦持ちの 1 列を「ファイル月の月末 × BID」のパネルにする（月は欠けなく並べる）。

    Args:
        df (pd.DataFrame): ``ym``, ``bid`` と ``column`` を持つ表（(``ym``, ``bid``) で一意）。
        column (str): 値の列。

    Returns:
        pd.DataFrame: 月末 × BID（間の月にファイルが無ければ全欠損の行）。

    Examples:
        >>> df = pd.DataFrame({"ym": [202001, 202003], "bid": ["A", "A"], "x": [1.0, 2.0]})
        >>> to_panel(df, "x")["A"].tolist()
        [1.0, nan, 2.0]
    """
    p = df.pivot(index="ym", columns="bid", values=column)
    p.index = pd.DatetimeIndex([to_timestamp(int(i)) for i in p.index])
    full = pd.date_range(p.index.min(), p.index.max(), freq="M")
    return p.reindex(full)


def change(
    panel: pd.DataFrame, k: int, entity: pd.DataFrame | None = None
) -> pd.DataFrame:
    """ファイル月 :math:`f` の値 − ファイル月 :math:`f-k` の値（どちらかが欠損なら欠損）。

    ``panel`` の行が月ごとに欠けなく並んでいることを確かめてから、行を ``k`` 個ずらして引く（後の月は使わない）。
    ``entity`` を渡すと、:math:`f` と :math:`f-k` で選ばれた行の Datastream の系列（``INFOCODE``）が違う、
    または分からない場合も欠損にする（合併・再上場などで BID に付く系列が替わったときの偽の変化を防ぐ）。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄（:func:`to_panel` の出力）。
        k (int): 何か月前と比べるか（1 以上）。
        entity (pd.DataFrame | None): ``panel`` と同じ形の系列 ID（``infocode``）のパネル。``None`` なら確かめない。

    Returns:
        pd.DataFrame: 変化（%pt）。

    Raises:
        ValueError: ``k < 1``、月が欠けている、または ``entity`` の形が ``panel`` と違う場合。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=4, freq="M")
        >>> p = pd.DataFrame({"A": [50.0, 52.0, np.nan, 55.0]}, index=idx)
        >>> change(p, 1)["A"].tolist()
        [nan, 2.0, nan, nan]
        >>> change(p, 3)["A"].tolist()
        [nan, nan, nan, 5.0]
        >>> e = pd.DataFrame({"A": [1.0, 2.0, 2.0, 2.0]}, index=idx)
        >>> change(p, 3, e)["A"].tolist()
        [nan, nan, nan, nan]
    """
    if k < 1:
        raise ValueError("k は 1 以上")
    full = pd.date_range(panel.index.min(), panel.index.max(), freq="M")
    if not panel.index.equals(full):
        raise ValueError("panel の月が欠けている（to_panel で並べ直す）")
    out = panel - panel.shift(k)
    if entity is not None:
        if not (
            entity.index.equals(panel.index) and entity.columns.equals(panel.columns)
        ):
            raise ValueError("entity は panel と同じ形にする")
        same = entity.eq(entity.shift(k)) & entity.notna()
        out = out.where(same)
    return out


def apply_lag(panel: pd.DataFrame, lag: int) -> pd.DataFrame:
    """ファイル月 :math:`f` の値をスコア月 :math:`f + lag` に移す（末尾は ``lag`` か月延ばす）。

    Args:
        panel (pd.DataFrame): ファイル月末 × 銘柄（月は欠けなく並ぶ）。
        lag (int): ずらす月数（0 以上）。

    Returns:
        pd.DataFrame: スコア月末 × 銘柄。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=2, freq="M")
        >>> out = apply_lag(pd.DataFrame({"A": [1.0, 2.0]}, index=idx), 1)
        >>> [d.strftime("%Y%m") for d in out.index], out["A"].tolist()
        (['202001', '202002', '202003'], [nan, 1.0, 2.0])
    """
    if lag < 0:
        raise ValueError("lag は 0 以上")
    full = pd.date_range(
        panel.index.min(), panel.index.max() + pd.offsets.MonthEnd(lag), freq="M"
    )
    return panel.reindex(full).shift(lag)


def build_scores(rows: pd.DataFrame, lag: int = LAG) -> dict[str, pd.DataFrame]:
    """水準 7 本と変化 6 本のスコアを作る（ユニバースで絞る前）。

    ``rows`` に ``infocode`` 列があれば、変化は :math:`f` と :math:`f-k` で同じ ``INFOCODE`` の行どうし、かつ
    「どちらも実際の値」または「どちらも戦略保有なしとみなした仮置き」の組に限る（:func:`change`）。
    実際の値と仮置きの間の変化は、長く続いた仮置き（未収録）の後に値が戻った場合などの偽の変化が多いので使わない。

    Args:
        rows (pd.DataFrame): :func:`resolve_placeholders` の出力（``ym``, ``bid``, 割合の列, ``promoter_pct``,
            任意で ``infocode``）。
        lag (int): スコア月 t にファイル t − ``lag`` を使う。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → スコア月末 × BID。

    Examples:
        >>> scores = build_scores(rows)  # doctest: +SKIP
        >>> sorted(scores)[:3]  # doctest: +SKIP
        ['cmpy_pct', 'd12_ff', 'd12_foreign']
    """
    cols = set(LEVELS.values()) | {c for c, _ in CHANGES.values()}
    panels = {c: to_panel(rows, c) for c in cols}
    entity = None
    if "infocode" in rows.columns:
        widely = rows.get("placeholder", pd.Series(False, index=rows.index))
        key = rows["infocode"] * 2 + widely.astype(bool).astype(float)
        entity = to_panel(rows.assign(_entity=key), "_entity")
    scores = {name: apply_lag(panels[col], lag) for name, col in LEVELS.items()}
    for name, (col, k) in CHANGES.items():
        scores[name] = apply_lag(change(panels[col], k, entity), lag)
    return scores


def restrict(panel: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """ユニバースの構成銘柄・月に絞る。

    Args:
        panel (pd.DataFrame): スコア月末 × 銘柄。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。

    Returns:
        pd.DataFrame: ``universe`` と同じ形で、非構成銘柄は NaN。

    Examples:
        >>> idx = pd.date_range("2020-01-31", periods=1, freq="M")
        >>> u = pd.DataFrame({"A": [1.0], "B": [np.nan]}, index=idx)
        >>> restrict(pd.DataFrame({"A": [3.0], "B": [4.0]}, index=idx), u).iloc[0].tolist()
        [3.0, nan]
    """
    p = panel.reindex(index=universe.index, columns=universe.columns)
    return p.where(universe.notna()).replace([np.inf, -np.inf], np.nan)


def sanity_ic(
    scores: Mapping[str, pd.DataFrame],
    fwd: pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """スコアごとに翌月リターンとの順位 IC（Spearman）の平均と t 値、カバレッジを出す（参考）。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月末 × 銘柄（ユニバースで絞ったもの）。
        fwd (pd.DataFrame): 月末 × 銘柄の翌月リターン（``fwd_rtn_1m``）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバース。

    Returns:
        pd.DataFrame: 行 = スコア、列 = ``coverage, ic_mean, t_stat, hit_rate, n``。

    Examples:
        >>> tab = sanity_ic(scores, fwd, univ)  # doctest: +SKIP
    """
    rows = {}
    n_univ = universe.notna().sum(axis=1)
    for name, panel in scores.items():
        cnt = panel.notna().sum(axis=1)
        live = cnt > 0
        ic = information_coefficient(panel.loc[live], fwd, universe, min_obs=30)
        s = ic_summary(ic)
        rows[name] = {
            "coverage": float((cnt[live] / n_univ[live]).mean()),
            "ic_mean": s["mean"],
            "t_stat": s["t_stat"],
            "hit_rate": s["hit_rate"],
            "n": int(s["n"]),
        }
    return pd.DataFrame(rows).T


def write_scores(
    scores: Mapping[str, pd.DataFrame],
    universe: pd.DataFrame,
    dest_root: Path,
    ic_table: pd.DataFrame | None = None,
    lag: int = LAG,
) -> None:
    """ユニバースの構成銘柄に絞って ``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月末 × 銘柄（:func:`restrict` 済み）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト（非構成は NaN）。
        dest_root (Path): ``alpha/shareholdings`` ディレクトリ。
        ic_table (pd.DataFrame | None): :func:`sanity_ic` の出力（README の参考表）。
        lag (int): 使ったラグ（README に書く）。

    Returns:
        None

    Examples:
        >>> write_scores(scores, univ, Path("input/msci_india_imi/alpha/shareholdings"))  # doctest: +SKIP
    """
    lines = []
    for name, p in scores.items():
        n, first, last, cov = 0, None, None, []
        for date, row in p.iterrows():
            v = row.dropna()
            if v.empty:
                continue
            write_score_file(dest_root / name / f"{to_int(date)}.dat", name, v)
            n += 1
            first = first or to_int(date)
            last = to_int(date)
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
    text = (
        "# 保有者割合（shareholdings）\n\n"
        "`scripts/build_shareholdings.py` で `data/shareholdings`（Datastream の戦略保有の内訳。"
        "`scripts/convert_shareholdings.py` で生 pkl から変換）から生成。"
        f"スコア月 t には **月 t − {lag} のファイル** の値を使い、各月ユニバースの構成銘柄に絞った素の値"
        "（z 化しない）。変化はファイル f と f − k の差だけで作る。\n\n"
        "| スコア | 定義 | 期間 | カバレッジ |\n| --- | --- | --- | --- |\n"
        + "\n".join(lines)
        + "\n\n"
        "## 加工ルール\n\n"
        f"- ファイル {DATA_START} 以降を使う（それ以前は戦略保有が未収録の仮置きが大半）。\n"
        f"- `VALDATE` がファイルの月より {MAX_AGE_MONTHS} か月を超えて古い行は捨てる"
        "（系列が止まった銘柄）。名前の `DEAD` は使わない（ダウンロード時点の名前なので先読みになる）。\n"
        "- `free_float_pct` 欠損で `strat_hold_pct` が 0〜100 の行は `free_float_pct = 100 − strat_hold_pct` で補う。"
        "`strat_hold_pct > 100` の行は欠損。\n"
        "- `strat_hold_pct` 欠損かつ `free_float_pct = 100` の仮置きは、同じ BID の行が "
        f"{WIDELY_HELD_WINDOW} か月前のファイルにあり、かつ過去 {WIDELY_HELD_WINDOW} か月のファイルに実際の "
        "`strat_hold_pct` が無いときだけ戦略保有 0（内訳もすべて 0、浮動株 100）とみなし、それ以外"
        "（上場直後・系列の途中の抜け）は欠損。\n"
        "- 変化はファイル f と f − k で `INFOCODE` が同じで、両端がどちらも実際の値か、どちらも 0 とみなした"
        "仮置きのときだけ作る。\n"
        "- SEDOL → BID は `build_market_panel.sedol_map` / `_resolve_sedols`。1 つの BID に複数行が付いたら、"
        "その月のユニバースの SEDOL → `VALDATE` の新しい順 → 欠損の少ない順で 1 行。\n"
        "- `data/shareholdings` は SEDOL キーの中間 CSV（`bid` 列もスコア列も無い）なので、`build_input.py` の "
        "`GENERATED_GROUPS`（`data/{name}/YYYYMM` を `bid` + スコア列として読む）には登録しない。"
        "`alpha/LIST.md` に載せるときは `ALPHA_GROUPS` に直接足し、このスクリプトで生成する。\n\n"
        + FINDINGS
    )
    if ic_table is not None:
        tab = ["| スコア | カバレッジ | 平均 IC | t 値 | IC > 0 の割合 | 月数 |"]
        tab.append("| --- | --- | --- | --- | --- | --- |")
        for name, r in ic_table.iterrows():
            tab.append(
                f"| `{name}` | {r['coverage']:.3f} | {r['ic_mean']:+.4f} | "
                f"{r['t_stat']:+.2f} | {r['hit_rate']:.2f} | {int(r['n'])} |"
            )
        text += (
            "\n## 参考: 翌月リターンとの順位 IC\n\n"
            f"`risk_models/{RISK_MODEL}/return` の `fwd_rtn_1m` との月次 Spearman 順位 IC（ユニバース内、"
            "1 か月 30 銘柄以上）。素の値なので、規模・業種などの既存特性を制御した評価ではない。"
            "変化スコアは 0（変化なし）が大半で同順位が多い。\n\n"
            + "\n".join(tab)
            + "\n"
        )
    dest_root.mkdir(parents=True, exist_ok=True)
    (dest_root / "README.md").write_text(text, encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``input_root``, ``data_root``, ``start``, ``end``, ``lag``, ``dest``, ``no_ic``。

    Examples:
        >>> parse_args(["--start", "200801"]).start
        200801
        >>> parse_args([]).lag
        1
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--start", type=int, default=200301)
    p.add_argument("--end", type=int, default=202607)
    p.add_argument("--lag", type=int, default=LAG, help="スコア月 t にファイル t − lag")
    p.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="出力先（既定 {input-root}/alpha/shareholdings）",
    )
    p.add_argument("--no-ic", action="store_true", help="参考 IC を計算しない")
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
    store = InputStore(args.input_root)
    universe = store.universe(args.start, args.end)
    ul = load_universe_long(args.data_root)
    mapping = sedol_map(ul)
    raw = load_files(
        args.data_root / "shareholdings", max(args.start, DATA_START), args.end
    )
    rows = map_to_bid(clean_rows(raw), mapping, ul[["yyyymm", "bid", "sedol"]])
    rows = resolve_placeholders(rows)
    n_ph = int(rows["placeholder"].sum())
    n_ok = int((rows["placeholder"] & rows["strat_hold_pct"].notna()).sum())
    logger.info(
        "%d 行（%d BID）。仮置き %d 行のうち戦略保有なしとみなしたもの %d 行",
        len(rows),
        rows["bid"].nunique(),
        n_ph,
        n_ok,
    )
    scores = {k: restrict(v, universe) for k, v in build_scores(rows, args.lag).items()}
    ic_table = None
    if not args.no_ic:
        fwd = store.returns(RISK_MODEL, "fwd_rtn_1m", args.start, args.end)
        ic_table = sanity_ic(scores, fwd, universe)
        logger.info("参考 IC:\n%s", ic_table.round(4).to_string())
    dest = args.dest or args.input_root / "alpha" / GROUP
    write_scores(scores, universe, dest, ic_table, args.lag)


if __name__ == "__main__":
    main()
