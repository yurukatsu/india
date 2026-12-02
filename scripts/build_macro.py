"""Bloomberg のマクロ系列（``data/macro/macro.xlsx``）を日次の表に変換し、月次の状態変数も作る。

入力はシート ``data``: 0〜3 行目がヘッダー（分類 / 名称 / ティッカー / フィールド）、4 行目が列名
（``date``, ``GIND3M Index__PX_LAST`` …）、5 行目からデータ。行は土日を含む暦日で、欠損は文字列 ``#N/A N/A``。

出力（``data/macro/``）:

| ファイル | 内容 |
| --- | --- |
| ``daily.pkl`` | 日付 × 系列 ID（``gind5yr``, ``usgg10yr``, ``usdinr``, ``dxy``, ``co1``, ``spx``, ``vix``, ``m1ef``, ``m1ef0it`` …）の float |
| ``series.csv`` | ``id, ticker, field, name, category, first, last, n_obs, note`` |
| ``monthly.pkl`` | :func:`market_states.macro_states` の出力（月末 × 状態、月末 t に確定） |

変換の規則:

- **土日の行**: 前の行と全列が同じ行（前日の値で埋めただけの行）は除く。値が変わった土日の行
  （インドの特別取引日: 予算発表日・ムフラット取引。変わるのは SENSEX / NIFTY だけ）は残す。
  平日の祝日の行は前日の値のコピーのまま残す（月末値は「その月の最終行以前の最後の有効値」なので影響しない）。
- **欠損**: ``#N/A N/A`` は NaN。前の値で埋めることはしない（Bloomberg 側で既に埋められている）。
- **張り付き**: 同じ値が ``STALE_RUN`` 行（約 1 か月）を超えて続いたら、``STALE_RUN + 1`` 行目以降を NaN
  （``GIND20YR`` の 2013-01〜2016-07、``GIND30YR`` の 2016 年など、更新が止まっていた期間）。各行の判定は
  その行までのデータだけで決まる（後のデータで過去の行の NaN が変わらない）。
- **取り込みミスの系列**: 他の列とほぼ同じ値（:data:`DUPLICATE_THRESHOLD` 以上の日で一致）の組を探し、
  :data:`KNOWN_DUPLICATES` に載っている組が **実際に見つかったときだけ** その系列を全期間 NaN にする
  （``GIND10YR`` は 2013-01-01 以降が ``CL1``（WTI 原油）と同じ値）。取り直して一致しなくなれば自動で使われる。
  それ以外の重複は警告を出し、``series.csv`` の ``note`` に書く（NaN にはしない）。
- **注記**: :data:`SERIES_NOTES` の系列（値が疑わしいが NaN にはしないもの。``GIND1YR`` など）は ``note`` に書く。

月末のサンプリングと状態変数の定義は ``scripts/market_states.py`` の :func:`market_states.macro_states` を参照。
月末の基準日はインドの最終取引日で、``--calendar``（既定 ``data/market_panel/daily_index.pkl`` の index、
``lagged_states`` と同じ営業日）から取る。カレンダーの範囲外（パネルより新しい月）は NIFTY / SENSEX から推定する。

Examples:
    変換と月次状態の作成::

        uv run python scripts/build_macro.py

    インド国債の年限を指定（GIND10YR を取り直した後など。``CL1`` との一致が無くなっていれば NaN にされない。
    一致が残っていると ``in_yld`` を作れないのでエラーで止まる）::

        uv run python scripts/build_macro.py --india-tenor 10yr
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from market_states import drop_weekend_copies, macro_states

logger = logging.getLogger("build_macro")

DEFAULT_XLSX = Path("data") / "macro" / "macro.xlsx"
DEFAULT_OUT_DIR = Path("data") / "macro"
DEFAULT_CALENDAR = Path("data") / "market_panel" / "daily_index.pkl"
SHEET = "data"
HEADER_ROWS = 4  # 0〜3 行目: category, name, ticker, field
NA_STRINGS = ("#N/A N/A", "#N/A", "#N/A Invalid Security")
STALE_RUN = 22  # 同じ値がこの行数を超えて続いたら張り付きとみなす
DUPLICATE_THRESHOLD = 0.95  # 2 つの列で値が一致する日の比率がこれ以上なら重複とみなす

#: 既知の取り込みミス: (壊れた系列, 一致する系列) → 理由。:func:`find_duplicate_columns` がこの組を
#: 見つけたときだけ、壊れた系列を全期間 NaN にする。
KNOWN_DUPLICATES: dict[tuple[str, str], str] = {
    ("gind10yr", "cl1"): (
        "2013-01-01 以降の値が CL1（WTI 原油第 1 限月）と同じ。Bloomberg からの取り直しが必要"
    ),
}

#: 値が疑わしい系列（ID → 注記）。NaN にはせず ``series.csv`` の ``note`` に書く。
SERIES_NOTES: dict[str, str] = {
    "gind1yr": (
        "値が疑わしい（流動性の低いジェネリック / 価格エラーの疑い）: 2019〜2022 年に 2Y を 1〜2pt 上回り、"
        "全期間の約 7 割の日で 5Y も上回る（例 2020-06-30: 3M 3.12, 1Y 5.89, 2Y 4.21, 5Y 5.28）。状態変数には使わない"
    ),
    "gind20yr": "流動性が低く更新が止まる期間が長い。状態変数には使わない",
    "gind30yr": "流動性が低く更新が止まる期間がある。状態変数には使わない",
}


def series_id(ticker: str) -> str:
    """Bloomberg ティッカーから短い系列 ID を作る（小文字、市場区分を除く）。

    Args:
        ticker (str): ``"GIND10YR Index"``, ``"USDINR Curncy"``, ``"CO1 Comdty"`` など。

    Returns:
        str: ``"gind10yr"``, ``"usdinr"``, ``"co1"`` など。

    Examples:
        >>> series_id("GIND10YR Index"), series_id("USDINR Curncy"), series_id("M1EF0IT Index")
        ('gind10yr', 'usdinr', 'm1ef0it')
    """
    return ticker.strip().split()[0].lower()


def read_macro_xlsx(
    path: str | Path, sheet: str = SHEET
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``macro.xlsx`` を読み、暦日 × 系列の表と系列のメタ情報に分ける。

    Args:
        path (str | Path): ``macro.xlsx`` のパス。
        sheet (str): シート名。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: (日付 × 系列 ID の float（``#N/A`` は NaN）,
        ``id, ticker, field, name, category`` のメタ情報)。

    Examples:
        >>> daily, meta = read_macro_xlsx("data/macro/macro.xlsx")  # doctest: +SKIP
        >>> meta.loc[meta["id"] == "usdinr", "ticker"].item()  # doctest: +SKIP
        'USDINR Curncy'
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    head = raw.iloc[:HEADER_ROWS, 1:]
    colnames = raw.iloc[HEADER_ROWS, 1:].astype(str)
    tickers = [c.split("__")[0] for c in colnames]
    fields = [c.split("__")[1] if "__" in c else "" for c in colnames]
    meta = pd.DataFrame(
        {
            "id": [series_id(t) for t in tickers],
            "ticker": tickers,
            "field": fields,
            "name": head.iloc[1].fillna("").astype(str).str.strip().to_numpy(),
            "category": head.iloc[0].ffill().astype(str).to_numpy(),
        }
    )
    if meta["id"].duplicated().any():
        raise ValueError(
            f"系列 ID が重複: {meta['id'][meta['id'].duplicated()].tolist()}"
        )
    body = raw.iloc[HEADER_ROWS + 1 :]
    dates = pd.to_datetime(body.iloc[:, 0])
    values = body.iloc[:, 1:].replace(list(NA_STRINGS), np.nan)
    values = values.apply(pd.to_numeric, errors="coerce").astype(float)
    values.columns = meta["id"].tolist()
    values.index = pd.DatetimeIndex(dates, name="date")
    values = values[~values.index.duplicated(keep="last")].sort_index()
    return values, meta


def mask_stale_runs(daily: pd.DataFrame, max_run: int = STALE_RUN) -> pd.DataFrame:
    """同じ値が ``max_run`` 行を超えて続いたら、``max_run + 1`` 行目以降を NaN にする（因果的）。

    各行は「その行までに同じ値が何行続いているか」だけで判定する。区間全体の長さ（後のデータ）は見ないので、
    データを途中で切っても切る前の行の結果は変わらない（先読みにならない）。NaN は連続を切る。

    Args:
        daily (pd.DataFrame): 日付 × 系列（土日のコピー行は除いたもの）。
        max_run (int): 許す連続行数。

    Returns:
        pd.DataFrame: 張り付きの行を NaN にしたもの。

    Examples:
        >>> df = pd.DataFrame({"x": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0]})
        >>> mask_stale_runs(df, max_run=3)["x"].tolist()
        [1.0, 2.0, 2.0, 2.0, nan, nan, 3.0]
    """
    out = daily.copy()
    for c in daily.columns:
        s = daily[c]
        valid = s.notna()
        block = (s.ne(s.shift(1)) | ~valid).cumsum()
        pos = s.groupby(
            block
        ).cumcount()  # 区間内の 0 始まりの位置（その行までの情報だけ）
        out.loc[(pos >= max_run) & valid, c] = np.nan
    return out


def find_duplicate_columns(
    daily: pd.DataFrame, threshold: float = DUPLICATE_THRESHOLD, min_obs: int = 250
) -> list[tuple[str, str, float]]:
    """値がほぼ同じ列の組を探す（取り込みミスの検出）。

    Args:
        daily (pd.DataFrame): 日付 × 系列。
        threshold (float): 一致する日の比率の閾値。
        min_obs (int): 両方に値がある日数の下限。

    Returns:
        list[tuple[str, str, float]]: ``(列 a, 列 b, 一致率)`` のリスト。

    Examples:
        >>> df = pd.DataFrame({"a": np.arange(300.0), "b": np.arange(300.0), "c": np.ones(300)})
        >>> find_duplicate_columns(df)
        [('a', 'b', 1.0)]
    """
    cols = daily.columns
    arr = daily.to_numpy()
    out = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = arr[:, i], arr[:, j]
            both = np.isfinite(a) & np.isfinite(b)
            if both.sum() < min_obs:
                continue
            frac = float(np.mean(a[both] == b[both]))
            if frac >= threshold:
                out.append((cols[i], cols[j], frac))
    return out


def clean_daily(
    daily: pd.DataFrame,
    known_duplicates: dict[tuple[str, str], str] | None = None,
    broken: dict[str, str] | None = None,
    series_notes: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """土日のコピー行を除き、張り付き・取り込みミスの系列を NaN にする。

    取り込みミスの判定（:func:`find_duplicate_columns`）は全期間で行う。これは「その列が別の系列だった」という
    データの正否の判定で、時点ごとの値を決めるものではない（NaN にするなら全期間）。

    Args:
        daily (pd.DataFrame): :func:`read_macro_xlsx` の暦日の表。
        known_duplicates (dict[tuple[str, str], str] | None): (壊れた系列, 一致する系列) → 理由。この組が
            実際に一致したときだけ壊れた系列を全期間 NaN にする。``None`` なら :data:`KNOWN_DUPLICATES`。
        broken (dict[str, str] | None): 一致の有無に関係なく全期間 NaN にする系列 ID → 理由（既定は無し）。
        series_notes (dict[str, str] | None): ``note`` に書く注記。``None`` なら :data:`SERIES_NOTES`。

    Returns:
        tuple[pd.DataFrame, dict[str, str]]: (整えた日次の表, 系列 ID → 注記)。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=300)
        >>> x = np.arange(300.0)
        >>> df = pd.DataFrame({"gind10yr": x, "cl1": x, "usdinr": 70 + np.sin(x)}, index=idx)
        >>> clean, notes = clean_daily(df)
        >>> bool(clean["gind10yr"].isna().all()), bool(clean["cl1"].notna().all())
        (True, True)
        >>> clean, notes = clean_daily(df.assign(gind10yr=7 + np.cos(x)))
        >>> bool(clean["gind10yr"].notna().all())
        True
    """
    known_duplicates = (
        KNOWN_DUPLICATES if known_duplicates is None else known_duplicates
    )
    broken = dict(broken or {})
    series_notes = SERIES_NOTES if series_notes is None else series_notes
    notes: dict[str, list[str]] = {}
    out = drop_weekend_copies(daily)
    logger.info("土日のコピー行を除外: %d → %d 行", len(daily), len(out))
    for a, b, frac in find_duplicate_columns(out):
        known = [
            (bad, why)
            for (bad, other), why in known_duplicates.items()
            if {bad, other} == {a, b}
        ]
        if known:
            for bad, why in known:
                logger.warning(
                    "%s と %s の値が %.1f%% の日で一致（既知の取り込みミス）",
                    a,
                    b,
                    100 * frac,
                )
                broken.setdefault(bad, f"{why}（一致率 {frac:.1%}）")
            continue
        logger.warning("%s と %s の値が %.1f%% の日で一致", a, b, 100 * frac)
        for x, y in ((a, b), (b, a)):
            notes.setdefault(x, []).append(f"{y} と {frac:.1%} 一致")
    stale = mask_stale_runs(out)
    masked = out.notna() & stale.isna()
    for c in masked.columns[masked.any()]:
        m = masked[c]
        n_runs = int((m & ~m.shift(1, fill_value=False)).sum())
        days = m.index[m]
        msg = (
            f"張り付き {int(m.sum())} 行（{n_runs} 区間、"
            f"{days[0].date()}〜{days[-1].date()}）を NaN"
        )
        logger.info("%s: %s", c, msg)
        notes.setdefault(c, []).append(msg)
    out = stale
    for c, why in broken.items():
        if c in out.columns:
            out[c] = np.nan
            notes.setdefault(c, []).append(f"全期間 NaN: {why}")
            logger.warning("%s を全期間 NaN にした: %s", c, why)
    for c, note in series_notes.items():
        if c in out.columns:
            notes.setdefault(c, []).append(note)
    return out, {k: "; ".join(v) for k, v in notes.items()}


def load_trading_days(path: str | Path | None) -> pd.DatetimeIndex | None:
    """評価用の営業日カレンダー（``data/market_panel/daily_index.pkl`` の index）を読む。

    ``market_states.lagged_states`` が使う ``panel.days`` と同じ営業日。ファイルが無ければ ``None``
    （:func:`market_states.macro_states` がマクロ系列から推定する）。

    Args:
        path (str | Path | None): 日次指数の pickle（index が営業日）。``None`` なら読まない。

    Returns:
        pd.DatetimeIndex | None: 営業日。

    Examples:
        >>> load_trading_days(None) is None
        True
        >>> days = load_trading_days("data/market_panel/daily_index.pkl")  # doctest: +SKIP
    """
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        logger.warning("%s が無いので取引日をマクロ系列から推定します", path)
        return None
    days = pd.DatetimeIndex(pd.read_pickle(path).index).sort_values()
    logger.info("取引日カレンダー: %s（%s〜%s）", path, days[0].date(), days[-1].date())
    return days


def series_table(
    daily: pd.DataFrame, meta: pd.DataFrame, notes: dict[str, str]
) -> pd.DataFrame:
    """系列ごとの一覧（``series.csv``）を作る。

    Args:
        daily (pd.DataFrame): 整えた日次の表。
        meta (pd.DataFrame): :func:`read_macro_xlsx` のメタ情報。
        notes (dict[str, str]): 系列 ID → 注記。

    Returns:
        pd.DataFrame: ``id, ticker, field, name, category, first, last, n_obs, note``。

    Examples:
        >>> tab = series_table(clean, meta, notes)  # doctest: +SKIP
    """
    tab = meta.copy()
    first = daily.apply(lambda s: s.first_valid_index())
    last = daily.apply(lambda s: s.last_valid_index())
    tab["first"] = tab["id"].map(lambda c: _date_str(first.get(c)))
    tab["last"] = tab["id"].map(lambda c: _date_str(last.get(c)))
    tab["n_obs"] = tab["id"].map(daily.notna().sum()).astype(int)
    tab["note"] = tab["id"].map(notes).fillna("")
    return tab


def _date_str(x: pd.Timestamp | None) -> str:
    """日付を ``YYYY-MM-DD`` にする（欠損は空文字）。

    Args:
        x (pd.Timestamp | None): 日付。

    Returns:
        str: 文字列。

    Examples:
        >>> _date_str(pd.Timestamp("2020-01-31")), _date_str(None)
        ('2020-01-31', '')
    """
    return "" if x is None or pd.isna(x) else x.strftime("%Y-%m-%d")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``xlsx``, ``out_dir``, ``calendar``, ``india_tenor``, ``global_lag``。

    Examples:
        >>> parse_args(["--india-tenor", "10yr"]).india_tenor
        '10yr'
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--calendar",
        type=Path,
        default=DEFAULT_CALENDAR,
        help="月末の基準日に使う営業日（index が日付の pickle）。無ければ NIFTY / SENSEX から推定",
    )
    p.add_argument("--india-tenor", default="5yr")
    p.add_argument("--global-lag", type=int, default=1)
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
    raw, meta = read_macro_xlsx(args.xlsx)
    logger.info(
        "%s: %d 行 × %d 系列（%s〜%s）",
        args.xlsx,
        len(raw),
        raw.shape[1],
        raw.index[0].date(),
        raw.index[-1].date(),
    )
    daily, notes = clean_daily(raw)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    daily.to_pickle(args.out_dir / "daily.pkl")
    series_table(daily, meta, notes).to_csv(args.out_dir / "series.csv", index=False)
    monthly = macro_states(
        daily,
        india_tenor=args.india_tenor,
        global_lag=args.global_lag,
        trading_days=load_trading_days(args.calendar),
    )
    monthly.to_pickle(args.out_dir / "monthly.pkl")
    logger.info(
        "月次状態: %d か月（%s〜%s）× %d",
        len(monthly),
        monthly.index[0].date(),
        monthly.index[-1].date(),
        monthly.shape[1],
    )


if __name__ == "__main__":
    main()
