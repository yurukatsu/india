"""決算説明会の transcript センチメント（transcripts-alpha のイベントスコア）を月次の alpha に変換する。

入力は ``../transcripts-alpha/outputs/event_scores.parquet``（1 イベント 1 行。経営陣の発言を
finbert-fls・finbert-tone・finecat-nli-v2-m で判定し、イベント単位に集計したもの。作り方は
transcripts-alpha の ``docs/design.md``）。銘柄の対応は ``data/map_code/YYYYMM.pkl``（月ごとの
BID ↔ ISIN）で、照合キーは ISIN の先頭 9 文字（``INE`` で始まるもの。株式分割で変わる発行番号を除く）、
それ以外は ISIN 全体とする。

スコア（いずれも素の値。高いほど経営陣の語り口が前向き）:

| スコア | 元の列 | 定義 |
| --- | --- | --- |
| ``v1`` | ``V1`` | 経営陣の全文の ``tone = P(Positive) − P(Negative)`` の平均（ベースライン） |
| ``v2`` | ``V2`` | ``tone`` を FLS 確率 ``p_fls`` で加重平均（本命） |
| ``v2s`` | ``V2s`` | ``tone`` を Specific FLS の確率で加重平均 |
| ``nli_fls`` | ``nli_fls`` | FLS 文の NLI 対数オッズ（含意 vs 矛盾）の平均 |
| ``v2_ens`` | ― | ``v2`` と ``nli_fls`` を各月の断面で正規スコア化して平均（2 モデルのアンサンブル） |
| ``v3_pres`` | ``V3_pres`` | ``v2`` をプレゼン部分だけで計算 |
| ``v3_qa`` | ``V3_qa`` | ``v2`` を Q&A の回答だけで計算 |
| ``v4`` | ``V4`` | 今回の ``V2`` − 前回の ``V2``（前回が 200 日以内の場合のみ） |
| ``staleness`` | ― | 参照したイベントの開催日からリバランス日までの日数（評価用の補助列） |

タイミング（設計書 3.5）:

- リバランス日 :math:`R` は各月の最終営業日（土日だけを休日とみなす）。
- イベントは開催日（インド時間）の ``lag`` 営業日後から使える（既定 ``LAG_BDAYS = 1``）。
  インドの説明会の 6 割は取引終了（15:30）後に始まるので、当日は使わない。
- :math:`R` 時点で使える、その銘柄の最新のイベントを参照する。開催日から :math:`R` まで
  ``MAX_AGE_DAYS = 120`` 日を超えたら欠損にする。経過日数による減衰は入れない。
- 各月ユニバースの構成銘柄に絞って書き出す。

時点の注意: transcript の RIC と社名は取得時点の最新で、ISIN は現在のものから引いている。
照合キーを ISIN の先頭 9 文字にしているので、株式分割による ISIN の変更は吸収されるが、
会社分割・合併で発行体コードが変わった銘柄は、変更前の月に対応しないことがある。

Examples:
    全スコアを生成::

        uv run python scripts/build_transcripts.py

    公表ラグを 3 営業日にして別のグループに書く::

        uv run python scripts/build_transcripts.py --lag 3 --group transcripts_lag3
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphaeval.dates import to_int
from alphaeval.io import InputStore, write_score_file

logger = logging.getLogger("build_transcripts")

DEFAULT_EVENTS = Path("..") / "transcripts-alpha" / "outputs" / "event_scores.parquet"
DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
DEFAULT_MAP_DIR = Path("data") / "map_code"
GROUP = "transcripts"

LAG_BDAYS = 1  # 開催日の何営業日後から使えるか
MAX_AGE_DAYS = 120  # 開催日からリバランス日までの上限

#: 出力名 → event_scores の列名
SCORE_COLUMNS: dict[str, str] = {
    "v1": "V1",
    "v2": "V2",
    "v2s": "V2s",
    "nli_fls": "nli_fls",
    "v3_pres": "V3_pres",
    "v3_qa": "V3_qa",
    "v4": "V4",
}

DESCRIPTIONS: dict[str, str] = {
    "v1": "経営陣の全文の tone（P(Positive) − P(Negative)）の平均。ベースライン",
    "v2": "tone を FLS 確率で加重平均。本命",
    "v2s": "tone を Specific FLS の確率で加重平均",
    "nli_fls": "FLS 文の NLI 対数オッズ（含意 vs 矛盾）の平均",
    "v2_ens": "`v2` と `nli_fls` の断面正規スコアの平均",
    "v3_pres": "`v2` をプレゼン部分だけで計算",
    "v3_qa": "`v2` を Q&A の回答だけで計算",
    "v4": "今回の V2 − 前回の V2（前回が 200 日以内）",
    "staleness": "参照イベントの開催日からリバランス日までの日数（補助列）",
}

EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "match_key",
    "call_start_ist",
    "call_date",
    *SCORE_COLUMNS.values(),
)


def load_events(path: str | Path) -> pd.DataFrame:
    """transcripts-alpha のイベントスコアを読む。

    Args:
        path (str | Path): ``event_scores.parquet`` のパス。

    Returns:
        pd.DataFrame: ``EVENT_COLUMNS`` の列を持つ 1 イベント 1 行の表。``call_date`` は日付（時刻なし）。

    Examples:
        >>> ev = load_events("../transcripts-alpha/outputs/event_scores.parquet")  # doctest: +SKIP
        >>> ev.columns.tolist()[:4]  # doctest: +SKIP
        ['event_id', 'match_key', 'call_start_ist', 'call_date']
    """
    ev = pd.read_parquet(path, columns=list(EVENT_COLUMNS))
    ev["event_id"] = ev["event_id"].astype(str)
    ev["match_key"] = ev["match_key"].astype(str)
    ev["call_start_ist"] = pd.to_datetime(ev["call_start_ist"]).astype("datetime64[ns]")
    ev["call_date"] = (
        pd.to_datetime(ev["call_date"]).dt.normalize().astype("datetime64[ns]")
    )
    return ev.dropna(subset=["match_key"]).reset_index(drop=True)


def available_dates(call_date: pd.Series, lag: int = LAG_BDAYS) -> pd.Series:
    """開催日から、スコアが使えるようになる日（``lag`` 営業日後、土日は休み）を求める。

    土日の開催は直前の金曜の扱いにしてから数える（土曜開催・``lag = 1`` なら月曜）。

    Args:
        call_date (pd.Series): 開催日（インド時間の日付）。
        lag (int): 何営業日後から使えるか。0 なら当日（土日なら翌営業日ではなく直前の金曜）。

    Returns:
        pd.Series: 利用可能日（同じインデックス）。

    Examples:
        >>> d = pd.Series(pd.to_datetime(["2024-01-03", "2024-01-05", "2024-01-06"]))
        >>> available_dates(d, 1).dt.strftime("%a %m-%d").tolist()
        ['Thu 01-04', 'Mon 01-08', 'Mon 01-08']
    """
    days = call_date.to_numpy().astype("datetime64[D]")
    out = np.busday_offset(days, lag, roll="backward")
    return pd.Series(pd.to_datetime(out), index=call_date.index)


def rebalance_date(month_end: pd.Timestamp) -> pd.Timestamp:
    """月末の日付を、その月の最終営業日（土日を除く）に直す。

    Args:
        month_end (pd.Timestamp): 月末の日付。

    Returns:
        pd.Timestamp: 最終営業日。

    Examples:
        >>> rebalance_date(pd.Timestamp("2026-05-31")).date()
        datetime.date(2026, 5, 29)
        >>> rebalance_date(pd.Timestamp("2026-06-30")).date()
        datetime.date(2026, 6, 30)
    """
    return pd.offsets.BMonthEnd().rollback(pd.Timestamp(month_end).normalize())


def latest_events(
    events: pd.DataFrame,
    as_of: pd.Timestamp,
    max_age_days: int = MAX_AGE_DAYS,
) -> pd.DataFrame:
    """``as_of`` 時点で使える、照合キーごとの最新のイベントを返す。

    Args:
        events (pd.DataFrame): :func:`load_events` の出力に ``available`` 列（利用可能日）を足したもの。
        as_of (pd.Timestamp): リバランス日。
        max_age_days (int): 開催日から ``as_of`` までの日数の上限（これを超えたら使わない）。

    Returns:
        pd.DataFrame: ``match_key`` をインデックスとする最新イベントの行と、``staleness``（日数）列。

    Examples:
        >>> ev = pd.DataFrame({
        ...     "match_key": ["A", "A", "B"],
        ...     "call_start_ist": pd.to_datetime(["2024-01-10", "2024-04-10", "2023-08-01"]),
        ...     "call_date": pd.to_datetime(["2024-01-10", "2024-04-10", "2023-08-01"]),
        ...     "available": pd.to_datetime(["2024-01-11", "2024-04-11", "2023-08-02"]),
        ...     "V2": [0.1, 0.2, 0.3],
        ... })
        >>> latest_events(ev, pd.Timestamp("2024-03-29"))[["V2", "staleness"]].to_dict("index")
        {'A': {'V2': 0.1, 'staleness': 79}}
    """
    as_of = pd.Timestamp(as_of)
    age = (as_of - events["call_date"]).dt.days
    ok = (events["available"] <= as_of) & (age <= max_age_days)
    cur = events.loc[ok].assign(staleness=age[ok].astype(int))
    cur = cur.sort_values(["match_key", "call_start_ist"])
    return cur.groupby("match_key").tail(1).set_index("match_key")


def load_key_map(map_dir: str | Path, yyyymm: int) -> pd.Series:
    """その月の BID → 照合キー（ISIN の先頭 9 文字、``INE`` 以外は ISIN 全体）の対応を読む。

    Args:
        map_dir (str | Path): ``data/map_code``（``YYYYMM.pkl`` に ``bid`` と ``isin`` 列）。
        yyyymm (int): 年月。

    Returns:
        pd.Series: BID をインデックスとする照合キー（ISIN が無い銘柄は除く）。

    Raises:
        FileNotFoundError: その月のファイルが無い場合。

    Examples:
        >>> load_key_map("data/map_code", 202606).loc["INDAAA1"]  # doctest: +SKIP
        'INE208A01'
    """
    path = Path(map_dir) / f"{yyyymm}.pkl"
    m = pd.read_pickle(path)
    bid = m["bid"].astype(str).str.strip()
    isin = m["isin"].astype(str).str.strip()
    ok = isin.str.len() == 12
    key = np.where(isin.str.startswith("INE"), isin.str[:9], isin)
    return pd.Series(key, index=bid)[ok.to_numpy()]


def normal_scores(values: pd.Series) -> pd.Series:
    """断面の値を正規スコア（中央順位 ``(rank − 0.5) / n`` の標準正規分位点）に変換する。

    Args:
        values (pd.Series): 1 か月分の値（欠損は NaN のまま）。

    Returns:
        pd.Series: 正規スコア。

    Examples:
        >>> normal_scores(pd.Series([3.0, 1.0, np.nan, 2.0])).round(3).tolist()
        [0.967, -0.967, nan, 0.0]
    """
    r = values.rank()
    n = values.notna().sum()
    return pd.Series(norm.ppf((r - 0.5) / n), index=values.index)


def build_panels(
    events: pd.DataFrame,
    universe: pd.DataFrame,
    map_dir: str | Path,
    lag: int = LAG_BDAYS,
    max_age_days: int = MAX_AGE_DAYS,
) -> dict[str, pd.DataFrame]:
    """月次のスコアパネル（日付 × BID）を作る。ユニバースの構成銘柄だけに値を入れる。

    Args:
        events (pd.DataFrame): :func:`load_events` の出力。
        universe (pd.DataFrame): 日付（月末）× BID のユニバースウェイト（非構成銘柄は NaN）。
        map_dir (str | Path): ``data/map_code``。
        lag (int): 開催日の何営業日後から使えるか。
        max_age_days (int): 開催日からリバランス日までの日数の上限。

    Returns:
        dict[str, pd.DataFrame]: スコア名（``SCORE_COLUMNS`` のキー、``v2_ens``、``staleness``）→ パネル。
        パネルの形は ``universe`` と同じ。

    Examples:
        >>> store = InputStore("input/msci_india_imi")  # doctest: +SKIP
        >>> univ = store.universe(201901, 202606)  # doctest: +SKIP
        >>> panels = build_panels(load_events(DEFAULT_EVENTS), univ, DEFAULT_MAP_DIR)  # doctest: +SKIP
        >>> panels["v2"].notna().sum(axis=1).tail(1)  # doctest: +SKIP
    """
    ev = events.copy()
    ev["available"] = available_dates(ev["call_date"], lag)
    names = [*SCORE_COLUMNS, "staleness"]
    out = {n: np.full(universe.shape, np.nan) for n in names}
    col_pos = pd.Series(np.arange(universe.shape[1]), index=universe.columns)
    for i, d in enumerate(universe.index):
        members = universe.columns[universe.iloc[i].notna().to_numpy()]
        if len(members) == 0:
            continue
        cur = latest_events(ev, rebalance_date(d), max_age_days)
        if cur.empty:
            continue
        keys = load_key_map(map_dir, to_int(d))
        keys = keys[keys.index.isin(members) & keys.isin(cur.index)]
        if keys.empty:
            continue
        rows = cur.loc[keys.to_numpy()]
        pos = col_pos.loc[keys.index].to_numpy()
        for n, c in SCORE_COLUMNS.items():
            out[n][i, pos] = rows[c].to_numpy(dtype=float)
        out["staleness"][i, pos] = rows["staleness"].to_numpy(dtype=float)
    panels = {
        n: pd.DataFrame(v, index=universe.index, columns=universe.columns)
        for n, v in out.items()
    }
    both = panels["v2"].notna() & panels["nli_fls"].notna()
    z2 = panels["v2"].where(both).apply(normal_scores, axis=1)
    zn = panels["nli_fls"].where(both).apply(normal_scores, axis=1)
    panels["v2_ens"] = (z2 + zn) / 2
    return {n: panels[n] for n in [*SCORE_COLUMNS, "v2_ens", "staleness"]}


def coverage_stats(
    panels: Mapping[str, pd.DataFrame], universe: pd.DataFrame
) -> pd.DataFrame:
    """スコアごとの期間・銘柄数・時価カバレッジ（ユニバースウェイトのうちスコアがある割合）の月平均。

    Args:
        panels (Mapping[str, pd.DataFrame]): :func:`build_panels` の出力。
        universe (pd.DataFrame): ユニバースウェイト。

    Returns:
        pd.DataFrame: 行 = スコア、列 = 期間・銘柄数・時価カバレッジ・銘柄カバレッジ。

    Examples:
        >>> coverage_stats(panels, univ).round(2)  # doctest: +SKIP
    """
    rows = {}
    w = universe.div(universe.sum(axis=1), axis=0)
    for n, p in panels.items():
        has = p.notna()
        months = has.any(axis=1)
        if not months.any():
            continue
        first, last = p.index[months][0], p.index[months][-1]
        sel = slice(first, last)
        rows[n] = {
            "期間": f"{to_int(first)}〜{to_int(last)}",
            "銘柄数": float(has.loc[sel].sum(axis=1).mean()),
            "時価カバレッジ": float(w.where(has).loc[sel].sum(axis=1).mean()),
            "銘柄カバレッジ": float(
                (has.sum(axis=1) / universe.notna().sum(axis=1)).loc[sel].mean()
            ),
        }
    return pd.DataFrame(rows).T


def write_panels(
    panels: Mapping[str, pd.DataFrame],
    dest_root: Path,
    stats: pd.DataFrame,
    lag: int,
    max_age_days: int,
    events_path: Path,
) -> None:
    """``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    Args:
        panels (Mapping[str, pd.DataFrame]): スコア名 → パネル（ユニバースに絞り済み）。
        dest_root (Path): 出力先（``input/msci_india_imi/alpha/transcripts``）。
        stats (pd.DataFrame): :func:`coverage_stats` の出力。
        lag (int): 使った公表ラグ（営業日）。
        max_age_days (int): 使った有効期限（日）。
        events_path (Path): 入力のイベントスコアのパス（README に記録）。

    Examples:
        >>> write_panels(panels, Path("input/msci_india_imi/alpha/transcripts"), stats, 1, 120, DEFAULT_EVENTS)  # doctest: +SKIP
    """
    for name, p in panels.items():
        for date, row in p.iterrows():
            v = row.dropna()
            if v.empty:
                continue
            write_score_file(dest_root / name / f"{to_int(date)}.dat", name, v)
        logger.info("%s: %d か月", name, int(p.notna().any(axis=1).sum()))
    lines = [
        "# 決算説明会の transcript センチメント（transcripts）",
        "",
        (
            f"`scripts/build_transcripts.py` で `{events_path.as_posix()}`（transcripts-alpha のイベントスコア）から生成。"
            "経営陣の発言を finbert-fls・finbert-tone・finecat-nli-v2-m で判定し、イベント単位に集計したものを、"
            "`data/map_code` の ISIN（先頭 9 文字）で BID に対応させている。"
        ),
        "",
        (
            f"- 公表ラグ: 開催日（インド時間）の {lag} 営業日後から使う（土日だけを休日とみなす）。"
            "リバランス日は各月の最終営業日。"
        ),
        f"- 有効期限: 開催日からリバランス日まで {max_age_days} 日を超えたら欠損。減衰は入れない。",
        "- 各月ユニバースの構成銘柄に絞る。z 化しない素の値（高いほど前向き）。`v2_ens` だけは断面の正規スコア。",
        "- transcript のデータは 2018 年以降（それより前は推論していない）。",
        "",
        "| スコア | 定義 | 期間 | 銘柄数 | 時価カバレッジ | 銘柄カバレッジ |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for n, r in stats.iterrows():
        lines.append(
            f"| `{n}` | {DESCRIPTIONS.get(n, '')} | {r['期間']} | {r['銘柄数']:.0f} | "
            f"{r['時価カバレッジ']:.2f} | {r['銘柄カバレッジ']:.2f} |"
        )
    lines += [
        "",
        "## 注意",
        "",
        (
            "- **RIC と社名は取得時点の最新**: transcript 側の ISIN は現在のもの。株式分割による ISIN の変更は"
            "先頭 9 文字の照合で吸収するが、会社分割・合併で発行体コードが変わった銘柄は、変更前の月に対応しないことがある。"
        ),
        (
            "- **公表ラグは仮定**: transcript の公開時刻はデータに無い（`last_edited` は公開時刻ではない）。"
            "開催翌営業日には音声・速報で内容が分かる前提。T+0〜T+5 で評価の結果はほぼ変わらない。"
        ),
        "- 評価は `experiments/transcripts/` を参照。",
        "",
    ]
    (dest_root / "README.md").write_text("\n".join(lines))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解釈する。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``events``, ``input_root``, ``map_dir``, ``group``, ``start``, ``end``,
        ``lag``, ``max_age``。

    Examples:
        >>> parse_args(["--lag", "3"]).lag
        3
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    p.add_argument("--group", default=GROUP)
    p.add_argument("--start", type=int, default=201801)
    p.add_argument("--end", type=int, default=202607)
    p.add_argument("--lag", type=int, default=LAG_BDAYS)
    p.add_argument("--max-age", type=int, default=MAX_AGE_DAYS)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """スコアを作って ``alpha/{group}/`` に書き出す。

    Args:
        argv (Sequence[str] | None): コマンドライン引数。

    Examples:
        >>> main(["--start", "202601", "--end", "202606"])  # doctest: +SKIP
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = InputStore(args.input_root)
    univ = store.universe(args.start, args.end)
    events = load_events(args.events)
    logger.info(
        "イベント: %d 件、照合キー %d", len(events), events["match_key"].nunique()
    )
    panels = build_panels(events, univ, args.map_dir, args.lag, args.max_age)
    stats = coverage_stats(panels, univ)
    logger.info("\n%s", stats.round(3).to_string())
    dest = args.input_root / "alpha" / args.group
    write_panels(panels, dest, stats, args.lag, args.max_age, args.events)


if __name__ == "__main__":
    main()
