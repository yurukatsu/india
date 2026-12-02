"""保有構造と資本政策のイベント表（政府・プロモーターの持分変化、株数の増減、無償増資・分割）を作る。

インド特有の仕組みを、銘柄ごとのイベント表（``experiments/event_studies/events/*.csv``）にする。

- **政府の持分売却（ディスインベストメント）**: PSU（政府保有 ≥ 40%）の ``govt_held_pct`` が前のファイルから
  2%pt 以上減り、戦略保有の合計も 1%pt 以上減った（浮動株が増えた）ファイル月。OFS（Offer for Sale）・
  CPSE ETF への拠出・QIP による希薄化を含み、他の PSU への付け替え（例: REC → PFC）は除く。
- **プロモーターの持分変化**: 政府の変化が小さい（|Δ政府| < 1%pt）銘柄で ``promoter_pct``
  （政府 + 事業会社 + 従業員・個人）が 2%pt 以上増えた（買い増し・優先割当）/ 減った（売り出し・希薄化）ファイル月。
  戦略保有の合計も同じ向きに 1%pt 以上動いたものに限る（戦略保有の中の付け替え・分類の変更を除く）。
- **株数の増減**: ``data/turnover_org`` の ``unadj_num_shares`` が、分割・無償増資・ライツ（調整係数）で説明できない
  形で増えた（QIP・優先割当・合併、≥ 2%）/ 減った（自社株買い、≥ 0.5%）日。
- **無償増資・株式分割・ライツ**: ``data/price`` の ``adj_factor`` / ``adj_date``（権利落ち日）。係数の形で分類する。

時点の約束:

- 保有者割合のファイル月 :math:`f` の値は「月 :math:`f` の末（または四半期末）時点」の状況で、四半期の保有パターンは
  期末から 21 日以内に開示される（SEBI LODR 31 条）。→ ``public_date`` = 月 :math:`f` の末 + 21 日（暦日）。
  ``file_date`` = 月 :math:`f` の初日（変化が起きた期間の目安、記述用）。
- 株数の変化は ``num_shares_event_date``（Datastream の効力日）を ``event_date`` とする。Datastream は効力日に
  遡って値を入れるので、実際に知り得た日とは限らない（イベントスタディでは ``event_date`` + 21 日の版も併記する）。
- 無償増資・分割の権利落ち日は事前に公表される（取締役会決議 → 基準日の告知）ので、``date`` = 権利落ち日はそのまま使える。

Examples:
    イベント表を作って ``experiments/event_studies/events/`` に書き出す::

        uv run python scripts/build_events_ownership_capital.py
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from build_market_panel import _resolve_sedols, load_universe_long, sedol_map
from build_shareholdings import (
    DATA_START,
    clean_rows,
    load_files,
    map_to_bid,
    month_index,
    resolve_placeholders,
)

logger = logging.getLogger("build_events_ownership_capital")

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_DEST = Path("experiments") / "event_studies" / "events"

#: 四半期の保有パターンの開示期限（期末から暦日、SEBI LODR 31 条）
DISCLOSURE_LAG_DAYS = 21
#: PSU とみなす政府保有の下限（%、変化前のファイル）
PSU_MIN_GOVT = 40.0
#: 政府・プロモーターの持分変化とみなす最小の幅（%pt）。Datastream の値は整数なので ±1 は丸めの可能性がある
MIN_STAKE_CHANGE = 2.0
#: プロモーターの変化から政府の変化を除く閾値（%pt）
MAX_GOVT_CHANGE_FOR_PROMOTER = 1.0
#: 持分の変化に伴って戦略保有の合計（= 100 − 浮動株）も同じ向きにこれ以上動くことを求める（%pt）。
#: 政府 → 他の PSU（例: REC → PFC）や事業会社どうしの付け替え（分類の変更）を売買と区別するため
MIN_STRAT_CHANGE = 1.0
#: 株数の増加（発行）とみなす範囲（比率）
ISSUE_RANGE: tuple[float, float] = (0.02, 0.25)
#: 株数の減少（自社株買い）とみなす範囲（比率。インドの自社株買いは払込資本 + 準備金の 25% が上限）
BUYBACK_RANGE: tuple[float, float] = (0.005, 0.25)
#: 調整係数（分割・無償・ライツ）の日からこの暦日以内の株数変化は、調整で説明されるとみなして除く
ADJ_BUFFER_DAYS = 45
#: 株数の変化がこの暦日以内に 75% 以上戻ったら、データの誤り（自己株の出し入れなど）とみなす
REVERT_DAYS = 120
#: 同じ銘柄の同じ種類のイベントがこの暦日以内に続いたら 1 つのエピソードにまとめる（公開市場での買付など）
EPISODE_GAP_DAYS = 120
#: 分割とみなす係数（額面 10 → 1、10 → 2、5 → 1 など）
SPLIT_FACTORS: tuple[float, ...] = (0.1, 0.2, 0.05, 0.02, 0.01)
#: 単純な比でない係数のうち、これ以上をライツ・イシュー、未満を会社分割など（``demerger_like``）とみなす
RIGHTS_MIN_FACTOR = 0.85


# ---------------------------------------------------------------------------
# 小道具
# ---------------------------------------------------------------------------
def public_date_from_file_month(
    ym: pd.Series | np.ndarray, lag_days: int = DISCLOSURE_LAG_DAYS
) -> pd.DatetimeIndex:
    """保有者割合のファイル月 ``YYYYMM`` から、値が公開されたとみなす日（月末 + ``lag_days`` 日）を作る。

    Args:
        ym (pd.Series | np.ndarray): ファイル月（``YYYYMM`` の整数）。
        lag_days (int): 月末からの暦日。

    Returns:
        pd.DatetimeIndex: 公開日（暦日。営業日への寄せはイベントスタディ側の ``align`` で行う）。

    Examples:
        >>> public_date_from_file_month(np.array([202403, 202312])).strftime("%Y-%m-%d").tolist()
        ['2024-04-21', '2024-01-21']
    """
    s = pd.Series(np.asarray(ym, dtype=int)).astype(str)
    me = pd.to_datetime(s, format="%Y%m") + pd.offsets.MonthEnd(0)
    return pd.DatetimeIndex(me + pd.Timedelta(days=lag_days))


def file_start_date(ym: pd.Series | np.ndarray) -> pd.DatetimeIndex:
    """ファイル月 ``YYYYMM`` の初日（記述用の 0 日目）。

    Args:
        ym (pd.Series | np.ndarray): ファイル月。

    Returns:
        pd.DatetimeIndex: 月初の日付。

    Examples:
        >>> file_start_date(np.array([202403])).strftime("%Y-%m-%d").tolist()
        ['2024-03-01']
    """
    s = pd.Series(np.asarray(ym, dtype=int)).astype(str)
    return pd.DatetimeIndex(pd.to_datetime(s, format="%Y%m"))


def classify_adjustment(factor: float, max_den: int = 12, tol: float = 1e-4) -> str:
    """価格調整係数（新しい株数 ÷ 古い株数の逆数）から事象の種類を推定する。

    - ``split``: 係数が 0.1 / 0.2 / 0.05 など額面分割に典型の値、またはそれと単純な比の積（分割 + 無償）。
    - ``split_or_bonus``: 0.5（1:1 の無償増資と 2:1 の分割を区別できない）と 0.25。
    - ``bonus``: 分母 ``max_den`` 以下の単純な比（2/3 = 1:2 無償、1/3 = 2:1 無償、0.8 = 1:4 無償など）。
    - ``rights_like``: 単純な比でない 0.85 以上 1 未満の係数（ライツ・イシューの理論値調整が多い。
      例: Reliance 2020-05、Tata Steel 2018-01、M&M Financial 2020-07）。
    - ``demerger_like``: 単純な比でない 0.85 未満の係数（会社分割が多い。例: Thomas Cook → Quess 2019-12、
      Gujarat Fluorochemicals 2019-08、Sanofi India 2024-06）。
    - ``consolidation``: 1 を超える係数（株式併合）。
    - ``none``: 1 または欠損。

    Args:
        factor (float): ``adj_factor``。
        max_den (int): 単純な比とみなす分母の上限。
        tol (float): 比との一致の許容誤差。

    Returns:
        str: 種類。

    Examples:
        >>> [classify_adjustment(f) for f in (0.1, 0.5, 2 / 3, 0.907850, 0.36311, 10.0, 1.0)]
        ['split', 'split_or_bonus', 'bonus', 'rights_like', 'demerger_like', 'consolidation', 'none']
        >>> classify_adjustment(0.2 * 2 / 3)
        'split'
    """
    if factor is None or not np.isfinite(factor) or abs(factor - 1.0) < tol:
        return "none"
    if factor > 1.0:
        return "consolidation"
    for s in SPLIT_FACTORS:
        if abs(factor - s) < tol:
            return "split"
    if abs(factor - 0.5) < tol or abs(factor - 0.25) < tol:
        return "split_or_bonus"
    fr = Fraction(factor).limit_denominator(max_den)
    if abs(float(fr) - factor) < tol:
        return "bonus"
    for s in SPLIT_FACTORS:
        q = factor / s
        fq = Fraction(q).limit_denominator(max_den)
        if q < 1.0 and abs(float(fq) - q) < tol * 10:
            return "split"
    return "rights_like" if factor >= RIGHTS_MIN_FACTOR else "demerger_like"


# ---------------------------------------------------------------------------
# 価格調整（無償増資・分割・ライツ）
# ---------------------------------------------------------------------------
def _read_adjustments(path: Path) -> pd.DataFrame:
    """1 か月分の価格ファイルから、調整の行（銘柄 × 調整日 × 係数）を重複なしで取り出す。"""
    df = pd.read_csv(
        path,
        usecols=["sedol", "adj_date", "adj_factor"],
        dtype={"sedol": str},
    )
    df = df.dropna(subset=["adj_factor", "adj_date"])
    return df.drop_duplicates(["sedol", "adj_date", "adj_factor"])


def load_adjustments(
    price_dir: Path, mapping: pd.DataFrame, workers: int = 8
) -> pd.DataFrame:
    """``data/price/*.csv`` の ``adj_date`` / ``adj_factor`` から調整イベントの表を作る。

    Args:
        price_dir (Path): ``data/price``。
        mapping (pd.DataFrame): :func:`build_market_panel.sedol_map` の出力。
        workers (int): 読み込みの並列数。

    Returns:
        pd.DataFrame: ``bid, sedol, date``（権利落ち日）``, factor, kind``（:func:`classify_adjustment`）。
        (``bid``, ``date``) で一意。

    Examples:
        >>> adj = load_adjustments(Path("data/price"), mapping)  # doctest: +SKIP
    """
    paths = sorted(price_dir.glob("[0-9][0-9][0-9][0-9][0-9][0-9].csv"))
    with ProcessPoolExecutor(workers) as ex:
        frames = list(ex.map(_read_adjustments, paths))
    adj = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["sedol", "adj_date", "adj_factor"]
    )
    adj["date"] = pd.to_datetime(adj["adj_date"])
    adj = attach_bid(adj, mapping, "date")
    adj = adj.sort_values(["bid", "date", "sedol"]).drop_duplicates(["bid", "date"])
    adj["factor"] = adj["adj_factor"].astype(float)
    adj["kind"] = [classify_adjustment(f) for f in adj["factor"]]
    return adj[["bid", "sedol", "date", "factor", "kind"]].reset_index(drop=True)


def attach_bid(df: pd.DataFrame, mapping: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """SEDOL に、その日付の月で有効な BID を付ける（対応の無い行は落とす）。

    Args:
        df (pd.DataFrame): ``sedol`` と ``date_col`` を持つ表。
        mapping (pd.DataFrame): :func:`build_market_panel.sedol_map` の出力。
        date_col (str): 日付の列。

    Returns:
        pd.DataFrame: ``bid`` 列を足した表。

    Examples:
        >>> mapping = pd.DataFrame({"sedol": ["S"], "bid": ["B"], "first": [202001], "last": [202012]})
        >>> df = pd.DataFrame({"sedol": ["S", "T"], "d": pd.to_datetime(["2020-05-01", "2020-05-01"])})
        >>> attach_bid(df, mapping, "d")["bid"].tolist()
        ['B']
    """
    ym = df[date_col].dt.year * 100 + df[date_col].dt.month
    out = []
    for m, g in df.groupby(ym):
        g = g.merge(_resolve_sedols(mapping, int(m)), on="sedol", how="inner")
        out.append(g)
    if not out:
        return df.assign(bid=pd.Series(dtype=str)).iloc[0:0]
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# 株数
# ---------------------------------------------------------------------------
def _read_shares(path: Path) -> pd.DataFrame:
    """1 か月分の ``turnover_org`` から株数の列だけを読む。"""
    return pd.read_csv(
        path,
        usecols=["sedol", "market_date", "unadj_num_shares", "num_shares_event_date"],
        dtype={"sedol": str},
    ).dropna(subset=["unadj_num_shares"])


def load_share_changes(turnover_dir: Path, workers: int = 8) -> pd.DataFrame:
    """``data/turnover_org`` の日次の発行済株数から、値が変わった点だけを取り出す。

    Args:
        turnover_dir (Path): ``data/turnover_org``。
        workers (int): 読み込みの並列数。

    Returns:
        pd.DataFrame: ``sedol, date``（新しい値が初めて出た営業日）``, event_date``（Datastream の効力日）
        ``, prev, shares, chg``（``shares / prev − 1``）と、同じ SEDOL の後の株数の経路を見るための
        ``path``（全変化点の表。:func:`share_count_events` が使う）。

    Examples:
        >>> ch = load_share_changes(Path("data/turnover_org"))  # doctest: +SKIP
    """
    paths = sorted(turnover_dir.glob("[0-9][0-9][0-9][0-9][0-9][0-9].csv"))
    with ProcessPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(_read_shares, paths) if len(f)]
    s = pd.concat(frames, ignore_index=True)
    s["date"] = pd.to_datetime(s["market_date"])
    s = s.sort_values(["sedol", "date"]).drop_duplicates(["sedol", "date"])
    return change_points(s)


def change_points(s: pd.DataFrame) -> pd.DataFrame:
    """日次の株数（``sedol, date, unadj_num_shares, num_shares_event_date``）から変化点を取り出す。

    Args:
        s (pd.DataFrame): 日次の株数（``sedol``・``date`` で並んでいること）。

    Returns:
        pd.DataFrame: ``sedol, date, event_date, prev, shares, chg``（先頭行は含まない）。

    Examples:
        >>> s = pd.DataFrame({"sedol": ["A"] * 3,
        ...                   "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        ...                   "unadj_num_shares": [100.0, 100.0, 98.0],
        ...                   "num_shares_event_date": ["2019-12-31", "2019-12-31", "2020-01-03"]})
        >>> change_points(s)[["prev", "shares", "chg"]].round(2).values.tolist()
        [[100.0, 98.0, -0.02]]
    """
    s = s.sort_values(["sedol", "date"])
    prev = s.groupby("sedol")["unadj_num_shares"].shift()
    m = prev.notna() & (s["unadj_num_shares"] != prev)
    out = pd.DataFrame(
        {
            "sedol": s.loc[m, "sedol"].to_numpy(),
            "date": s.loc[m, "date"].to_numpy(),
            "event_date": pd.to_datetime(s.loc[m, "num_shares_event_date"]).to_numpy(),
            "prev": prev[m].to_numpy(),
            "shares": s.loc[m, "unadj_num_shares"].to_numpy(),
        }
    )
    out["chg"] = out["shares"] / out["prev"] - 1.0
    return out.reset_index(drop=True)


def _reverted(changes: pd.DataFrame, days: int) -> np.ndarray:
    """各変化点について、``days`` 暦日以内に株数が変化前の水準へ 75% 以上戻ったか。

    戻した側の変化点（最初に戻った点）にも印を付ける（四半期末の自己株信託の出し入れのような往復を両方落とす）。
    """
    flags = np.zeros(len(changes), dtype=bool)
    for _, g in changes.groupby("sedol", sort=False):
        idx = g.index.to_numpy()
        d = g["date"].to_numpy()
        sh = g["shares"].to_numpy()
        pv = g["prev"].to_numpy()
        for k in range(len(g)):
            later = (d > d[k]) & (d <= d[k] + np.timedelta64(days, "D"))
            if not later.any():
                continue
            jump = sh[k] - pv[k]
            back = sh[later] - pv[k]
            # 後の株数が変化前の水準 ± 変化幅の 25% に戻る（行き過ぎた場合は戻りとみなさない。
            # 小さな ESOP の増加の後の自社株買いを「戻り」と誤らないため）
            hit = np.abs(back) <= 0.25 * abs(jump)
            if hit.any():
                flags[idx[k]] = True
                flags[idx[np.flatnonzero(later)[np.argmax(hit)]]] = True
    return flags


def share_count_events(
    changes: pd.DataFrame,
    adjustments: pd.DataFrame,
    mapping: pd.DataFrame,
    issue_range: tuple[float, float] = ISSUE_RANGE,
    buyback_range: tuple[float, float] = BUYBACK_RANGE,
    adj_buffer_days: int = ADJ_BUFFER_DAYS,
    revert_days: int = REVERT_DAYS,
    episode_gap_days: int = EPISODE_GAP_DAYS,
) -> pd.DataFrame:
    """株数の変化点から、発行（QIP・優先割当など）と自社株買いのイベントを作る。

    手順:

    1. 変化率が ``issue_range`` の範囲の増加を ``issue``、``buyback_range`` の範囲の減少を ``buyback`` とする。
    2. 同じ BID の調整（分割・無償・ライツ）の日から ±``adj_buffer_days`` 暦日以内の変化は除く（調整で説明される）。
    3. ``revert_days`` 暦日以内に 75% 以上戻った変化は ``reverted = True``（データの誤り・自己株の出し入れ）。
       **将来の値を見る掃除** なので、結果は含めた版と除いた版の両方を見る。
    4. 同じ BID・同じ種類で ``episode_gap_days`` 以内に続く変化は 1 つのエピソードにまとめ、最初の日を残す
       （公開市場での自社株買いの小分けの消却など）。``chg`` はエピソード内の合計。

    Args:
        changes (pd.DataFrame): :func:`load_share_changes` の出力。
        adjustments (pd.DataFrame): :func:`load_adjustments` の出力。
        mapping (pd.DataFrame): :func:`build_market_panel.sedol_map` の出力。
        issue_range (tuple[float, float]): 発行とみなす増加率の範囲。
        buyback_range (tuple[float, float]): 自社株買いとみなす減少率（絶対値）の範囲。
        adj_buffer_days (int): 調整日からの除外幅（暦日）。
        revert_days (int): 戻りを確かめる期間（暦日）。
        episode_gap_days (int): エピソードにまとめる間隔（暦日）。

    Returns:
        pd.DataFrame: ``bid, sedol, date, event_date, kind``（``issue`` / ``buyback``）``, chg, n_steps, reverted``。

    Examples:
        >>> mapping = pd.DataFrame({"sedol": ["S"], "bid": ["B"], "first": [200001], "last": [203012]})
        >>> ch = pd.DataFrame({"sedol": ["S", "S"],
        ...                    "date": pd.to_datetime(["2020-01-10", "2021-06-01"]),
        ...                    "event_date": pd.to_datetime(["2020-01-10", "2021-06-01"]),
        ...                    "prev": [100.0, 98.0], "shares": [98.0, 108.0]})
        >>> ch["chg"] = ch["shares"] / ch["prev"] - 1
        >>> adj = pd.DataFrame(columns=["bid", "date", "kind"])
        >>> share_count_events(ch, adj, mapping)[["kind", "reverted"]].values.tolist()
        [['buyback', False], ['issue', False]]
    """
    ch = changes.reset_index(drop=True).copy()
    ch["reverted"] = _reverted(ch, revert_days)
    up = ch["chg"].between(*issue_range)
    dn = (-ch["chg"]).between(*buyback_range)
    ch = ch.loc[up | dn].copy()
    ch["kind"] = np.where(ch["chg"] > 0, "issue", "buyback")
    ch = attach_bid(ch, mapping, "date")
    if len(adjustments):
        adj = adjustments.loc[adjustments["kind"] != "none", ["bid", "date"]]
        near = np.zeros(len(ch), dtype=bool)
        by_bid = {b: g["date"].to_numpy() for b, g in adj.groupby("bid")}
        buf = np.timedelta64(adj_buffer_days, "D")
        for i, (b, d) in enumerate(zip(ch["bid"], ch["date"], strict=True)):
            ds = by_bid.get(b)
            if ds is not None:
                near[i] = bool((np.abs(ds - np.datetime64(d)) <= buf).any())
        ch = ch.loc[~near]
    ch = ch.sort_values(["bid", "kind", "date"]).reset_index(drop=True)
    gap = ch.groupby(["bid", "kind"])["date"].diff().dt.days
    ch["episode"] = (gap.isna() | (gap > episode_gap_days)).cumsum()
    agg = ch.groupby("episode").agg(
        bid=("bid", "first"),
        sedol=("sedol", "first"),
        date=("date", "first"),
        event_date=("event_date", "first"),
        kind=("kind", "first"),
        chg=("chg", lambda x: float(np.prod(1 + x) - 1)),
        n_steps=("chg", "size"),
        reverted=("reverted", "first"),
    )
    return agg.sort_values(["date", "bid"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 保有者割合
# ---------------------------------------------------------------------------
def shareholding_rows(data_root: Path, end: int = 209912) -> pd.DataFrame:
    """``build_shareholdings`` と同じ掃除（仮置き・古い行・BID の付け替え）をした保有者割合の行。

    Args:
        data_root (Path): ``data``。
        end (int): 最後のファイル月。

    Returns:
        pd.DataFrame: ``ym, bid, infocode, placeholder`` と割合の列、``promoter_pct``。

    Examples:
        >>> rows = shareholding_rows(Path("data"))  # doctest: +SKIP
    """
    ul = load_universe_long(data_root)
    mapping = sedol_map(ul)
    raw = load_files(data_root / "shareholdings", DATA_START, end)
    rows = map_to_bid(clean_rows(raw), mapping, ul[["yyyymm", "bid", "sedol"]])
    return resolve_placeholders(rows)


def stake_changes(rows: pd.DataFrame) -> pd.DataFrame:
    """連続するファイル月（同じ ``INFOCODE``・どちらも実際の値）の間の持分変化を作る。

    Args:
        rows (pd.DataFrame): :func:`shareholding_rows` の出力。

    Returns:
        pd.DataFrame: ``ym, bid, name`` と、``govt_held_pct`` / ``promoter_pct`` / ``cmpy_held_pct`` /
        ``emply_held_pct`` / ``strat_hold_pct`` の変化前（``prev_*``）・変化（``d_*``）。

    Examples:
        >>> rows = pd.DataFrame({"ym": [202001, 202002, 202004], "bid": "A", "name": "X",
        ...                      "infocode": 1, "placeholder": False,
        ...                      "govt_held_pct": [60.0, 55.0, 50.0], "promoter_pct": [60.0, 55.0, 50.0],
        ...                      "cmpy_held_pct": 0.0, "emply_held_pct": 0.0,
        ...                      "strat_hold_pct": [60.0, 55.0, 50.0]})
        >>> out = stake_changes(rows)
        >>> out["ym"].tolist(), out["d_govt_held_pct"].tolist()
        ([202002], [-5.0])
    """
    cols = [
        "govt_held_pct",
        "promoter_pct",
        "cmpy_held_pct",
        "emply_held_pct",
        "strat_hold_pct",
    ]
    r = rows.sort_values(["bid", "ym"]).reset_index(drop=True)
    g = r.groupby("bid")
    mi = pd.Series(month_index(r["ym"]), index=r.index)
    ok = (
        (mi - mi.groupby(r["bid"]).shift() == 1)
        & (r["infocode"] == g["infocode"].shift())
        & ~r["placeholder"].astype(bool)
        & ~g["placeholder"].shift().fillna(True).astype(bool)
        & r["strat_hold_pct"].notna()
        & g["strat_hold_pct"].shift().notna()
    )
    out = r.loc[ok, ["ym", "bid", "name"]].copy()
    for c in cols:
        out[f"prev_{c}"] = g[c].shift()[ok]
        out[f"d_{c}"] = (r[c] - g[c].shift())[ok]
    return out.reset_index(drop=True)


def stake_events(
    changes: pd.DataFrame,
    min_change: float = MIN_STAKE_CHANGE,
    psu_min_govt: float = PSU_MIN_GOVT,
    max_govt_change: float = MAX_GOVT_CHANGE_FOR_PROMOTER,
    min_strat_change: float = MIN_STRAT_CHANGE,
    lag_days: int = DISCLOSURE_LAG_DAYS,
) -> pd.DataFrame:
    """持分変化から、政府の売却（PSU）とプロモーターの増減のイベントを作る。

    - ``govt_sale``: 変化前の政府保有 ≥ ``psu_min_govt`` かつ Δ政府 ≤ −``min_change`` かつ Δ戦略保有 ≤ −``min_strat_change``。
    - ``promoter_cut`` / ``promoter_up``: |Δ政府| < ``max_govt_change`` かつ Δプロモーター ≤ −``min_change`` / ≥ ``min_change``、
      かつ Δ戦略保有が同じ向きに ``min_strat_change`` 以上（戦略保有の中の付け替え・分類の変更を除く）。

    Datastream の「政府」には海外の政府系ファンド（GIC など）も入るので、PSU は変化前の政府保有で絞る。

    Args:
        changes (pd.DataFrame): :func:`stake_changes` の出力。
        min_change (float): 最小の変化幅（%pt）。
        psu_min_govt (float): PSU とみなす変化前の政府保有（%）。
        max_govt_change (float): プロモーターの変化に許す政府の変化（%pt）。
        min_strat_change (float): 同じ向きに求める戦略保有の合計の変化（%pt）。0 なら求めない。
        lag_days (int): 開示の遅れ（暦日、:func:`public_date_from_file_month`）。

    Returns:
        pd.DataFrame: ``bid, name, ym, kind, delta, prev_level, d_strat, file_date, public_date``。

    Examples:
        >>> ch = pd.DataFrame({"ym": [202003, 202006], "bid": ["A", "B"], "name": ["X", "Y"],
        ...                    "prev_govt_held_pct": [70.0, 0.0], "d_govt_held_pct": [-5.0, 0.0],
        ...                    "prev_promoter_pct": [70.0, 50.0], "d_promoter_pct": [-5.0, 3.0],
        ...                    "d_strat_hold_pct": [-5.0, 3.0]})
        >>> stake_events(ch)[["bid", "kind", "delta"]].values.tolist()
        [['A', 'govt_sale', -5.0], ['B', 'promoter_up', 3.0]]
        >>> ch.loc[0, "d_strat_hold_pct"] = 0.0  # 政府 → 他の戦略保有者への付け替え
        >>> stake_events(ch)["kind"].tolist()
        ['promoter_up']
    """
    c = changes
    gs = c.loc[
        (c["prev_govt_held_pct"] >= psu_min_govt)
        & (c["d_govt_held_pct"] <= -min_change)
        & (c["d_strat_hold_pct"] <= -min_strat_change)
    ].assign(
        kind="govt_sale",
        delta=lambda x: x["d_govt_held_pct"],
        prev_level=lambda x: x["prev_govt_held_pct"],
    )
    pm = c.loc[c["d_govt_held_pct"].abs() < max_govt_change]
    pc = pm.loc[
        (pm["d_promoter_pct"] <= -min_change)
        & (pm["d_strat_hold_pct"] <= -min_strat_change)
    ].assign(
        kind="promoter_cut",
        delta=lambda x: x["d_promoter_pct"],
        prev_level=lambda x: x["prev_promoter_pct"],
    )
    pu = pm.loc[
        (pm["d_promoter_pct"] >= min_change)
        & (pm["d_strat_hold_pct"] >= min_strat_change)
    ].assign(
        kind="promoter_up",
        delta=lambda x: x["d_promoter_pct"],
        prev_level=lambda x: x["prev_promoter_pct"],
    )
    ev = pd.concat([gs, pc, pu], ignore_index=True)
    ev["d_strat"] = ev["d_strat_hold_pct"]
    ev["file_date"] = file_start_date(ev["ym"])
    ev["public_date"] = public_date_from_file_month(ev["ym"], lag_days)
    cols = [
        "bid",
        "name",
        "ym",
        "kind",
        "delta",
        "prev_level",
        "d_strat",
        "file_date",
        "public_date",
    ]
    return ev[cols].sort_values(["ym", "bid", "kind"]).reset_index(drop=True)


def link_share_change(
    stake: pd.DataFrame, shares: pd.DataFrame, min_issue: float = 0.02
) -> pd.DataFrame:
    """持分の減少が、同じ四半期の株数の増加（希薄化）を伴うかを付ける。

    ファイル月 :math:`f` の持分変化に対し、月 :math:`f-3` の初日〜月 :math:`f` の末に同じ BID の ``issue``
    （:func:`share_count_events`、``reverted`` を除く）があれば ``diluted = True``。
    「売り出し（株数不変）」と「QIP・優先割当による希薄化」を分けるのに使う。

    Args:
        stake (pd.DataFrame): :func:`stake_events` の出力。
        shares (pd.DataFrame): :func:`share_count_events` の出力。
        min_issue (float): 希薄化とみなす最小の増加率。

    Returns:
        pd.DataFrame: ``stake`` に ``diluted``（bool）を足したもの。

    Examples:
        >>> st = pd.DataFrame({"bid": ["A"], "ym": [202006],
        ...                    "file_date": pd.to_datetime(["2020-06-01"])})
        >>> sh = pd.DataFrame({"bid": ["A"], "date": pd.to_datetime(["2020-04-15"]),
        ...                    "kind": ["issue"], "chg": [0.05], "reverted": [False]})
        >>> link_share_change(st, sh)["diluted"].tolist()
        [True]
    """
    iss = shares.loc[
        (shares["kind"] == "issue") & ~shares["reverted"] & (shares["chg"] >= min_issue)
    ]
    by_bid = {b: g["date"].to_numpy() for b, g in iss.groupby("bid")}
    lo = stake["file_date"] - pd.offsets.MonthBegin(3)
    hi = stake["file_date"] + pd.offsets.MonthEnd(0)
    flags = []
    for b, a, z in zip(stake["bid"], lo, hi, strict=True):
        ds = by_bid.get(b)
        flags.append(
            bool(
                ds is not None
                and ((ds >= np.datetime64(a)) & (ds <= np.datetime64(z))).any()
            )
        )
    return stake.assign(diluted=flags)


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------
def build_all(data_root: Path) -> dict[str, pd.DataFrame]:
    """全イベント表を作る。

    Args:
        data_root (Path): ``data``。

    Returns:
        dict[str, pd.DataFrame]: ``adjustments`` / ``share_count`` / ``stake``（ファイル月末にユニバースの構成銘柄
        だったものだけ）/ ``holdings``（ファイル月 × BID の ``strat_hold_pct`` などの縦持ち）。

    Examples:
        >>> out = build_all(Path("data"))  # doctest: +SKIP
    """
    ul = load_universe_long(data_root)
    mapping = sedol_map(ul)
    adj = load_adjustments(data_root / "price", mapping)
    logger.info(
        "調整イベント %d 件: %s", len(adj), adj["kind"].value_counts().to_dict()
    )
    ch = load_share_changes(data_root / "turnover_org")
    sc = share_count_events(ch, adj, mapping)
    logger.info(
        "株数イベント %d 件: %s",
        len(sc),
        sc.groupby(["kind", "reverted"]).size().to_dict(),
    )
    rows = shareholding_rows(data_root)
    st = link_share_change(stake_events(stake_changes(rows)), sc)
    members = set(zip(ul["yyyymm"], ul["bid"], strict=True))
    st = st.loc[[(m, b) in members for m, b in zip(st["ym"], st["bid"], strict=True)]]
    st = st.reset_index(drop=True)
    logger.info("持分イベント %d 件: %s", len(st), st["kind"].value_counts().to_dict())
    mps = rows.loc[
        rows["strat_hold_pct"].notna(),
        ["ym", "bid", "strat_hold_pct", "govt_held_pct", "promoter_pct"],
    ].reset_index(drop=True)
    return {"adjustments": adj, "share_count": sc, "stake": st, "holdings": mps}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（``None`` ならコマンドライン）。

    Returns:
        argparse.Namespace: ``data_root``, ``dest``。

    Examples:
        >>> parse_args([]).dest.as_posix()
        'experiments/event_studies/events'
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """イベント表を CSV に書き出す（``holdings`` は大きいので書き出さない）。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    out = build_all(args.data_root)
    args.dest.mkdir(parents=True, exist_ok=True)
    names = {
        "adjustments": "capital_adjustments.csv",
        "share_count": "share_count_events.csv",
        "stake": "stake_change_events.csv",
    }
    for key, fname in names.items():
        df = out[key].copy()
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = df[c].dt.strftime("%Y-%m-%d")
        df.to_csv(args.dest / fname, index=False)
        logger.info("%s: %d 行", args.dest / fname, len(df))


if __name__ == "__main__":
    main()
