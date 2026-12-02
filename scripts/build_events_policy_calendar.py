"""インド固有の市場全体イベント（予算・RBI・総選挙・固有ショック・前払い税）の日付表と、その分析部品。

``experiments/event_studies/04_policy_calendar.ipynb`` で使う。日付表は
``experiments/event_studies/events/*.csv``（git 管理、出典列つき）に書き出す。

日付の規約（``alphaeval.event`` と同じ）:

- ``date`` は **情報が公開された日**（IST）。取引時間中（9:15〜15:30）の発表はその日、取引時間後の発表
  （夜の首相演説、米国時間のレポートなど）は ``after_hours = True`` とし、分析では翌営業日を 0 日目にする
  （``align_to_trading_day(..., strict=True)``）。
- 土日の特別取引日（予算 2015-02-28 土・2020-02-01 土・2025-02-01 土・2026-02-01 日）は日次パネルに無く、
  その値動きは翌月曜の終値ベースのリターンに入る（``align="next"`` で月曜を 0 日目にする）。

出典の確認（2026-12 調査）:

- 予算: indiabudget.gov.in の予算演説（2004 年暫定予算の演説は 2004-02-03 付。Wikipedia は 02-04 と記載
  → 公式演説の日付を採用）、Wikipedia "Union budget of India"。2024 年本予算は 2024-07-23（火）
  （Wikipedia は 07-22 と記載するが 07-22 は経済白書の日。STCG / LTCG の税率変更は 07-23 発効）。
  2026-02-01（日）は NSE / BSE が特別取引日（NSE circular CMTR72349）。
- RBI: 2013〜2016 は RBI の政策声明（年次 / 四半期レビュー / 期中レビュー / 隔月声明）、2016-10 以降は
  MPC 決定の日。2025-10-01（据え置き）、2025-12-05（25bp 利下げ）、2026-02-06・2026-04-08・2026-06-05（据え置き、
  5.25%）は RBI のプレスリリース・報道で確認。会合外の決定（2013-07-15 夜、2015-01-15、2015-03-04、2020-03-27、2020-05-22、
  2022-05-04）を含む。2012 年以前は利回りデータ（``data/macro``、2012-12〜）が無いので含めない。
- 総選挙: インド選挙管理委員会の開票日、出口調査は最終投票日の投票終了後（夕方）に解禁 → 翌営業日。

Examples:
    日付表を書き出す::

        uv run python scripts/build_events_policy_calendar.py
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger("build_events_policy_calendar")

DEFAULT_DEST = Path("experiments") / "event_studies" / "events"

# ---------------------------------------------------------------------------
# 日付表（出典つき）
# ---------------------------------------------------------------------------
SRC_BUDGET = (
    "indiabudget.gov.in budget speech archive; Wikipedia 'Union budget of India'"
)
SRC_BUDGET_2004I = "indiabudget.gov.in bs200405(I).pdf (speech dated 2004-02-03)"
SRC_BUDGET_2024F = (
    "PIB / Finance Act 2024 (tax rates effective 2024-07-23); Wikipedia lists 07-22"
)
SRC_BUDGET_2026 = "NSE circular CMTR72349 (special live session Sun 2026-02-01)"

#: (日付, 種類, 財務相, 出典)。種類は full（本予算）/ interim（選挙年の暫定予算）。
BUDGETS: list[tuple[str, str, str, str]] = [
    ("2003-02-28", "full", "Jaswant Singh", SRC_BUDGET),
    ("2004-02-03", "interim", "Jaswant Singh", SRC_BUDGET_2004I),
    ("2004-07-08", "full", "P. Chidambaram", SRC_BUDGET),
    ("2005-02-28", "full", "P. Chidambaram", SRC_BUDGET),
    ("2006-02-28", "full", "P. Chidambaram", SRC_BUDGET),
    ("2007-02-28", "full", "P. Chidambaram", SRC_BUDGET),
    ("2008-02-29", "full", "P. Chidambaram", SRC_BUDGET),
    ("2009-02-16", "interim", "Pranab Mukherjee", SRC_BUDGET),
    ("2009-07-06", "full", "Pranab Mukherjee", SRC_BUDGET),
    ("2010-02-26", "full", "Pranab Mukherjee", SRC_BUDGET),
    ("2011-02-28", "full", "Pranab Mukherjee", SRC_BUDGET),
    ("2012-03-16", "full", "Pranab Mukherjee", SRC_BUDGET),
    ("2013-02-28", "full", "P. Chidambaram", SRC_BUDGET),
    ("2014-02-17", "interim", "P. Chidambaram", SRC_BUDGET),
    ("2014-07-10", "full", "Arun Jaitley", SRC_BUDGET),
    ("2015-02-28", "full", "Arun Jaitley", SRC_BUDGET + " (Saturday session)"),
    ("2016-02-29", "full", "Arun Jaitley", SRC_BUDGET),
    ("2017-02-01", "full", "Arun Jaitley", SRC_BUDGET),
    (
        "2018-02-01",
        "full",
        "Arun Jaitley",
        SRC_BUDGET + " (LTCG on equity reintroduced)",
    ),
    ("2019-02-01", "interim", "Piyush Goyal", SRC_BUDGET),
    ("2019-07-05", "full", "Nirmala Sitharaman", SRC_BUDGET),
    ("2020-02-01", "full", "Nirmala Sitharaman", SRC_BUDGET + " (Saturday session)"),
    ("2021-02-01", "full", "Nirmala Sitharaman", SRC_BUDGET),
    ("2022-02-01", "full", "Nirmala Sitharaman", SRC_BUDGET),
    ("2023-02-01", "full", "Nirmala Sitharaman", SRC_BUDGET),
    ("2024-02-01", "interim", "Nirmala Sitharaman", SRC_BUDGET),
    ("2024-07-23", "full", "Nirmala Sitharaman", SRC_BUDGET_2024F),
    ("2025-02-01", "full", "Nirmala Sitharaman", SRC_BUDGET + " (Saturday session)"),
    ("2026-02-01", "full", "Nirmala Sitharaman", SRC_BUDGET_2026 + " (Sunday session)"),
]

SRC_RBI = "RBI monetary policy statement / press release"
SRC_RBI_MPC = "RBI MPC resolution (press release)"
SRC_RBI_WEB = "RBI press release (verified by web search 2026-12)"

#: (日付, 種類, 政策金利の変更 bp, 取引時間後か, 出典, メモ)。種類は scheduled / unscheduled。
#: 変更幅はレポ金利（2013-07-15 は MSF の引き上げ、2025-06-06 は CRR 100bp 引き下げも同時）。
RBI_POLICY: list[tuple[str, str, float, bool, str, str]] = [
    ("2013-01-29", "scheduled", -25, False, SRC_RBI, "Q3 review"),
    ("2013-03-19", "scheduled", -25, False, SRC_RBI, "mid-quarter review"),
    ("2013-05-03", "scheduled", -25, False, SRC_RBI, "annual policy 2013-14"),
    ("2013-06-17", "scheduled", 0, False, SRC_RBI, "mid-quarter review"),
    (
        "2013-07-15",
        "unscheduled",
        0,
        True,
        SRC_RBI,
        "MSF +200bp, evening (INR defence)",
    ),
    ("2013-07-30", "scheduled", 0, False, SRC_RBI, "Q1 review"),
    ("2013-09-20", "scheduled", 25, False, SRC_RBI, "Rajan first, mid-quarter"),
    ("2013-10-29", "scheduled", 25, False, SRC_RBI, "Q2 review"),
    ("2013-12-18", "scheduled", 0, False, SRC_RBI, "mid-quarter, surprise hold"),
    ("2014-01-28", "scheduled", 25, False, SRC_RBI, "Q3 review"),
    ("2014-04-01", "scheduled", 0, False, SRC_RBI, "first bi-monthly"),
    ("2014-06-03", "scheduled", 0, False, SRC_RBI, ""),
    ("2014-08-05", "scheduled", 0, False, SRC_RBI, ""),
    ("2014-09-30", "scheduled", 0, False, SRC_RBI, ""),
    ("2014-12-02", "scheduled", 0, False, SRC_RBI, ""),
    ("2015-01-15", "unscheduled", -25, False, SRC_RBI, "inter-meeting cut (midday)"),
    ("2015-02-03", "scheduled", 0, False, SRC_RBI, ""),
    ("2015-03-04", "unscheduled", -25, False, SRC_RBI, "inter-meeting cut (morning)"),
    ("2015-04-07", "scheduled", 0, False, SRC_RBI, ""),
    ("2015-06-02", "scheduled", -25, False, SRC_RBI, ""),
    ("2015-08-04", "scheduled", 0, False, SRC_RBI, ""),
    ("2015-09-29", "scheduled", -50, False, SRC_RBI, ""),
    ("2015-12-01", "scheduled", 0, False, SRC_RBI, ""),
    ("2016-02-02", "scheduled", 0, False, SRC_RBI, ""),
    ("2016-04-05", "scheduled", -25, False, SRC_RBI, ""),
    ("2016-06-07", "scheduled", 0, False, SRC_RBI, ""),
    ("2016-08-09", "scheduled", 0, False, SRC_RBI, "Rajan last"),
    ("2016-10-04", "scheduled", -25, False, SRC_RBI_MPC, "first MPC"),
    ("2016-12-07", "scheduled", 0, False, SRC_RBI_MPC, "post-demonetisation"),
    ("2017-02-08", "scheduled", 0, False, SRC_RBI_MPC, "stance to neutral"),
    ("2017-04-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2017-06-07", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2017-08-02", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2017-10-04", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2017-12-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2018-02-07", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2018-04-05", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2018-06-06", "scheduled", 25, False, SRC_RBI_MPC, ""),
    ("2018-08-01", "scheduled", 25, False, SRC_RBI_MPC, ""),
    ("2018-10-05", "scheduled", 0, False, SRC_RBI_MPC, "surprise hold"),
    ("2018-12-05", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2019-02-07", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2019-04-04", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2019-06-06", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2019-08-07", "scheduled", -35, False, SRC_RBI_MPC, ""),
    ("2019-10-04", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2019-12-05", "scheduled", 0, False, SRC_RBI_MPC, "surprise hold"),
    ("2020-02-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2020-03-27", "unscheduled", -75, False, SRC_RBI_MPC, "COVID off-cycle (10:00)"),
    ("2020-05-22", "unscheduled", -40, False, SRC_RBI_MPC, "COVID off-cycle (10:00)"),
    ("2020-08-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2020-10-09", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2020-12-04", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2021-02-05", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2021-04-07", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2021-06-04", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2021-08-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2021-10-08", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2021-12-08", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2022-02-10", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2022-04-08", "scheduled", 0, False, SRC_RBI_MPC, "SDF introduced"),
    ("2022-05-04", "unscheduled", 40, False, SRC_RBI_MPC, "off-cycle hike (14:00)"),
    ("2022-06-08", "scheduled", 50, False, SRC_RBI_MPC, ""),
    ("2022-08-05", "scheduled", 50, False, SRC_RBI_MPC, ""),
    ("2022-09-30", "scheduled", 50, False, SRC_RBI_MPC, ""),
    ("2022-12-07", "scheduled", 35, False, SRC_RBI_MPC, ""),
    ("2023-02-08", "scheduled", 25, False, SRC_RBI_MPC, ""),
    ("2023-04-06", "scheduled", 0, False, SRC_RBI_MPC, "surprise pause"),
    ("2023-06-08", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2023-08-10", "scheduled", 0, False, SRC_RBI_MPC, "I-CRR"),
    ("2023-10-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2023-12-08", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2024-02-08", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2024-04-05", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2024-06-07", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2024-08-08", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2024-10-09", "scheduled", 0, False, SRC_RBI_MPC, "stance to neutral"),
    ("2024-12-06", "scheduled", 0, False, SRC_RBI_MPC, "CRR -50bp"),
    ("2025-02-07", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2025-04-09", "scheduled", -25, False, SRC_RBI_MPC, ""),
    ("2025-06-06", "scheduled", -50, False, SRC_RBI_MPC, "CRR -100bp, surprise size"),
    ("2025-08-06", "scheduled", 0, False, SRC_RBI_MPC, ""),
    ("2025-10-01", "scheduled", 0, False, SRC_RBI_WEB, ""),
    ("2025-12-05", "scheduled", -25, False, SRC_RBI_WEB, ""),
    ("2026-02-06", "scheduled", 0, False, SRC_RBI_WEB, ""),
    ("2026-04-08", "scheduled", 0, False, SRC_RBI_WEB, ""),
    (
        "2026-06-05",
        "scheduled",
        0,
        False,
        SRC_RBI_WEB,
        "hold at 5.25%, meeting Jun 3-5",
    ),
]

SRC_ECI = "Election Commission of India (counting day); press reports"
SRC_EXIT = "exit polls released after last phase closes (evening) -> next trading day"

#: (日付, 種類, 取引時間後か, 出典, メモ)。種類は result / exit_poll。
ELECTIONS: list[tuple[str, str, bool, str, str]] = [
    ("2004-05-10", "exit_poll", True, SRC_EXIT, "last phase 2004-05-10"),
    (
        "2004-05-13",
        "result",
        False,
        SRC_ECI,
        "NDA loses; 2004-05-17 'Black Monday' circuit",
    ),
    ("2009-05-13", "exit_poll", True, SRC_EXIT, "last phase 2009-05-13"),
    ("2009-05-16", "result", False, SRC_ECI, "Saturday -> 2009-05-18 upper circuit"),
    ("2014-05-12", "exit_poll", True, SRC_EXIT, "last phase 2014-05-12"),
    ("2014-05-16", "result", False, SRC_ECI, "BJP majority"),
    ("2019-05-19", "exit_poll", True, SRC_EXIT, "Sunday, last phase 2019-05-19"),
    ("2019-05-23", "result", False, SRC_ECI, "NDA re-elected"),
    ("2024-06-01", "exit_poll", True, SRC_EXIT, "Saturday, last phase 2024-06-01"),
    (
        "2024-06-04",
        "result",
        False,
        SRC_ECI,
        "BJP short of majority (shock vs exit polls)",
    ),
]

#: インド固有のショック（ケーススタディ）。(名前, 開始日, 終了日, 取引時間後か, 出典, メモ)。
#: 終了日は窓の最終日（含む）。開始日の情報が取引時間後なら翌営業日から数える。
SHOCKS: list[tuple[str, str, str, bool, str, str]] = [
    (
        "black_monday_2004",
        "2004-05-14",
        "2004-05-17",
        False,
        "press reports (Left parties on disinvestment; circuit on 2004-05-17)",
        "post-election, PSU disinvestment fear",
    ),
    (
        "satyam_2009",
        "2009-01-07",
        "2009-01-09",
        False,
        "Satyam chairman letter to SEBI/BSE released intraday 2009-01-07",
        "accounting fraud, IT / governance",
    ),
    (
        "taper_tantrum_2013",
        "2013-05-22",
        "2013-08-28",
        True,
        "Bernanke testimony 2013-05-22 (US); USDINR peak 68.8 on 2013-08-28",
        "INR crisis, current-account deficit",
    ),
    (
        "demonetisation_2016",
        "2016-11-08",
        "2016-11-30",
        True,
        "PM address 2016-11-08 20:00 IST",
        "confounded with US election result 2016-11-09",
    ),
    (
        "gst_launch_2017",
        "2017-07-01",
        "2017-07-14",
        False,
        "GST rollout midnight 2017-06-30/07-01 (Saturday); long anticipated",
        "anticipated, low information",
    ),
    (
        "ilfs_nbfc_2018",
        "2018-09-21",
        "2018-10-19",
        False,
        "DHFL -42% intraday 2018-09-21 after debt sale by an MF; IL&FS defaults Sep 2018",
        "NBFC liquidity crisis",
    ),
    (
        "corp_tax_cut_2019",
        "2019-09-20",
        "2019-09-23",
        False,
        "FM press conference 2019-09-20 ~10:30 IST (base rate 30% -> 22%)",
        "high effective-tax-rate firms benefit",
    ),
    (
        "covid_crash_2020",
        "2020-02-20",
        "2020-03-23",
        False,
        "market peak-to-trough; national lockdown announced 2020-03-24 20:00",
        "global + India lockdown",
    ),
    (
        "yes_bank_2020",
        "2020-03-05",
        "2020-03-06",
        True,
        "RBI moratorium on Yes Bank 2020-03-05 evening",
        "private bank failure",
    ),
    (
        "lockdown_2020",
        "2020-03-24",
        "2020-03-27",
        True,
        "PM address 2020-03-24 20:00 IST",
        "national lockdown",
    ),
    (
        "adani_hindenburg_2023",
        "2023-01-24",
        "2023-02-02",
        True,
        "Hindenburg report published 2023-01-24 (US morning = IST evening)",
        "group governance shock; 2023-01-26 holiday",
    ),
    (
        "sebi_smallcap_froth_2024",
        "2024-03-11",
        "2024-03-13",
        False,
        "SEBI chair remarks on small/mid-cap froth 2024-03-11; MF stress-test disclosures due 2024-03-15",
        "domestic-MF small-cap flows",
    ),
    (
        "election_shock_2024",
        "2024-06-04",
        "2024-06-04",
        False,
        SRC_ECI,
        "BJP short of majority",
    ),
]


def budget_events() -> pd.DataFrame:
    """予算発表日の表。

    Returns:
        pd.DataFrame: ``date, kind, minister, weekday, after_hours, source``。予算演説は 11:00 IST（取引時間中）
        なので ``after_hours`` は常に False。土日の特別取引日は ``weekday`` で分かる。

    Examples:
        >>> b = budget_events()
        >>> b.loc[b["date"] == "2020-02-01", "weekday"].item()
        'Sat'
    """
    df = pd.DataFrame(BUDGETS, columns=["date", "kind", "minister", "source"])
    df["date"] = pd.to_datetime(df["date"])
    df["weekday"] = df["date"].dt.strftime("%a")
    df["after_hours"] = False
    return df[["date", "kind", "minister", "weekday", "after_hours", "source"]]


def rbi_events() -> pd.DataFrame:
    """RBI の金融政策の発表日の表（2013 年以降）。

    Returns:
        pd.DataFrame: ``date, kind, repo_change_bp, after_hours, regime, source, note``。``regime`` は
        ``governor``（2016-09 まで、総裁の決定）/ ``mpc``（2016-10 以降）。

    Examples:
        >>> r = rbi_events()
        >>> int((r["kind"] == "unscheduled").sum())
        6
    """
    df = pd.DataFrame(
        RBI_POLICY,
        columns=["date", "kind", "repo_change_bp", "after_hours", "source", "note"],
    )
    df["date"] = pd.to_datetime(df["date"])
    df["regime"] = np.where(df["date"] >= "2016-10-01", "mpc", "governor")
    return df[
        ["date", "kind", "repo_change_bp", "after_hours", "regime", "source", "note"]
    ]


def election_events() -> pd.DataFrame:
    """総選挙の開票日・出口調査日の表。

    Returns:
        pd.DataFrame: ``date, kind, after_hours, year, source, note``。

    Examples:
        >>> election_events().query("kind == 'result'")["year"].tolist()
        [2004, 2009, 2014, 2019, 2024]
    """
    df = pd.DataFrame(
        ELECTIONS, columns=["date", "kind", "after_hours", "source", "note"]
    )
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    return df[["date", "kind", "after_hours", "year", "source", "note"]]


def shock_events() -> pd.DataFrame:
    """インド固有のショックの表（ケーススタディ用）。

    Returns:
        pd.DataFrame: ``name, start, end, after_hours, source, note``。

    Examples:
        >>> s = shock_events()
        >>> bool((s["end"] >= s["start"]).all())
        True
    """
    df = pd.DataFrame(
        SHOCKS, columns=["name", "start", "end", "after_hours", "source", "note"]
    )
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


# ---------------------------------------------------------------------------
# 暦から作るイベント
# ---------------------------------------------------------------------------
def advance_tax_dates(
    trading_days: pd.DatetimeIndex,
    start: str | pd.Timestamp = "2003-01-01",
    end: str | pd.Timestamp | None = None,
    months: Sequence[int] = (3, 6, 9, 12),
    day: int = 15,
) -> pd.DataFrame:
    """前払い税（advance tax）の納期日を営業日に揃える。

    法人の前払い税は 6/15・9/15・12/15・3/15 の 4 回（各 15 / 45 / 75 / 100% 累計）。納税で銀行システムの
    流動性が RBI 口座へ吸い上げられ、コール・短期金利が上がりやすい。納期が休日なら翌営業日に納める
    ので、0 日目は ``day`` 日以上の最初の営業日にする。

    Args:
        trading_days (pd.DatetimeIndex): 営業日。
        start (str | pd.Timestamp): 期間の開始（含む）。
        end (str | pd.Timestamp | None): 期間の終了（含む）。None なら営業日の最後。
        months (Sequence[int]): 納期の月。
        day (int): 納期の日。

    Returns:
        pd.DataFrame: ``due, date, month``（``due`` は暦の納期、``date`` は 0 日目の営業日）。

    Examples:
        >>> td = pd.bdate_range("2021-06-01", "2021-06-30")
        >>> advance_tax_dates(td, "2021-01-01", "2021-12-31")["date"].dt.strftime("%m-%d").tolist()
        ['06-15']
        >>> td = pd.DatetimeIndex(["2019-09-13", "2019-09-16", "2019-09-17"])
        >>> advance_tax_dates(td, "2019-09-01", "2019-09-30")["date"].dt.strftime("%m-%d").tolist()
        ['09-16']
    """
    td = pd.DatetimeIndex(trading_days).sort_values().unique()
    end = td[-1] if end is None else pd.Timestamp(end)
    start = pd.Timestamp(start)
    rows = []
    for y in range(start.year, end.year + 1):
        for m in months:
            due = pd.Timestamp(year=y, month=m, day=day)
            if due < start or due > end:
                continue
            pos = td.searchsorted(due, side="left")
            if pos >= len(td):
                continue
            d0 = td[pos]
            # 同じ月の中で見つからない（データの抜け）ものは捨てる
            if d0.month != m or (d0 - due).days > 7:
                continue
            rows.append({"due": due, "date": d0, "month": m})
    return pd.DataFrame(rows, columns=["due", "date", "month"])


def last_trading_days(trading_days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """各月の最終営業日。

    Args:
        trading_days (pd.DatetimeIndex): 営業日。

    Returns:
        pd.DatetimeIndex: 月の最終営業日（最後の月は月末まで揃っていなくても含める）。

    Examples:
        >>> td = pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-28"])
        >>> last_trading_days(td).strftime("%m-%d").tolist()
        ['01-31', '02-28']
    """
    td = pd.DatetimeIndex(trading_days).sort_values().unique()
    s = pd.Series(td, index=td)
    return pd.DatetimeIndex(s.groupby(td.to_period("M")).max().to_numpy())


# ---------------------------------------------------------------------------
# 横断面のスプレッド（日次）
# ---------------------------------------------------------------------------
def quantile_spread_daily(
    char_m: pd.DataFrame,
    ret_d: pd.DataFrame,
    member_d: pd.DataFrame,
    q: int = 5,
    min_names: int = 20,
    against: Literal["bottom", "all"] = "bottom",
) -> pd.Series:
    """月末の特性値で分けた上位 − 下位分位の日次リターン（等ウェイト）。

    月末 :math:`t` の特性値 → 月 :math:`t+1` の各営業日（``alphaeval.event.monthly_to_daily`` と同じ割り当て）。
    分位はその月の構成銘柄（``member_d``）のうち特性値のある銘柄の中で決め、月内は固定する。

    Args:
        char_m (pd.DataFrame): 月末 × 銘柄の特性値（index は月末日付）。
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        member_d (pd.DataFrame): 営業日 × 銘柄の構成銘柄フラグ。
        q (int): 分位の数。
        min_names (int): 月に必要な最小の銘柄数（未満なら NaN）。
        against (Literal["bottom", "all"]): ``"bottom"`` は上位 − 下位分位（ロングショート）、``"all"`` は
            上位 − 特性値のある構成銘柄全体の等ウェイト（ロングオンリーの代理）。

    Returns:
        pd.Series: 日次の Q_top − Q_bottom（または Q_top − 全体、index = 営業日）。

    Examples:
        >>> days = pd.bdate_range("2020-02-03", periods=3)
        >>> ch = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=list("ABCD"),
        ...                   index=pd.to_datetime(["2020-01-31"]))
        >>> r = pd.DataFrame([[0.0, 0.0, 0.0, 0.01]] * 3, index=days, columns=list("ABCD"))
        >>> m = pd.DataFrame(True, index=days, columns=list("ABCD"))
        >>> quantile_spread_daily(ch, r, m, q=4, min_names=4).round(4).tolist()
        [0.01, 0.01, 0.01]
    """
    from alphaeval.event import monthly_to_daily

    days = ret_d.index
    ch = char_m.reindex(columns=ret_d.columns)
    ch_d = monthly_to_daily(ch, days).where(member_d.reindex_like(ret_d).fillna(False))
    rank = ch_d.rank(axis=1, pct=True)
    n = ch_d.notna().sum(axis=1)
    top = rank > 1 - 1 / q
    bot = rank <= 1 / q
    r = ret_d
    rt = r.where(top).mean(axis=1)
    if against == "all":
        rb = r.where(ch_d.notna()).mean(axis=1)
    else:
        rb = r.where(bot).mean(axis=1)
    out = (rt - rb).where(n >= min_names)
    out.name = "spread"
    return out


def group_spread_daily(
    flag_d: pd.DataFrame,
    ret_d: pd.DataFrame,
    member_d: pd.DataFrame,
    min_names: int = 5,
) -> pd.Series:
    """真偽値の銘柄群（例: PSU）の等ウェイト − それ以外の構成銘柄の等ウェイトの日次リターン。

    Args:
        flag_d (pd.DataFrame): 営業日 × 銘柄の真偽値（NaN は「分類なし」として両群から除く）。
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        member_d (pd.DataFrame): 営業日 × 銘柄の構成銘柄フラグ。
        min_names (int): 各群に必要な最小銘柄数。

    Returns:
        pd.Series: 日次の EW(flag) − EW(not flag)。

    Examples:
        >>> days = pd.bdate_range("2020-02-03", periods=2)
        >>> f = pd.DataFrame([[1.0, 0.0, np.nan]] * 2, index=days, columns=list("ABC"))
        >>> r = pd.DataFrame([[0.02, 0.01, 0.5]] * 2, index=days, columns=list("ABC"))
        >>> m = pd.DataFrame(True, index=days, columns=list("ABC"))
        >>> group_spread_daily(f, r, m, min_names=1).round(4).tolist()
        [0.01, 0.01]
    """
    mem = member_d.reindex_like(ret_d).fillna(False).astype(bool)
    f = flag_d.reindex_like(ret_d)
    yes = (f == 1) & mem & ret_d.notna()
    no = (f == 0) & mem & ret_d.notna()
    ry = ret_d.where(yes).mean(axis=1)
    rn = ret_d.where(no).mean(axis=1)
    ok = (yes.sum(axis=1) >= min_names) & (no.sum(axis=1) >= min_names)
    out = (ry - rn).where(ok)
    out.name = "spread"
    return out


def basket_return_daily(
    mask_d: pd.DataFrame,
    ret_d: pd.DataFrame,
    weight_d: pd.DataFrame | None = None,
    min_names: int = 3,
) -> pd.Series:
    """銘柄群の日次リターン（等ウェイトまたは ``weight_d`` 加重）。

    Args:
        mask_d (pd.DataFrame): 営業日 × 銘柄の真偽値（群に入るか）。
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        weight_d (pd.DataFrame | None): 加重（前月末の時価総額など）。None なら等ウェイト。
        min_names (int): 最小銘柄数。

    Returns:
        pd.Series: 日次リターン。

    Examples:
        >>> days = pd.bdate_range("2020-02-03", periods=1)
        >>> m = pd.DataFrame([[True, True, False]], index=days, columns=list("ABC"))
        >>> r = pd.DataFrame([[0.01, 0.03, 0.5]], index=days, columns=list("ABC"))
        >>> w = pd.DataFrame([[3.0, 1.0, 1.0]], index=days, columns=list("ABC"))
        >>> basket_return_daily(m, r, w, min_names=1).round(4).tolist()
        [0.015]
    """
    ok = mask_d.reindex_like(ret_d).fillna(False).astype(bool) & ret_d.notna()
    if weight_d is None:
        w = ok.astype(float)
    else:
        w = weight_d.reindex_like(ret_d).where(ok).fillna(0.0)
    num = (ret_d.fillna(0.0) * w).sum(axis=1)
    den = w.sum(axis=1)
    out = (num / den.replace(0.0, np.nan)).where(ok.sum(axis=1) >= min_names)
    out.name = "basket"
    return out


# ---------------------------------------------------------------------------
# ケーススタディ: 窓リターンの過去分布での位置
# ---------------------------------------------------------------------------
def window_percentile(
    series: pd.Series,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    strict: bool = False,
    exclude: bool = True,
) -> dict[str, float]:
    """``[start, end]`` の累積（単純和）リターンを、同じ長さの全ローリング窓の分布の中に置く。

    ケーススタディは 1 回きりなので t 値は作れない。代わりに「同じ長さの窓として過去にどれだけ珍しいか」を
    経験分位と z 値で示す。帰無分布はイベント窓と重なる窓を除く（``exclude``）。

    Args:
        series (pd.Series): 日次リターン（NaN の日は営業日とみなさない）。
        start (str | pd.Timestamp): 窓の開始日（情報の公開日）。
        end (str | pd.Timestamp): 窓の最終日（含む）。0 日目より前になる（土日や取引時間後の発表で
            ``end = start``）ときは 0 日目だけの窓にする。
        strict (bool): ``start`` が取引時間後の情報なら True（翌営業日から数える）。
        exclude (bool): 帰無分布からイベント窓と重なる窓を除くか。

    Returns:
        dict[str, float]: ``value``（窓の累積）、``n_days``、``z``（帰無分布の平均・標準偏差で標準化）、
        ``pct``（帰無分布で ``value`` 以下の割合）、``p_two``（両側の経験 p 値）、``day0`` / ``dayN``（実際の
        窓の両端、Timestamp）。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=300)
        >>> s = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300), index=idx)
        >>> s.iloc[150:153] = -0.05
        >>> res = window_percentile(s, idx[150], idx[152])
        >>> res["n_days"], bool(res["pct"] < 0.01)
        (3, True)
        >>> sat = pd.Timestamp("2020-01-04")  # 土曜の発表 → 月曜の 1 日窓
        >>> r2 = window_percentile(s, sat, sat)
        >>> r2["n_days"], r2["day0"].strftime("%Y-%m-%d")
        (1, '2020-01-06')
        >>> np.isnan(window_percentile(s, "2019-06-03", "2019-06-05")["value"])  # 系列の開始前
        True
    """
    s = series.dropna().astype(float)
    td = pd.DatetimeIndex(s.index)
    start = pd.Timestamp(start)
    i0 = td.searchsorted(start, side="right" if strict else "left")
    i1 = td.searchsorted(pd.Timestamp(end), side="right") - 1
    nan_out = {
        "value": np.nan,
        "n_days": 0,
        "z": np.nan,
        "pct": np.nan,
        "p_two": np.nan,
        "day0": pd.NaT,
        "dayN": pd.NaT,
    }
    # 系列の範囲外（開始前・終了後）のイベントは扱わない（最初・最後の日に寄せない）
    if (
        i0 >= len(td)
        or start < td[0]
        or pd.Timestamp(end) > td[-1] + pd.Timedelta(days=7)
    ):
        return nan_out
    # 0 日目が end より後に寄った（土日・取引時間後の発表で end = 発表日）ときは 0 日目だけの窓にする
    i1 = max(i1, i0)
    n = i1 - i0 + 1
    cs = np.concatenate([[0.0], np.cumsum(s.to_numpy())])
    value = cs[i1 + 1] - cs[i0]
    starts = np.arange(0, len(td) - n + 1)
    roll = cs[starts + n] - cs[starts]
    if exclude:
        keep = (starts + n - 1 < i0) | (starts > i1)
        roll = roll[keep]
    mu, sd = roll.mean(), roll.std(ddof=1)
    pct = float((roll <= value).mean())
    dev = np.abs(roll - np.median(roll))
    p_two = float((1 + (dev >= abs(value - np.median(roll))).sum()) / (len(roll) + 1))
    return {
        "value": float(value),
        "n_days": int(n),
        "z": float((value - mu) / sd) if sd > 0 else np.nan,
        "pct": pct,
        "p_two": p_two,
        "day0": td[i0],
        "dayN": td[i1],
    }


def in_series_range(
    dates: pd.DatetimeIndex | Sequence, series: pd.Series
) -> pd.DatetimeIndex:
    """系列の値がある期間（最初と最後の非 NaN の日の間）に入る日付だけを残す。

    ``alphaeval.event.market_event_test`` は系列の開始前の日付を ``align="next"`` で系列の最初の日に
    寄せてしまう（例: 2008 年に始まる系列に 2003 年の予算日を渡すと 2008 年の初日の値が入る）ので、
    渡す前にこれで落とす。

    Args:
        dates (pd.DatetimeIndex | Sequence): イベント日。
        series (pd.Series): 日次系列。

    Returns:
        pd.DatetimeIndex: 範囲内の日付。

    Examples:
        >>> s = pd.Series([np.nan, 1.0, 2.0], index=pd.bdate_range("2020-01-01", periods=3))
        >>> in_series_range(pd.to_datetime(["2019-12-01", "2020-01-02"]), s).strftime("%m-%d").tolist()
        ['01-02']
    """
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    v = series.dropna()
    if v.empty:
        return d[:0]
    return d[(d >= v.index[0]) & (d <= v.index[-1])]


def events_with_data(
    dates: pd.DatetimeIndex | Sequence,
    series: pd.Series,
    trading_days: pd.DatetimeIndex,
) -> pd.DatetimeIndex:
    """イベント日を営業日（``date`` 以上の最初の営業日）に揃え、系列の値がある 0 日目だけを残す。

    ``alphaeval.event.market_event_test`` は系列の NaN の日を営業日とみなさないので、系列が欠けている日の
    イベントは次の値のある日に寄ってしまう（系列の開始前のイベントは系列の最初の日に寄る）。これを防ぐため、
    パネル全体の営業日で 0 日目を決めてから、その日に値の無いイベントを落とす。取引時間後の発表は
    呼ぶ前に翌営業日へ寄せておくこと。

    Args:
        dates (pd.DatetimeIndex | Sequence): イベント日。
        series (pd.Series): 日次系列。
        trading_days (pd.DatetimeIndex): パネルの営業日。

    Returns:
        pd.DatetimeIndex: 値のある 0 日目（重複なし、昇順）。

    Examples:
        >>> td = pd.bdate_range("2020-01-01", periods=4)
        >>> s = pd.Series([1.0, np.nan, 2.0, 3.0], index=td)
        >>> d = pd.to_datetime(["2019-12-01", "2020-01-02", "2020-01-04"])
        >>> events_with_data(d, s, td).strftime("%m-%d").tolist()
        ['01-06']
    """
    td = pd.DatetimeIndex(trading_days).sort_values().unique()
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    first = series.first_valid_index()
    if first is not None:
        d = d[d >= first]  # 系列の開始前のイベントは落とす
    pos = td.searchsorted(d, side="left")
    d0 = td[pos[pos < len(td)]]
    keep = series.reindex(d0).notna().to_numpy()
    return pd.DatetimeIndex(d0[keep]).unique().sort_values()


def trading_day_of_month(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """各営業日の「月の何営業日目か」と「月末まで何営業日か」。

    月替わり（SIP 資金）の効果を制御するための固定効果に使う。

    Args:
        trading_days (pd.DatetimeIndex): 営業日。

    Returns:
        pd.DataFrame: index = 営業日、``tdm``（1 始まり）、``to_end``（月末の最終営業日 = 0）。

    Examples:
        >>> td = pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-04"])
        >>> trading_day_of_month(td).values.tolist()
        [[1, 1], [2, 0], [1, 1], [2, 0]]
    """
    td = pd.DatetimeIndex(trading_days).sort_values().unique()
    per = td.to_period("M")
    s = pd.Series(1, index=td)
    tdm = s.groupby(per).cumsum()
    to_end = s.groupby(per).transform("size") - tdm
    return pd.DataFrame({"tdm": tdm.to_numpy(), "to_end": to_end.to_numpy()}, index=td)


def month_end_winner_spread(
    ret_d: pd.DataFrame,
    member_d: pd.DataFrame,
    lookback_end: int = 3,
    q: int = 5,
    min_names: int = 20,
) -> pd.DataFrame:
    """月内の勝ち組 − 負け組の日次リターン（月末のお化粧買いの検証用）。

    各月について、月初から「月末の ``lookback_end`` 営業日前」までの累積リターン（その時点で分かる）で
    構成銘柄を分位に分け、上位 − 下位（等ウェイト）の日次リターンを、月末の ``lookback_end − 1`` 営業日前
    から翌月の ``lookback_end`` 営業日目まで記録する。順位はそれ以降の日のリターンを使わない。

    Args:
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        member_d (pd.DataFrame): 営業日 × 銘柄の構成銘柄フラグ（順位付けの日の構成で判定）。
        lookback_end (int): 順位付けの基準日を月末の何営業日前にするか（1 以上）。
        q (int): 分位の数。
        min_names (int): 最小銘柄数。

    Returns:
        pd.DataFrame: ``date, month_end, rel, spread``（``rel`` は月の最終営業日からの相対営業日、
        −(lookback_end−1)〜+lookback_end）。

    Examples:
        >>> days = pd.bdate_range("2020-01-01", "2020-02-14")
        >>> r = pd.DataFrame(0.0, index=days, columns=list("ABCDE"))
        >>> r.loc[:"2020-01-20", "E"] = 0.01
        >>> r.loc["2020-01-29":"2020-01-31", "E"] = 0.02
        >>> m = pd.DataFrame(True, index=days, columns=list("ABCDE"))
        >>> out = month_end_winner_spread(r, m, lookback_end=3, q=5, min_names=5)
        >>> out.query("month_end == '2020-01-31'").set_index("rel")["spread"].round(3).to_dict()
        {-2: 0.02, -1: 0.02, 0: 0.02, 1: 0.0, 2: 0.0, 3: 0.0}
    """
    if lookback_end < 1:
        raise ValueError("lookback_end must be >= 1")
    td = ret_d.index
    pos_end = np.flatnonzero(
        np.r_[td[1:].to_period("M") != td[:-1].to_period("M"), True]
    )
    starts = np.r_[0, pos_end[:-1] + 1]
    r = ret_d.to_numpy(dtype=float)
    mem = member_d.reindex_like(ret_d).fillna(False).to_numpy(dtype=bool)
    rows = []
    for s0, e in zip(starts, pos_end, strict=True):
        k = e - lookback_end  # 順位付けの日（この日の終値まで）
        if k < s0 or e + lookback_end >= len(td):
            continue
        cum = np.nansum(r[s0 : k + 1], axis=0)
        okc = mem[k] & np.isfinite(r[s0 : k + 1]).any(axis=0)
        if okc.sum() < min_names:
            continue
        rk = pd.Series(cum[okc]).rank(pct=True, method="first").to_numpy()
        idx = np.flatnonzero(okc)
        top = idx[rk > 1 - 1 / q]
        bot = idx[rk <= 1 / q]
        for j in range(k + 1, e + lookback_end + 1):
            sp = np.nanmean(r[j, top]) - np.nanmean(r[j, bot])
            rows.append({"date": td[j], "month_end": td[e], "rel": j - e, "spread": sp})
    return pd.DataFrame(rows, columns=["date", "month_end", "rel", "spread"])


# ---------------------------------------------------------------------------
# RBI: 利回りのサプライズ
# ---------------------------------------------------------------------------
def yield_change_on(
    yields: pd.DataFrame,
    dates: pd.DatetimeIndex | Sequence,
    trading_days: pd.DatetimeIndex | None = None,
    strict: Sequence[bool] | None = None,
) -> pd.DataFrame:
    """イベント日の利回りの日次変化（bp）。

    前営業日の終値から 0 日目の終値への変化。``trading_days`` を与えると、その営業日に揃えた上で
    前営業日を決める（利回り系列は値の変わらない祝日の行を含むことがあるので、インドの営業日で揃える）。

    Args:
        yields (pd.DataFrame): 日付 × 系列の利回り（%）。
        dates (pd.DatetimeIndex | Sequence): イベント日。
        trading_days (pd.DatetimeIndex | None): 営業日。None なら ``yields`` の値のある日。
        strict (Sequence[bool] | None): イベントごとに取引時間後か（True なら翌営業日を 0 日目にする）。

    Returns:
        pd.DataFrame: index = イベント日、列 = 系列、値 = 変化（bp）。``day0`` 列に 0 日目。

    Examples:
        >>> idx = pd.bdate_range("2020-01-01", periods=4)
        >>> y = pd.DataFrame({"y2": [5.0, 5.0, 5.1, 5.1]}, index=idx)
        >>> yield_change_on(y, [idx[2]])["y2"].round(1).tolist()
        [10.0]
    """
    td = (
        pd.DatetimeIndex(trading_days)
        if trading_days is not None
        else pd.DatetimeIndex(yields.dropna(how="all").index)
    )
    td = td.sort_values().unique()
    lv = yields.reindex(td).ffill()
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    st = np.zeros(len(d), dtype=bool) if strict is None else np.asarray(strict, bool)
    pos = np.where(
        st, td.searchsorted(d, side="right"), td.searchsorted(d, side="left")
    )
    rows = []
    for p in pos:
        if p <= 0 or p >= len(td):
            rows.append(pd.Series(np.nan, index=yields.columns))
            continue
        rows.append((lv.iloc[p] - lv.iloc[p - 1]) * 100.0)
    out = pd.DataFrame(rows, index=d)
    out["day0"] = [td[p] if 0 < p < len(td) else pd.NaT for p in pos]
    return out


# ---------------------------------------------------------------------------
# 頑健性の部品: 執行コストの代理、スタイル・セクターを除いた横断面リターン
# ---------------------------------------------------------------------------
def daily_quote_stats(
    price_dir: Path,
    start: str = "200801",
    exch_code: int = 132,
    max_rel: float = 0.2,
) -> pd.DataFrame:
    """``data/price`` の生データから、日次の執行コストの代理（銘柄の中央値）を作る。

    - ``qspread``: 終値時点の相対クオート・スプレッド (ask − bid) / mid。
    - ``close_vwap``: |終値 / VWAP − 1|（終値で執行したときの、その日の平均約定値からのずれ）。

    いずれも未調整の値から作り、出来高ゼロの行・負や ``max_rel`` を超える値は外れ値として捨てる。
    ユニバース外の銘柄も含む（取引所全体の流動性の代理）。

    Args:
        price_dir (Path): ``data/price``（``YYYYMM.csv``）。
        start (str): 読み始める月（``YYYYMM``、含む）。
        exch_code (int): 取引所コード（132 = NSE、14 = BSE）。
        max_rel (float): 捨てる相対値の上限。

    Returns:
        pd.DataFrame: index = 日付、列 ``qspread`` / ``close_vwap`` / ``n``（銘柄数）。

    Examples:
        >>> q = daily_quote_stats(Path("data/price"), start="202001")  # doctest: +SKIP
        >>> q.columns.tolist()  # doctest: +SKIP
        ['qspread', 'close_vwap', 'n']
    """
    cols = [
        "sedol",
        "market_date",
        "exch_int_code",
        "unadj_close",
        "unadj_bid",
        "unadj_ask",
        "unadj_vwap",
        "unadj_volume",
    ]
    parts = []
    for f in sorted(Path(price_dir).glob("[0-9]" * 6 + ".csv")):
        if f.stem < start:
            continue
        d = pd.read_csv(f, usecols=cols)
        d = d[(d["exch_int_code"] == exch_code) & (d["unadj_volume"] > 0)]
        parts.append(quote_stats_frame(d, max_rel))
    out = pd.concat(parts).sort_index()
    out.index = pd.to_datetime(out.index)
    return out


def quote_stats_frame(d: pd.DataFrame, max_rel: float = 0.2) -> pd.DataFrame:
    """1 か月分の生データ（行 = 銘柄 × 日）から日次の中央値スプレッドと終値 − VWAP のずれを作る。

    Args:
        d (pd.DataFrame): ``market_date, sedol, unadj_close, unadj_bid, unadj_ask, unadj_vwap`` を含む表。
        max_rel (float): 捨てる相対値の上限。

    Returns:
        pd.DataFrame: index = ``market_date``、列 ``qspread`` / ``close_vwap`` / ``n``。

    Examples:
        >>> d = pd.DataFrame({"market_date": ["2020-01-02"] * 2, "sedol": ["A", "B"],
        ...                   "unadj_close": [100.0, 50.0], "unadj_bid": [99.9, 49.0],
        ...                   "unadj_ask": [100.1, 51.0], "unadj_vwap": [101.0, 50.0]})
        >>> quote_stats_frame(d).round(4).values.tolist()
        [[0.021, 0.005, 2.0]]
    """
    mid = (d["unadj_bid"] + d["unadj_ask"]) / 2
    qs = (d["unadj_ask"] - d["unadj_bid"]) / mid
    qs = qs.where((qs > 0) & (qs <= max_rel))
    cv = (d["unadj_close"] / d["unadj_vwap"] - 1).abs()
    cv = cv.where(cv <= max_rel)
    g = pd.DataFrame({"market_date": d["market_date"], "qspread": qs, "close_vwap": cv})
    out = g.groupby("market_date").agg(
        qspread=("qspread", "median"),
        close_vwap=("close_vwap", "median"),
        n=("qspread", "size"),
    )
    out["n"] = out["n"].astype(float)
    return out


def rel_to_trailing_median(s: pd.Series, n: int = 20) -> pd.Series:
    """直前 ``n`` 日の中央値に対する比 − 1（当日は含まない）。

    Args:
        s (pd.Series): 日次の系列。
        n (int): 窓の長さ。

    Returns:
        pd.Series: ``s / median(s[t-n:t-1]) − 1``。

    Examples:
        >>> s = pd.Series([1.0, 1.0, 1.0, 2.0])
        >>> rel_to_trailing_median(s, 3).tolist()[-1]
        1.0
    """
    return s / s.rolling(n).median().shift(1) - 1


def xs_pure_spread(
    ret_d: pd.DataFrame,
    member_d: pd.DataFrame,
    controls: dict[str, pd.DataFrame],
    sector_d: pd.DataFrame,
    target_d: pd.DataFrame,
    kind: Literal["flag", "quintile", "quintile_top"] = "flag",
    min_names: int = 80,
    min_sector: int = 3,
) -> pd.Series:
    """スタイル（z 化した連続値）とセクター・ダミーを同時に入れた日次の横断面回帰で、対象の「純粋な」リターンを出す。

    各営業日に、構成銘柄の日次リターンを ``[1, z(controls), sector dummies, target]`` に回帰する
    （Fama–MacBeth の 1 段目）。``kind`` は

    - ``"flag"``: ``target_d`` を 0/1 のダミー（中心化）として入れ、その係数（= スタイル・セクター一定での
      フラグ群 − その他）を返す。
    - ``"quintile"``: ``target_d`` の上位・下位五分位のダミーを入れ、係数の差（Q5 − Q1）を返す。
    - ``"quintile_top"``: 同じ回帰の Q5 の係数（ロングオンリー代理: Q5 − 中位）を返す。

    特性値は前月末の値を日次に割り当てたもの（``monthly_to_daily``）を渡すこと（先読みしない）。

    Args:
        ret_d (pd.DataFrame): 営業日 × 銘柄の日次リターン。
        member_d (pd.DataFrame): 営業日 × 銘柄の構成銘柄フラグ。
        controls (dict[str, pd.DataFrame]): 統制するスタイルの日次エクスポージャー（各日に z 化する）。
        sector_d (pd.DataFrame): 営業日 × 銘柄の GICS 上 2 桁。
        target_d (pd.DataFrame): 営業日 × 銘柄の対象（フラグか特性値）。
        kind (Literal["flag", "quintile", "quintile_top"]): 対象の入れ方。
        min_names (int): 回帰に必要な最小銘柄数。
        min_sector (int): セクター・ダミーを入れる最小銘柄数。

    Returns:
        pd.Series: 日次の係数（小数リターン）。

    Examples:
        >>> days = pd.bdate_range("2020-01-01", periods=2)
        >>> cols = [f"s{i}" for i in range(10)]
        >>> f = pd.DataFrame([[1.0] * 5 + [0.0] * 5] * 2, index=days, columns=cols)
        >>> r = f * 0.01
        >>> m = pd.DataFrame(True, index=days, columns=cols)
        >>> c = {"x": pd.DataFrame([list(range(10))] * 2, index=days, columns=cols, dtype=float)}
        >>> sec = pd.DataFrame(10.0, index=days, columns=cols)
        >>> xs_pure_spread(r, m, c, sec, f, min_names=5).round(4).tolist()
        [0.01, 0.01]
    """
    cols = ret_d.columns
    R = ret_d.to_numpy(dtype=float)
    M = member_d.reindex_like(ret_d).fillna(False).to_numpy(dtype=bool)
    C = (
        np.stack(
            [controls[k].reindex_like(ret_d).to_numpy(dtype=float) for k in controls],
            axis=2,
        )
        if controls
        else np.zeros((len(ret_d), len(cols), 0))
    )
    SC = sector_d.reindex_like(ret_d).to_numpy(dtype=float)
    T = target_d.reindex_like(ret_d).to_numpy(dtype=float)
    out = np.full(len(ret_d), np.nan)
    for t in range(len(ret_d)):
        y = R[t]
        ok = (
            M[t]
            & np.isfinite(y)
            & np.isfinite(C[t]).all(axis=1)
            & np.isfinite(SC[t])
            & np.isfinite(T[t])
        )
        if ok.sum() < min_names:
            continue
        xs = [np.ones(ok.sum())]
        for j in range(C.shape[2]):
            v = C[t][ok, j]
            sd = v.std()
            xs.append((v - v.mean()) / sd if sd > 0 else v * 0.0)
        sc = SC[t][ok]
        for k, s_ in enumerate(np.unique(sc)):
            dm = (sc == s_).astype(float)
            if k > 0 and dm.sum() >= min_sector:
                xs.append(dm - dm.mean())
        tv = T[t][ok]
        if kind == "flag":
            if tv.sum() < 5 or (1 - tv).sum() < 5:
                continue
            xs.append(tv - tv.mean())
        else:
            rk = pd.Series(tv).rank(pct=True).to_numpy()
            q5, q1 = (rk > 0.8).astype(float), (rk <= 0.2).astype(float)
            xs += [q5 - q5.mean(), q1 - q1.mean()]
        X = np.column_stack(xs)
        b = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        if kind == "flag":
            out[t] = b[-1]
        elif kind == "quintile":
            out[t] = b[-2] - b[-1]
        else:
            out[t] = b[-2]
    return pd.Series(out, index=ret_d.index, name="pure")


# ---------------------------------------------------------------------------
# 書き出し
# ---------------------------------------------------------------------------
def write_event_csvs(dest: Path = DEFAULT_DEST) -> dict[str, Path]:
    """日付表を CSV に書き出す。

    Args:
        dest (Path): 出力ディレクトリ。

    Returns:
        dict[str, Path]: 表の名前 → パス。

    Examples:
        >>> paths = write_event_csvs(Path("/tmp/ev"))  # doctest: +SKIP
    """
    dest.mkdir(parents=True, exist_ok=True)
    tables = {
        "union_budget": budget_events(),
        "rbi_policy": rbi_events(),
        "general_election": election_events(),
        "india_shocks": shock_events(),
    }
    out = {}
    for name, df in tables.items():
        p = dest / f"{name}.csv"
        df2 = df.copy()
        for c in df2.columns:
            if pd.api.types.is_datetime64_any_dtype(df2[c]):
                df2[c] = df2[c].dt.strftime("%Y-%m-%d")
        df2.to_csv(p, index=False)
        out[name] = p
        logger.info("wrote %s (%d rows)", p, len(df2))
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数（None なら ``sys.argv``）。

    Returns:
        argparse.Namespace: ``dest``。
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """日付表を書き出す。

    Args:
        argv (Sequence[str] | None): 引数。
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    write_event_csvs(args.dest)


if __name__ == "__main__":
    main()
