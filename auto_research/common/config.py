"""auto_research の共通設定（期間・封印・コスト・税率・制約・パス）。

すべてのトライはこのモジュールの値を使う。値を変えるときは ``auto_research/README.md`` の
「評価の規約」も直すこと。

- 開発期間: スコア月 ``EVAL_START``〜``DEV_END``（2009-01〜2021-12）。ポートフォリオは
  ``BUILD_START``（2008-01）から組み、最初の 12 か月は税台帳の初期化の偏りを除くために評価しない。
- 封印期間: スコア月 ``HOLDOUT_START``〜``HOLDOUT_END``（2022-01〜2026-06）。環境変数
  ``AUTO_RESEARCH_UNSEAL=1`` のときだけデータを読み込める（:func:`unsealed`）。最終候補の評価にだけ使う。

Examples:
    >>> from auto_research.common import config
    >>> config.last_score_month() == config.DEV_END or config.unsealed()
    True
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from alphaeval.tax.schedule import (
    TaxSchedule,
    constant_tax_schedule,
    india_tax_schedule,
)

#: プロジェクトのルート
ROOT: Path = Path(__file__).resolve().parents[2]
#: 評価用インプット（univ / bm / risk_models / alpha）
INPUT_DIR: Path = ROOT / "input" / "msci_india_imi"
#: 生データ
DATA_DIR: Path = ROOT / "data"
#: auto_research のルート
AR_DIR: Path = ROOT / "auto_research"
#: 特徴量などのキャッシュ（git 管理外）
CACHE_DIR: Path = AR_DIR / "cache"
#: トライごとの主要指標の一覧
RESULTS_CSV: Path = AR_DIR / "results.csv"

#: ポートフォリオを組み始めるスコア月（税台帳のバーンイン開始）
BUILD_START: pd.Timestamp = pd.Timestamp("2008-01-31")
#: 評価を始めるスコア月（バーンイン 12 か月の後）
EVAL_START: pd.Timestamp = pd.Timestamp("2009-01-31")
#: 開発期間の最終スコア月
DEV_END: pd.Timestamp = pd.Timestamp("2021-12-31")
#: 封印期間の最初のスコア月
HOLDOUT_START: pd.Timestamp = pd.Timestamp("2022-01-31")
#: 封印期間の最終スコア月（翌月 2026-07 のリターンまである）
HOLDOUT_END: pd.Timestamp = pd.Timestamp("2026-06-30")
#: 開発期間のサブ期間（スコア月、両端を含む）
SUB_PERIODS: dict[str, tuple[str, str]] = {
    "2009_13": ("2009-01-31", "2013-12-31"),
    "2014_17": ("2014-01-31", "2017-12-31"),
    "2018_21": ("2018-01-31", "2021-12-31"),
}

#: 売買コスト（約定金額比。手数料 + STT + スプレッド）
COST_BUY: float = 0.0015
COST_SELL: float = 0.0025
#: 1 銘柄の上限（リバランス後のウェイト）
MAX_WEIGHT: float = 0.05
#: 保有銘柄数の下限
MIN_HOLDINGS: int = 30
#: インパクトの試算に使う運用資産（USD、全期間一定）
AUM_USD: float = 250e6
#: 平方根則のインパクト係数 Y（インパクト率 = Y·σ_日次·√(売買額 / ADV)）
IMPACT_Y: float = 1.0
#: インパクト率の上限（データの欠損・極端な値への備え）
IMPACT_CAP: float = 0.10
#: ADV・日次ボラを測る営業日数
LIQ_WINDOW: int = 60

#: 現行の実効税率（FPI 信託区分、2024-07-23 以降）
STCG_NOW: float = 0.2392
LTCG_NOW: float = 0.1495
#: Newey–West のラグ
NW_LAGS: int = 6

#: 封印を解く環境変数
UNSEAL_ENV: str = "AUTO_RESEARCH_UNSEAL"


def unsealed() -> bool:
    """封印期間のデータを読めるかを返す。

    Returns:
        bool: 環境変数 ``AUTO_RESEARCH_UNSEAL`` が ``"1"`` なら True。

    Examples:
        >>> isinstance(unsealed(), bool)
        True
    """
    return os.environ.get(UNSEAL_ENV) == "1"


def last_score_month() -> pd.Timestamp:
    """読み込めるデータの最終スコア月（月末）を返す。

    Returns:
        pd.Timestamp: 封印中は ``DEV_END``、解除時は ``HOLDOUT_END``。

    Examples:
        >>> last_score_month() in (DEV_END, HOLDOUT_END)
        True
    """
    return HOLDOUT_END if unsealed() else DEV_END


def last_return_month() -> pd.Timestamp:
    """読み込めるリターンの最終月（最終スコア月の翌月末）を返す。

    Returns:
        pd.Timestamp: 最終スコア月の翌月末。

    Examples:
        >>> last_return_month() > last_score_month()
        True
    """
    return last_score_month() + pd.offsets.MonthEnd(1)


def tax_current() -> TaxSchedule:
    """主指標の税率スケジュール（現行の実効税率を全期間に当てはめる）を返す。

    Returns:
        TaxSchedule: STCG 23.92% / LTCG 14.95%、税務年度 4〜3 月、長期 12 か月超、繰越 8 年。

    Examples:
        >>> tax_current().rate_at(pd.Timestamp("2010-06-30"))
        (0.2392, 0.1495)
    """
    return constant_tax_schedule(STCG_NOW, LTCG_NOW)


def tax_historical() -> TaxSchedule:
    """参考の税率スケジュール（時期ごとの実際の税率、FPI 信託区分）を返す。

    Returns:
        TaxSchedule: ``alphaeval.india_tax_schedule("trust")``。2018-03 までは LTCG 非課税。

    Examples:
        >>> tax_historical().rate_at(pd.Timestamp("2015-06-30"))[1]
        0.0
    """
    return india_tax_schedule("trust")
