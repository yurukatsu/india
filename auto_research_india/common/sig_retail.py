"""s07 個人投資家・市場の仕組み・税: 構造の歪みを単独で評価するシグナル（第 2 ラウンド）。

[PLAN_round2.md](../PLAN_round2.md) の s07 の表を、名前・向きを変えずに実装する（向きは結果を見る前に決めたもの。
逆向きに効いても変えない）。インドの株式市場の次の 3 つの仕組みが作る歪みを、それぞれ
:mod:`auto_research_india.common.standalone` で単独のロングオンリーのポートフォリオとして評価する。

1. **取引の仕組み**: 寄りは 9:00〜9:15 の板寄せ、引けは最後の 30 分の VWAP。このため日中（寄り → 引け）と夜間
   （引け → 寄り）のリターンには大きな持続の綱引きがある（ユーザーの ``experiments/daynight``）。
   個別銘柄には 2/5/10/20% の値幅制限があり、投機的な小型株ほど張り付く。
2. **個人投資家**: 宝くじ型の銘柄（大きな日次の上げ・正の歪度・高いボラ）、売買の多い銘柄、名目株価の低い銘柄の
   選好。出来高の急増への注目、流動性のプレミアム、52 週高値のアンカリング、少しずつの情報の織り込み。
3. **税**: 保有 12 か月で STCG から LTCG に切り替わる崖（ロックイン）、処分効果の含み益・含み損、
   2018 年の経過措置（2018-01-31 までに積み上がった含み益は非課税）。

シグナル（値はスコア月 ``t`` の月末に確定する。「向き」は計画が名指しした経済量に対する向きで、パネルはその経済量を
表す値にする。``pf`` は :func:`auto_research.common.features.price_features`、``alpha`` は
:func:`auto_research.common.data.alpha`、``ha`` は :func:`holding_age_pit`（上流の ``alpha holding_age`` と同じ式を、
スコア月ごとに時点を厳密にして作り直したもの）:

| 名前 | 種類 | 向き | 定義（パネルの値） | 仮説（インドの構造） |
| --- | --- | --- | --- | --- |
| ``ret:id_12_2`` | rank | +1 | ``alpha daynight/id_12_2``: 月 t−11..t−1 の日中 log(C/O) の和 | 日中（国内の個人・機関の取引時間）のモメンタム |
| ``ret:id_36_13`` | rank | +1 | ``alpha daynight/id_36_13``: 月 t−35..t−12 の日中の和 | 同上（2〜3 年前の窓） |
| ``ret:id_60_13`` | rank | +1 | ``alpha daynight/id_60_13``: 月 t−59..t−12 の日中の和 | 同上（2〜5 年前の窓） |
| ``ret:on_12_2`` | rank | −1 | ``alpha daynight/on_12_2``: 月 t−11..t−1 の夜間 log(O/C_prev) の和 | 夜間（板寄せ・海外の引け）の反転 |
| ``ret:on_36_13`` | rank | −1 | ``alpha daynight/on_36_13``: 月 t−35..t−12 の夜間の和 | 同上 |
| ``ret:on_60_13`` | rank | −1 | ``alpha daynight/on_60_13``: 月 t−59..t−12 の夜間の和 | 同上 |
| ``ret:abn_to`` | rank | +1 | ``alpha abn_to/abn_to``: log(月 t の日次回転率の平均 / 過去 12 か月の月平均の平均) | 高出来高のプレミアム（注目の後の買い） |
| ``ret:abn_to_q`` | rank | +1 | ``alpha abn_to/abn_to_q``: log(t−2..t の平均 / t−14..t−3 の平均) | 同上（遅い版） |
| ``ret:max_1m`` | rank | −1 | ``pf max_1m``: 直近 21 営業日の最大の日次リターン | 個人投資家の宝くじ選好 |
| ``ret:skew_1y`` | rank | −1 | ``pf skew_1y``: 日次リターンの歪度（252 営業日） | 同上 |
| ``ret:ivol_3m`` | rank | −1 | ``pf ivol_3m``: 日次の r − β·r_m の標準偏差（63 営業日） | 同上 |
| ``ret:vol_12m`` | rank | −1 | ``pf vol_12m``: 日次リターンの標準偏差（252 営業日） | 同上 |
| ``ret:turn_12m`` | rank | −1 | ``pf turn_12m``: 日次回転率（売買株数 / 発行済株数）の平均（252 営業日） | 売買の多い銘柄の割高 |
| ``ret:amihud_3m`` | rank | +1 | ``pf amihud_3m``: log(mean(\\|r\\| / 売買代金))（63 営業日）。高いほど流動性が低い | 流動性のプレミアム |
| ``ret:zero_3m`` | rank | +1 | ``pf zero_3m``: リターン 0 の日の割合（63 営業日）。高いほど流動性が低い | 同上 |
| ``ret:hi52`` | rank | +1 | ``pf hi52``: P[t] / 直近 252 営業日の最高値（1 = 高値圏） | 52 週高値のアンカリング |
| ``ret:fip`` | rank | +1 | −``pf fip`` = −sign(mom_12_1)·(負の日の割合 − 正の日の割合)（12−1 か月）。高いほど情報が連続的 | 少しずつの情報の織り込み |
| ``ret:low_price`` | rank | +1 | log(``alpha attributes/price``)（月末の名目株価、INR） | 名目株価の低い個人好みの銘柄を避ける |
| ``ret:uc_12m`` | flag | −1 | ``pf uc_12m`` > 0: 直近 252 営業日に値幅制限の上限に張り付いて上げた日が 1 日以上 | 値幅制限の張り付きの多い銘柄（仕手・投機） |
| ``ret:lc_12m`` | flag | −1 | ``pf lc_12m`` > 0: 同じく下限に張り付いて下げた日が 1 日以上 | 同上 |
| ``tax:gain_all`` | rank | +1 | ``ha gain_all``: 全体の含み益の量 | STCG を避ける売り控え（ロックイン）・処分効果の含み益 |
| ``tax:st_gain`` | rank | +1 | ``ha st_gain``: 短期層（取得 12 か月以内）の含み益の量 | 同上 |
| ``tax:near_gain`` | rank | +1 | ``ha near_gain``: 崖の手前の層（取得 9〜12 か月）の含み益の量 | 同上 |
| ``tax:cgo_st`` | rank | +1 | ``ha cgo_st``: 短期層の CGO | 同上 |
| ``tax:cgo_lt`` | rank | +1 | ``ha cgo_lt``: 長期層の CGO | 同上 |
| ``tax:mean_age`` | rank | +1 | ``ha mean_age``: 平均年齢（年、5 年で打ち切り） | 同上 |
| ``tax:loss_all`` | rank | −1 | ``ha loss_all``: 全体の含み損の量（≥ 0） | 含み損の重し |
| ``tax:cross_gain`` | flag | −1 | ``ha cross_gain`` > 0: 来月 LTCG に切り替わる層（取得 11〜12 か月）に含み益がある | LTCG に切り替わった含み益は売られやすい |
| ``tax:lt_gain`` | rank | −1 | ``ha lt_gain``: 長期層の含み益の量 | 同上 |
| ``tax:lt_gain_exempt`` | rank | −1 | ``ha lt_gain_exempt``: 長期層の含み益のうち 2018 年の経過措置で非課税の部分（2018-02〜） | 経過措置で非課税の含み益は売られやすい |
| ``ret:id_on_12_2`` | rank | +1 | pct(``id_12_2``) − pct(``on_12_2``)（各月のユニバース内のパーセンタイルの差） | （探索的）日中と夜間の綱引きを 1 本にしたもの |
| ``ret:abn_to_med`` | rank | +1 | ``alpha abn_to/abn_to_med``: log(月 t の日次回転率の中央値 / 前月末までの 252 営業日の中央値) | （探索的）ブロック取引に頑健な異常回転率 |

向きの対応（features の値の向きと、計画が名指しした経済量の向き）:

- ``amihud_3m``・``zero_3m`` は非流動性（高いほど流動性が低い）。計画の「流動性のプレミアム」+1 は非流動性に対する
  +1 なので、値をそのまま使う。
- ``hi52`` は P[t] / 52 週高値（高いほど高値に近い）。計画の +1 にそのまま対応する。
- ``fip`` は Da–Gurun–Warachka (2014) の情報の離散性 ID（小さいほど少しずつ = 連続的に情報が織り込まれる）。
  計画の「少しずつの情報の織り込み」+1 は連続性に対するものなので、パネルは ``−fip``（連続性）、向きは +1
  （``fip`` に −1 を掛けたのと同じ）。
- ``ret:low_price`` は計画のとおり log(名目株価) に +1（名目株価の高い銘柄ほど良い = 低い銘柄を避ける）。
- ``loss_all`` は含み損の大きさ（≥ 0）で、計画の「含み損の重し」−1 にそのまま対応する。

フラグにしたもの（計画の「同順位が多ければ 1 回以上のフラグにする」）: 計画の向きで順位を付けると、0 の同順位が
上端に来て Q5（上位 20%）が空になる月があるもの。``uc_12m``・``lc_12m`` は構成銘柄の約 9 割が 0 で毎月 Q5 が空、
``cross_gain`` は 0 の割合が平均 36%（最大 97%）で、開発期間 156 か月のうち 69 か月で Q5 が空になる（向き −1 では
0 が上端に来る）。これらは「> 0（1 回以上・含み益がある）」のフラグにして、同じ向き −1（避ける）で評価する。
判定はシグナルの分布だけで決めた（:func:`tie_report`、リターンは見ていない）。

時点: daynight・abn_to の alpha と price features は、どれも月 ``t`` の最終営業日までのデータで作られて
いる（各 README と :mod:`auto_research.common.features` の docstring）。名目株価は ``data/universe`` の月 ``t`` の
ファイルの月末株価（その月の株価で、後の分割で遡って調整されていない）。読み込みはすべて封印つきの関数
（最終スコア月 2021-12 まで）で、このモジュールは生のファイルを読まない。

holding_age は上流の ``alpha/holding_age`` をそのまま使わない。上流（``scripts/build_holding_age.py``）は浮動株比率
``ff_pct`` を全期間（2026-07 まで）一度に読み、値の無い月を後の値で後方補完し、残りの銘柄を断面の中央値で埋める。
このため ``ff_pct`` が月 ``t`` より後に始まる銘柄の月 ``t`` の値は後の浮動株比率を使い、``ff_pct`` の無い銘柄に
入る中央値には封印期間（2022 年以降）の値も入る。:func:`holding_age_pit` は、スコア月 ``t`` ごとに終値・回転率を
月 ``t`` の最終営業日まで、``ff_pct`` をスコア月 ``t`` まで切ってから、上流と同じ関数で月 ``t`` の値を作る。

Examples:
    >>> from auto_research_india.common import sig_retail
    >>> [d.name for d in sig_retail.SIGNALS][:2]
    ['ret:id_12_2', 'ret:id_36_13']
    >>> specs = sig_retail.specs()  # doctest: +SKIP
    >>> len(specs)  # doctest: +SKIP
    32
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.features import price_features

from .record import CACHE_DIR
from .standalone import MIN_VALID, N_Q, Spec

#: 系統の名前（``Spec.family``）
FAMILY: str = "retail"
#: 探索的なシグナルの仮説の頭
EXPLORATORY_PREFIX: str = "（探索的）"
#: 年齢分布（holding_age）のスコアのうち、このモジュールで使うもの（:func:`holding_age_pit`）
HOLDING_AGE_NAMES: tuple[str, ...] = (
    "gain_all",
    "st_gain",
    "near_gain",
    "cgo_st",
    "cgo_lt",
    "mean_age",
    "loss_all",
    "cross_gain",
    "lt_gain",
    "lt_gain_exempt",
)
#: 年齢分布の上流の生成スクリプト（式は写さずに、この関数をそのまま使う）
HOLDING_AGE_SCRIPT: Path = config.ROOT / "scripts" / "build_holding_age.py"


@dataclass(frozen=True)
class SignalDef:
    """1 本のシグナルの事前の定義（データを読まない部分）。

    Attributes:
        name (str): シグナル名（計画の名前）。
        kind (str): ``"rank"``（連続値）または ``"flag"``（真偽）。
        sign (int): 計画の向き（計画が名指しした経済量に対する向き）。
        sources (tuple[str, ...]): 素材。``"alpha:<group/name>"``（:func:`auto_research.common.data.alpha`）、
            ``"pf:<name>"``（:func:`auto_research.common.features.price_features`）、``"ha:<name>"``
            （:func:`holding_age_pit`）、``"price"``（名目株価）。
        transform (str): 素材からパネルへの変換（:func:`apply_transform`）。
        definition (str): パネルの値の定義。
        hypothesis (str): 仮説（インドの構造）。探索的なものは ``（探索的）`` で始める。

    Examples:
        >>> d = SignalDef("ret:x", "rank", 1, ("pf:hi52",), "raw", "定義", "仮説")
        >>> d.exploratory
        False
    """

    name: str
    kind: str
    sign: int
    sources: tuple[str, ...]
    transform: str
    definition: str
    hypothesis: str

    @property
    def exploratory(self) -> bool:
        """計画の表に無い、探索的に足したシグナルか。

        Returns:
            bool: 仮説が ``（探索的）`` で始まれば True。
        """
        return self.hypothesis.startswith(EXPLORATORY_PREFIX)


_H_ID = "日中（国内の個人・機関の取引時間）のモメンタム（ユーザーの daynight の結果）"
_H_ON = "夜間（板寄せ・海外の引け）の反転（ユーザーの daynight の結果）"
_H_ABN = "高出来高のプレミアム（ユーザーの abn_to の結果）"
_H_LOT = "個人投資家の宝くじ選好（F&O・値幅制限銘柄の投機）"
_H_LIQ = "流動性のプレミアム"
_H_LOCK = "STCG を避ける売り控え（ロックイン）・処分効果の含み益"
_H_LT = "LTCG に切り替わった含み益・2018 年の経過措置で非課税の含み益は売られやすい"
_H_HIT = "値幅制限の張り付きの多い銘柄（仕手・投機。同順位が多いので 1 回以上のフラグ）"

#: 計画の s07 の表（この順に評価する）と、探索的に足したもの（末尾の 2 本）
SIGNALS: tuple[SignalDef, ...] = (
    SignalDef("ret:id_12_2", "rank", 1, ("alpha:daynight/id_12_2",), "raw",
              "月 t−11..t−1 の日中 log(C/O) の和", _H_ID),
    SignalDef("ret:id_36_13", "rank", 1, ("alpha:daynight/id_36_13",), "raw",
              "月 t−35..t−12 の日中 log(C/O) の和", _H_ID),
    SignalDef("ret:id_60_13", "rank", 1, ("alpha:daynight/id_60_13",), "raw",
              "月 t−59..t−12 の日中 log(C/O) の和", _H_ID),
    SignalDef("ret:on_12_2", "rank", -1, ("alpha:daynight/on_12_2",), "raw",
              "月 t−11..t−1 の夜間 log(O/C_prev) の和", _H_ON),
    SignalDef("ret:on_36_13", "rank", -1, ("alpha:daynight/on_36_13",), "raw",
              "月 t−35..t−12 の夜間 log(O/C_prev) の和", _H_ON),
    SignalDef("ret:on_60_13", "rank", -1, ("alpha:daynight/on_60_13",), "raw",
              "月 t−59..t−12 の夜間 log(O/C_prev) の和", _H_ON),
    SignalDef("ret:abn_to", "rank", 1, ("alpha:abn_to/abn_to",), "raw",
              "log(月 t の日次回転率の平均 / 過去 12 か月の月平均の平均)", _H_ABN),
    SignalDef("ret:abn_to_q", "rank", 1, ("alpha:abn_to/abn_to_q",), "raw",
              "log(月 t−2..t の日次回転率の平均 / t−14..t−3 の平均)", _H_ABN),
    SignalDef("ret:max_1m", "rank", -1, ("pf:max_1m",), "raw",
              "直近 21 営業日の最大の日次リターン", _H_LOT),
    SignalDef("ret:skew_1y", "rank", -1, ("pf:skew_1y",), "raw",
              "日次リターンの歪度（252 営業日）", _H_LOT),
    SignalDef("ret:ivol_3m", "rank", -1, ("pf:ivol_3m",), "raw",
              "日次の r − β·r_m の標準偏差（63 営業日）", _H_LOT),
    SignalDef("ret:vol_12m", "rank", -1, ("pf:vol_12m",), "raw",
              "日次リターンの標準偏差（252 営業日）", _H_LOT),
    SignalDef("ret:turn_12m", "rank", -1, ("pf:turn_12m",), "raw",
              "日次回転率の平均（252 営業日）", "売買の多い銘柄の割高"),
    SignalDef("ret:amihud_3m", "rank", 1, ("pf:amihud_3m",), "raw",
              "log(mean(|r| / 売買代金))（63 営業日、高いほど非流動）", _H_LIQ),
    SignalDef("ret:zero_3m", "rank", 1, ("pf:zero_3m",), "raw",
              "リターン 0 の日の割合（63 営業日、高いほど非流動）", _H_LIQ),
    SignalDef("ret:hi52", "rank", 1, ("pf:hi52",), "raw",
              "P[t] / 直近 252 営業日の最高値", "52 週高値のアンカリング"),
    SignalDef("ret:fip", "rank", 1, ("pf:fip",), "neg",
              "−fip（情報の離散性 ID の符号を反転 = 連続性、12−1 か月）",
              "少しずつの情報の織り込み（frog in the pan）"),
    SignalDef("ret:low_price", "rank", 1, ("price",), "log",
              "log(月末の名目株価、INR)", "名目株価の低い個人好みの銘柄を避ける"),
    SignalDef("ret:uc_12m", "flag", -1, ("pf:uc_12m",), "any",
              "直近 252 営業日に値幅制限の上限に張り付いて上げた日が 1 日以上", _H_HIT),
    SignalDef("ret:lc_12m", "flag", -1, ("pf:lc_12m",), "any",
              "直近 252 営業日に値幅制限の下限に張り付いて下げた日が 1 日以上", _H_HIT),
    SignalDef("tax:gain_all", "rank", 1, ("ha:gain_all",), "raw",
              "全体の含み益の量（An 2016 の gain overhang）", _H_LOCK),
    SignalDef("tax:st_gain", "rank", 1, ("ha:st_gain",), "raw",
              "短期層（取得 12 か月以内）の含み益の量", _H_LOCK),
    SignalDef("tax:near_gain", "rank", 1, ("ha:near_gain",), "raw",
              "崖の手前の層（取得 9〜12 か月）の含み益の量", _H_LOCK),
    SignalDef("tax:cgo_st", "rank", 1, ("ha:cgo_st",), "raw",
              "短期層の CGO", _H_LOCK),
    SignalDef("tax:cgo_lt", "rank", 1, ("ha:cgo_lt",), "raw",
              "長期層の CGO", _H_LOCK),
    SignalDef("tax:mean_age", "rank", 1, ("ha:mean_age",), "raw",
              "株の平均年齢（年、5 年で打ち切り）", _H_LOCK),
    SignalDef("tax:loss_all", "rank", -1, ("ha:loss_all",), "raw",
              "全体の含み損の量（≥ 0、An 2016 の loss overhang の大きさ）", "含み損の重し"),
    SignalDef("tax:cross_gain", "flag", -1, ("ha:cross_gain",), "any",
              "来月 LTCG に切り替わる層（取得 11〜12 か月）に含み益がある（cross_gain > 0）",
              _H_LT + "（同順位が多いので含み益ありのフラグ）"),
    SignalDef("tax:lt_gain", "rank", -1, ("ha:lt_gain",), "raw",
              "長期層（取得 12 か月超）の含み益の量", _H_LT),
    SignalDef("tax:lt_gain_exempt", "rank", -1, ("ha:lt_gain_exempt",), "raw",
              "長期層の含み益のうち 2018 年の経過措置で非課税の部分（2018-02〜）", _H_LT),
    SignalDef("ret:id_on_12_2", "rank", 1,
              ("alpha:daynight/id_12_2", "alpha:daynight/on_12_2"), "spread",
              "pct(id_12_2) − pct(on_12_2)（各月のユニバース内のパーセンタイルの差）",
              EXPLORATORY_PREFIX + "日中と夜間の綱引き（板寄せの寄りと VWAP の引け）を 1 本のソートにしたもの"),
    SignalDef("ret:abn_to_med", "rank", 1, ("alpha:abn_to/abn_to_med",), "raw",
              "log(月 t の日次回転率の中央値 / 前月末までの 252 営業日の中央値)",
              EXPLORATORY_PREFIX + "ブロック取引に頑健な異常回転率（ユーザーの abn_to で最も強かった版 = 事後の選択）"),
)  # fmt: skip


# --------------------------------------------------------------------------- 素材と変換
def month_end_index(panel: pd.DataFrame) -> pd.DataFrame:
    """インデックスを月末にそろえ、最終スコア月より後の行を落とす（封印の二重の確認）。

    Args:
        panel (pd.DataFrame): 日付 × 銘柄のパネル。

    Returns:
        pd.DataFrame: 月末 × 銘柄（``config.last_score_month()`` まで）。

    Examples:
        >>> p = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.to_datetime(["2021-11-30", "2022-01-31"]))
        >>> month_end_index(p).index.tolist()  # doctest: +SKIP
        [Timestamp('2021-11-30 00:00:00')]
    """
    out = panel.copy()
    out.index = data.to_month_end(out.index)
    return out.loc[out.index <= config.last_score_month()]


@lru_cache(maxsize=1)
def _holding_age_builder() -> ModuleType:
    """上流の ``scripts/build_holding_age.py`` をモジュールとして読み込む（式を写さずにそのまま使うため）。

    スクリプトは書き換えない。読み込むだけで、ファイルの読み書きはしない（``main`` は呼ばない）。

    Returns:
        ModuleType: ``daily_ff``・``build_signals`` を持つモジュール。

    Examples:
        >>> callable(_holding_age_builder().build_signals)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(
        "_s07_build_holding_age", HOLDING_AGE_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"読み込めない: {HOLDING_AGE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pit_holding_age(
    close: pd.DataFrame,
    turnover: pd.DataFrame,
    ff_monthly: pd.DataFrame,
    months: pd.DatetimeIndex,
    names: tuple[str, ...] = HOLDING_AGE_NAMES,
) -> dict[str, pd.DataFrame]:
    """年齢分布のスコアを、各スコア月 ``t`` に手に入る情報だけで作る（時点を厳密にした版）。

    上流の ``build_signals`` をそのまま呼ぶ。上流は 2026-12 の修正で、月末 ``t`` ごとに浮動株比率をスコア月 ``t``
    までに切ってから埋めるようになった（それまでは全期間の浮動株比率を一度に後方補完し、断面の中央値にも後の値が
    入っていた。第 2 ラウンドではここでスコア月ごとに入力を切って作り直していた。値は 5e-13 以内で一致）。
    終値・回転率は月 ``t`` の最終営業日までしか使わない。浮動株比率が 1 つも無い月（``ff_pct`` が始まる 2008-07
    より前）は欠損。

    Args:
        close (pd.DataFrame): 営業日 × 銘柄の分割調整済み終値。
        turnover (pd.DataFrame): 営業日 × 銘柄の日次回転率（売買株数 / 発行済株数）。
        ff_monthly (pd.DataFrame): スコア月 × 銘柄の浮動株比率（%、``alpha shareholdings/ff_pct``。1 か月ラグ済み）。
        months (pd.DatetimeIndex): 作るスコア月（月末）。
        names (tuple[str, ...]): 返すスコア名。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → スコア月 × 銘柄（``close`` の全銘柄。ユニバースで絞る前）。

    Examples:
        >>> ha = pit_holding_age(data.daily("close"), data.daily("turnover"),
        ...                      data.alpha("shareholdings/ff_pct"), data.score_months())  # doctest: +SKIP
        >>> sorted(ha)[:2]  # doctest: +SKIP
        ['cgo_lt', 'cgo_st']
    """
    b = _holding_age_builder()
    close = close.sort_index()
    start = months.min() - pd.offsets.MonthBegin(1)
    sig = b.build_signals(close, turnover.reindex_like(close), ff_monthly, start=start)
    return {
        k: sig[k].reindex(index=months, columns=close.columns).astype(float)
        if k in sig
        else pd.DataFrame(np.nan, index=months, columns=close.columns)
        for k in names
    }


def _holding_age_hash() -> str:
    """:func:`holding_age_pit` のキャッシュ名に入れるハッシュ（上流のスクリプトと作り直しの関数のコード、8 桁）。

    Returns:
        str: MD5 の先頭 8 桁。

    Examples:
        >>> len(_holding_age_hash())  # doctest: +SKIP
        8
    """
    src = HOLDING_AGE_SCRIPT.read_bytes() + inspect.getsource(pit_holding_age).encode()
    return hashlib.md5(src).hexdigest()[:8]


@lru_cache(maxsize=1)
def holding_age_pit() -> dict[str, pd.DataFrame]:
    """封印つきの入力から、時点を厳密にした年齢分布のスコア（:func:`pit_holding_age`）を返す。

    入力は ``data.daily("close")``・``data.daily("turnover")``（上流と同じ ``market_panel_px`` の日次パネル）と
    ``data.alpha("shareholdings/ff_pct")``（どれも最終スコア月まで）。結果は ``auto_research_india/cache`` に
    キャッシュする（1 分ほど）。

    Returns:
        dict[str, pd.DataFrame]: :data:`HOLDING_AGE_NAMES` → スコア月 × 銘柄。

    Examples:
        >>> ha = holding_age_pit()  # doctest: +SKIP
        >>> ha["st_gain"].index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    tag = f"{config.last_score_month():%Y%m}_{_holding_age_hash()}"
    path = CACHE_DIR / f"s07_holding_age_pit_{tag}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    out = pit_holding_age(
        data.daily("close"),
        data.daily("turnover"),
        data.alpha("shareholdings/ff_pct"),
        data.score_months(),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    return out


def load_source(source: str) -> pd.DataFrame:
    """素材を封印つきの読み込み関数で読む。

    Args:
        source (str): ``"alpha:<group/name>"``、``"pf:<name>"``、``"ha:<name>"``（:func:`holding_age_pit`）、
            ``"price"``（``alpha attributes/price``）。

    Returns:
        pd.DataFrame: 月末 × 銘柄（ユニバースで絞る前の値もありうる。絞るのは評価の部品）。

    Raises:
        ValueError: 知らない素材のとき。

    Examples:
        >>> load_source("pf:hi52").index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    kind, _, name = source.partition(":")
    if kind == "alpha":
        return month_end_index(data.alpha(name))
    if kind == "pf":
        return month_end_index(price_features()[name])
    if kind == "ha":
        return month_end_index(holding_age_pit()[name])
    if source == "price":
        return month_end_index(data.alpha("attributes/price"))
    raise ValueError(f"知らない素材: {source}")


def log_price(price: pd.DataFrame) -> pd.DataFrame:
    """名目株価の対数（0 以下は欠損）。

    Args:
        price (pd.DataFrame): 月末 × 銘柄の名目株価。

    Returns:
        pd.DataFrame: ``log(price)``。

    Examples:
        >>> log_price(pd.DataFrame({"A": [np.e, 0.0]}))["A"].tolist()
        [1.0, nan]
    """
    return np.log(price.where(price > 0))


def any_positive(x: pd.DataFrame) -> pd.DataFrame:
    """値が正（1 回以上・含み益あり）のフラグ。欠損は False（フラグなし）。

    ``uc_12m`` / ``lc_12m`` は窓（252 営業日）の中の張り付き日の割合なので、正 ⇔ 1 日以上。

    Args:
        x (pd.DataFrame): 月末 × 銘柄の値。

    Returns:
        pd.DataFrame: 真偽。

    Examples:
        >>> any_positive(pd.DataFrame({"A": [0.0, 0.004, np.nan]}))["A"].tolist()
        [False, True, False]
    """
    return x.gt(0).fillna(False).astype(bool)


def member_pct(x: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """各月のユニバース構成銘柄の中での中央順位パーセンタイル ``(rank − 0.5) / N``。

    同じ月の値だけで決まる（ほかの月の値は使わない）。

    Args:
        x (pd.DataFrame): 月末 × 銘柄の値。
        members (pd.DataFrame): 月末 × 銘柄の構成フラグ。

    Returns:
        pd.DataFrame: 0〜1（構成外・欠損は NaN）。``members`` のインデックス・列にそろえる。

    Examples:
        >>> x = pd.DataFrame([[3.0, 1.0, 2.0, 9.0]], columns=list("ABCD"))
        >>> m = pd.DataFrame([[True, True, True, False]], columns=list("ABCD"))
        >>> member_pct(x, m).iloc[0].round(4).tolist()
        [0.8333, 0.1667, 0.5, nan]
    """
    s = x.reindex(index=members.index, columns=members.columns).where(members)
    r = s.rank(axis=1, method="average")
    n = s.notna().sum(axis=1)
    return r.sub(0.5).div(n.replace(0, np.nan), axis=0)


def pct_spread(a: pd.DataFrame, b: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """2 つの値の、構成銘柄内のパーセンタイルの差 ``pct(a) − pct(b)``。

    日中と夜間の対数リターンは銘柄間で強く負に相関し、値の大きさも裾が重いので、差は順位で取る。

    Args:
        a (pd.DataFrame): 月末 × 銘柄（例 日中 12−2）。
        b (pd.DataFrame): 同上（例 夜間 12−2）。
        members (pd.DataFrame): 構成フラグ。

    Returns:
        pd.DataFrame: −1〜1（どちらかが欠損なら NaN）。

    Examples:
        >>> m = pd.DataFrame([[True] * 3], columns=list("ABC"))
        >>> a = pd.DataFrame([[1.0, 2.0, 3.0]], columns=list("ABC"))
        >>> pct_spread(a, -a, m).iloc[0].round(4).tolist()
        [-0.6667, 0.0, 0.6667]
    """
    both = members & a.reindex_like(members).notna() & b.reindex_like(members).notna()
    return member_pct(a, both) - member_pct(b, both)


def apply_transform(
    transform: str, panels: list[pd.DataFrame], members: pd.DataFrame
) -> pd.DataFrame:
    """素材をパネルに変換する（どれも同じ月の値だけを使う）。

    Args:
        transform (str): ``"raw"``（そのまま）、``"neg"``（符号の反転）、``"log"``（:func:`log_price`）、
            ``"any"``（:func:`any_positive`）、``"spread"``（:func:`pct_spread`、素材 2 つ）。
        panels (list[pd.DataFrame]): 素材（``spread`` だけ 2 つ、ほかは 1 つ）。
        members (pd.DataFrame): 構成フラグ（``spread`` のパーセンタイルに使う）。

    Returns:
        pd.DataFrame: 月末 × 銘柄のパネル（rank は float、flag は bool）。

    Raises:
        ValueError: 知らない変換、または素材の数が合わないとき。

    Examples:
        >>> m = pd.DataFrame([[True, True]], columns=list("AB"))
        >>> apply_transform("neg", [pd.DataFrame([[0.1, -0.2]], columns=list("AB"))], m).iloc[0].tolist()
        [-0.1, 0.2]
    """
    n_in = 2 if transform == "spread" else 1
    if len(panels) != n_in:
        raise ValueError(f"{transform} の素材の数が {len(panels)}")
    x = panels[0]
    if transform == "raw":
        return x.astype(float)
    if transform == "neg":
        return -x.astype(float)
    if transform == "log":
        return log_price(x.astype(float))
    if transform == "any":
        return any_positive(x.astype(float))
    if transform == "spread":
        return pct_spread(x.astype(float), panels[1].astype(float), members)
    raise ValueError(f"知らない変換: {transform}")


def _members() -> pd.DataFrame:
    """スコア月 × 銘柄の構成フラグ（評価の部品と同じ範囲）。"""
    months = data.score_months()
    return data.members().reindex(index=months).fillna(False).astype(bool)


def build_panel(sd: SignalDef, members: pd.DataFrame | None = None) -> pd.DataFrame:
    """1 本のシグナルのパネルを作る。

    Args:
        sd (SignalDef): 定義。
        members (pd.DataFrame | None): 構成フラグ（既定はスコア月のユニバース）。

    Returns:
        pd.DataFrame: 月末 × 銘柄（rank は計画の経済量の値、flag は真偽。向きは掛けない）。

    Examples:
        >>> p = build_panel(SIGNALS[0])  # doctest: +SKIP
    """
    mem = _members() if members is None else members
    return apply_transform(sd.transform, [load_source(s) for s in sd.sources], mem)


def specs(exploratory: bool = True, lo: bool = True) -> list[Spec]:
    """s07 のシグナルを :class:`~auto_research_india.common.standalone.Spec` の一覧で返す。

    Args:
        exploratory (bool): 探索的に足したシグナル（末尾の 2 本）も含めるか。
        lo (bool): ロングオンリーの税後評価をするか（False なら税控除前の指標だけ。速い）。

    Returns:
        list[Spec]: 計画の順のシグナル。

    Examples:
        >>> s = specs()  # doctest: +SKIP
        >>> [x.name for x in s if x.kind == "flag"]  # doctest: +SKIP
        ['ret:uc_12m', 'ret:lc_12m', 'tax:cross_gain']
    """
    mem = _members()
    out = []
    for sd in SIGNALS:
        if sd.exploratory and not exploratory:
            continue
        out.append(
            Spec(
                name=sd.name,
                family=FAMILY,
                panel=build_panel(sd, mem),
                sign=sd.sign,
                kind=sd.kind,
                hypothesis=sd.hypothesis,
                lo=lo,
            )
        )
    return out


# --------------------------------------------------------------------------- 同順位の確認
def q5_sizes(
    panel: pd.DataFrame,
    sign: int,
    members: pd.DataFrame,
    min_valid: int = MIN_VALID,
) -> pd.Series:
    """評価の部品（:func:`~auto_research_india.common.standalone.rank_frame`）と同じ分け方での、各月の Q5 の銘柄数。

    向きを掛けた値の上端に同順位が多いと、同順位の平均順位が 0.8 未満になり Q5 が空（0）になる。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄の値（向きを掛ける前）。
        sign (int): 計画の向き。
        members (pd.DataFrame): 構成フラグ。
        min_valid (int): 有効な銘柄がこれ未満の月は NaN。

    Returns:
        pd.Series: 月 → Q5 の銘柄数。

    Examples:
        >>> m = pd.DataFrame([[True] * 10], columns=list("ABCDEFGHIJ"))
        >>> x = pd.DataFrame([[0.0] * 6 + [1.0, 2.0, 3.0, 4.0]], columns=list("ABCDEFGHIJ"))
        >>> q5_sizes(x, 1, m, min_valid=5).tolist(), q5_sizes(x, -1, m, min_valid=5).tolist()
        ([2.0], [0.0])
    """
    s = (panel.reindex(index=members.index, columns=members.columns) * sign).where(
        members
    )
    pct = member_pct(s, members)
    q = np.floor(pct * N_Q).clip(upper=N_Q - 1) + 1
    size = (q == N_Q).sum(axis=1).astype(float)
    return size.where(s.notna().sum(axis=1) >= min_valid)


def top_tie_share(panel: pd.DataFrame, sign: int, members: pd.DataFrame) -> pd.Series:
    """向きを掛けた値で、各月の最大値に並ぶ構成銘柄の割合（上端の同順位の多さ）。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄の値（向きを掛ける前）。
        sign (int): 計画の向き。
        members (pd.DataFrame): 構成フラグ。

    Returns:
        pd.Series: 月 → 割合（0〜1）。

    Examples:
        >>> m = pd.DataFrame([[True] * 4], columns=list("ABCD"))
        >>> x = pd.DataFrame([[0.0, 0.0, 0.0, 0.5]], columns=list("ABCD"))
        >>> top_tie_share(x, -1, m).tolist(), top_tie_share(x, 1, m).tolist()
        ([0.75], [0.25])
    """
    s = (panel.reindex(index=members.index, columns=members.columns) * sign).where(
        members
    )
    top = s.eq(s.max(axis=1), axis=0) & s.notna()
    return top.sum(axis=1) / s.notna().sum(axis=1).replace(0, np.nan)


def tie_report(members: pd.DataFrame | None = None) -> pd.DataFrame:
    """素材を計画の向きで順位にしたときの同順位の多さ（フラグにするかの根拠。リターンは見ない）。

    素材が 1 つのシグナルについて、素材の値（フラグにしたものはフラグにする前の値）を計画の向きで並べ、開発期間
    （スコア月 2009-01〜2021-12）の上端の同順位の割合と、Q5 が空になる月数を数える。

    Args:
        members (pd.DataFrame | None): 構成フラグ（既定はスコア月のユニバース）。

    Returns:
        pd.DataFrame: 行 = シグナル、列 ``kind``・``sign``・``top_tie_mean``・``top_tie_max``・
        ``zero_share_mean``・``q5_empty_months``・``q5_min``・``n_months``。

    Examples:
        >>> rep = tie_report()  # doctest: +SKIP
        >>> rep.loc["ret:uc_12m", "q5_empty_months"] > 0  # doctest: +SKIP
        True
    """
    mem = _members() if members is None else members
    mem = mem.loc[config.EVAL_START : config.DEV_END]
    rows = {}
    for sd in SIGNALS:
        if len(sd.sources) != 1:
            continue
        x = load_source(sd.sources[0]).astype(float)
        if sd.transform == "log":
            x = log_price(x)
        elif sd.transform == "neg":
            x = -x
        sizes = q5_sizes(x, sd.sign, mem)
        active = sizes.dropna()
        xs = x.reindex(index=mem.index, columns=mem.columns).where(mem)
        zero = xs.eq(0).sum(axis=1) / xs.notna().sum(axis=1).replace(0, np.nan)
        tie = top_tie_share(x, sd.sign, mem).reindex(active.index)
        rows[sd.name] = {
            "kind": sd.kind,
            "sign": sd.sign,
            "top_tie_mean": float(tie.mean()),
            "top_tie_max": float(tie.max()),
            "zero_share_mean": float(zero.reindex(active.index).mean()),
            "q5_empty_months": int((active == 0).sum()),
            "q5_min": float(active.min()) if len(active) else np.nan,
            "n_months": len(active),
        }
    return pd.DataFrame(rows).T
