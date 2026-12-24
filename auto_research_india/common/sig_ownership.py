"""s04 保有者構成・ガバナンスのシグナル（第 2 ラウンドの単独評価）。

[PLAN_round2.md](../PLAN_round2.md) の s04 の表のシグナルを、:class:`auto_research_india.common.standalone.Spec`
にして返す（:func:`specs`）。名前・種類・向き・定義は事前の計画のまま。表の最後の 3 本は計画に無い探索的なもの
（仮説の文が「（探索的）」で始まる）で、計画のシグナルの読み方を確かめるために足した。

| 名前 | 種類 | 向き | 定義 | 仮説（インドの構造） |
| --- | --- | --- | --- | --- |
| ``own:psu`` | flag | −1 | 政府 ≥ 50% | 国営の割引（政策目的の経営・配当の吸い上げ・OFS の供給） |
| ``own:govt_minor`` | flag | −1 | 0 < 政府 < 50% | 政府の少数持分（PSU に近い統治） |
| ``own:mnc`` | flag | +1 | 外国 ≥ 50% | MNC 子会社のプレミアム（親会社の技術・統治） |
| ``own:mnc_mps`` | flag | +1 | 外国 ≥ 75% | MPS を超える MNC は親会社の非上場化（買い取り）の選択肢 |
| ``own:group`` | flag | −1 | 事業会社 ≥ 25% かつ外国 < 25% | 国内企業グループの傘下（トンネリング） |
| ``own:family`` | flag | +1 | 個人・従業員 ≥ 25% | 創業家の利害の一致 |
| ``own:wide`` | flag | +1 | 戦略保有 < 25% | 支配株主なし（トンネリングが無く、浮動株が多く海外資金が入る） |
| ``own:promoter_pct`` | rank | +1 | プロモーター持分（政府 + 事業会社 + 個人・従業員） | 支配株主の利害の一致（skin in the game） |
| ``own:ff_pct`` | rank | −1 | 浮動株比率 | 浮動株の少なさ（供給の少なさ・流動性のプレミアム） |
| ``own:invst_any`` | flag | −1 | 投資会社 ≥ 5% | PE・VC の持分は将来の売り（供給の重し） |
| ``own:mps`` | flag | −1 | 戦略保有 > 75% | MPS の売り出し義務（供給の重し） |
| ``own:prom_buy`` | flag | +1 | プロモーターの 12 か月変化 ≥ +1%pt | 内部者の買い（SAST の creeping acquisition） |
| ``own:prom_sell`` | flag | −1 | プロモーターの 12 か月変化 ≤ −1%pt | 内部者の売り |
| ``own:prom_buy3`` | flag | +1 | プロモーターの 3 か月変化 ≥ +1%pt | 内部者の買い（速い版） |
| ``own:prom_sell3`` | flag | −1 | プロモーターの 3 か月変化 ≤ −1%pt | 内部者の売り（速い版） |
| ``own:ff_up`` | flag | +1 | 浮動株の 12 か月変化 ≥ +2%pt | MSCI の浮動株調整の引き上げ → パッシブの買い |
| ``own:govt_sale`` | flag | −1 | 政府の 12 か月変化 ≤ −1%pt | ディスインベストメント（OFS）の供給 |
| ``own:invst_up`` | flag | −1 | 投資会社の 12 か月変化 ≥ +1%pt | PE の参入 → 将来の売り |
| ``own:foreign_up`` | flag | +1 | 外国の 12 か月変化 ≥ +1%pt | 親会社の持分の引き上げ（非上場化・公開買付の前触れ） |
| ``own:churn24`` | rank | −1 | 過去 24 か月で戦略保有が変わった月数 | 保有構成の不安定さ（供給イベントの多さ） |
| ``gov:reprisk`` | rank | −1 | RepRisk の RRI | ガバナンスの不祥事（インドのプロモーター企業の統治リスク） |
| ``gov:reprisk_ctrl`` | flag | −1 | RRI が上位 1/3（RRI > 0 の中）かつプロモーター ≥ 50% | 支配株主のいる企業の不祥事（計画の時点で探索的） |
| ``own:psu_xfin`` | flag | −1 | ``own:psu`` かつ GICS セクターが金融（40）でない | （探索的）国営の割引は PSU 銀行の不良債権の局面だけのものか |
| ``own:mps_xpsu`` | flag | −1 | ``own:mps`` かつ ``own:psu`` でない | （探索的）MPS の供給の重しを、PSU との重なりを除いて測る |
| ``gov:reprisk_hi`` | flag | −1 | RRI が上位 1/3（RRI > 0 の中） | （探索的）同順位で評価できない ``gov:reprisk`` のフラグ版。``gov:reprisk_ctrl`` から支配の条件を外したもの |

政府・事業会社・個人・外国・投資会社は Datastream の戦略保有（5% 以上の大口）の内訳（%）。プロモーター持分は
政府 + 事業会社 + 個人・従業員の近似で、外国の親会社の持分は事業会社に入る（例: 3M India は事業会社 75 = 外国 75）。

時点の扱い（スコア月 ``t`` の値は、月 ``t`` の最終営業日の引けまでに分かる情報だけで作る）:

- 保有者構成の水準（``alpha/shareholdings/*_pct``）は、スコア月 ``t`` にファイル ``t − 1`` を使う（1 か月ラグ済み、
  :func:`auto_research_india.common.structure.shareholdings`）。
- 変化（``d3_promoter``・``d12_promoter``・``d12_ff``・``d12_invst``・``d12_foreign``）は、ラグ済みのファイルどうしの差
  （ファイル ``t − 1`` と ``t − 4`` / ``t − 13``）。同じ INFOCODE で両端が実際の値のときだけ（入力側で作成済み）。
- ``own:govt_sale`` は政府の変化の入力ファイルが無いので、第 1 ラウンドの ``own:d12_govt``（ラグ済みの水準の、
  スコア月 ``t`` と ``t − 12`` の差。両方の月でユニバースの構成銘柄のときだけ）を使う。
- ``own:churn24`` は第 1 ラウンドのもの（ラグ済みの水準の月次の変化を、``t`` を含む過去 24 か月で数える。18 か月以上）。
- RepRisk の RRI はファイル ``t`` をスコア月 ``t`` に使う。ファイル ``t`` は月 ``t`` の末の値: 月末近くの出来事
  （GAIL のパイプライン爆発 2014-06-27、ICICI Bank の融資疑惑 2018-03 末）はファイル ``t`` に入り、翌月 1 日の出来事
  （NTPC Unchahar の爆発 2017-11-01）はファイル ``t`` に入らない（翌月のファイルで 24 → 47）。
- 上位 1/3 の閾値は、その月のユニバースの構成銘柄で RRI > 0 の銘柄だけの横断面の順位で決める（月をまたがない）。
- GICS セクターは月 ``t`` のユニバースのファイルの値（:func:`auto_research.common.data.monthly`）。

Examples:
    >>> from auto_research_india.common import sig_ownership as so
    >>> [name for name, *_ in so.SIGNALS][:3]
    ['own:psu', 'own:govt_minor', 'own:mnc']
    >>> specs = so.specs()  # doctest: +SKIP
    >>> len(specs)  # doctest: +SKIP
    25
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from auto_research.common import data

from . import standalone as sa
from .structure import ownership_signals, shareholdings

#: 系統の名前（``Spec.family``）
FAMILY: str = "ownership"
#: 計画に無い探索的なシグナルの仮説の頭
EXPLORATORY: str = "（探索的）"

#: PSU（国営企業）の政府の持分の下限（%）
PSU_MIN: float = 50.0
#: MPS を超える MNC の外国の持分の下限（%）
MNC_MPS_MIN: float = 75.0
#: 「投資会社の持分あり」の下限（%）
INVST_MIN: float = 5.0
#: プロモーターの変化の閾値（%pt、両端を含む）
PROM_STEP: float = 1.0
#: 浮動株の 12 か月変化の閾値（%pt）
FF_UP: float = 2.0
#: 政府の 12 か月変化の閾値（%pt、以下）
GOVT_SALE: float = -1.0
#: 投資会社の 12 か月変化の閾値（%pt、以上）
INVST_UP: float = 1.0
#: 外国の 12 か月変化の閾値（%pt、以上）
FOREIGN_UP: float = 1.0
#: RRI の「上位」の割合（RRI > 0 の中）
RRI_TOP_SHARE: float = 1.0 / 3.0
#: 支配株主ありとみなすプロモーター持分の下限（%）
CTRL_MIN: float = 50.0
#: GICS の金融セクター（2 桁）
FIN_SECTOR: float = 40.0
#: パーセンタイルの比較の許容誤差（64 / 96 と 2 / 3 のような浮動小数点の端数を吸収する）
_TOL: float = 1e-9

#: シグナルの一覧（名前、種類、向き、仮説）。並びは計画の表の順で、探索的なものを最後に置く。
SIGNALS: tuple[tuple[str, str, int, str], ...] = (
    ("own:psu", "flag", -1, "国営の割引（政策目的の経営・配当の吸い上げ・OFS の供給）"),
    ("own:govt_minor", "flag", -1, "政府の少数持分（PSU に近い統治）"),
    ("own:mnc", "flag", 1, "MNC 子会社のプレミアム（親会社の技術・統治）"),
    (
        "own:mnc_mps",
        "flag",
        1,
        "MPS を超える MNC は親会社の非上場化（買い取り）の選択肢",
    ),
    ("own:group", "flag", -1, "国内企業グループの傘下（トンネリング）"),
    ("own:family", "flag", 1, "創業家の利害の一致"),
    (
        "own:wide",
        "flag",
        1,
        "支配株主なし（トンネリングが無く、浮動株が多く海外資金が入る）",
    ),
    ("own:promoter_pct", "rank", 1, "支配株主の利害の一致（skin in the game）"),
    ("own:ff_pct", "rank", -1, "浮動株の少なさ（供給の少なさ・流動性のプレミアム）"),
    ("own:invst_any", "flag", -1, "PE・VC の持分は将来の売り（供給の重し）"),
    ("own:mps", "flag", -1, "MPS の売り出し義務（供給の重し）"),
    ("own:prom_buy", "flag", 1, "内部者の売買（SAST の creeping acquisition）"),
    ("own:prom_sell", "flag", -1, "内部者の売買（SAST の creeping acquisition）"),
    ("own:prom_buy3", "flag", 1, "内部者の売買（速い版）"),
    ("own:prom_sell3", "flag", -1, "内部者の売買（速い版）"),
    ("own:ff_up", "flag", 1, "MSCI の浮動株調整の引き上げ → パッシブの買い"),
    ("own:govt_sale", "flag", -1, "ディスインベストメント（OFS）の供給"),
    ("own:invst_up", "flag", -1, "PE の参入 → 将来の売り"),
    (
        "own:foreign_up",
        "flag",
        1,
        "親会社の持分の引き上げ（非上場化・公開買付の前触れ）",
    ),
    ("own:churn24", "rank", -1, "保有構成の不安定さ（供給イベントの多さ）"),
    (
        "gov:reprisk",
        "rank",
        -1,
        "ガバナンスの不祥事（インドのプロモーター企業の統治リスク）",
    ),
    ("gov:reprisk_ctrl", "flag", -1, "支配株主のいる企業の不祥事（探索的）"),
    (
        "own:psu_xfin",
        "flag",
        -1,
        EXPLORATORY
        + "国営の割引は PSU 銀行の不良債権の局面だけのものか（金融以外の PSU）",
    ),
    (
        "own:mps_xpsu",
        "flag",
        -1,
        EXPLORATORY
        + "MPS の供給の重しを PSU との重なりを除いて測る（第 1 ラウンドでは PSU を除くと逆向き。向きは own:mps の事前の仮説のまま）",
    ),
    (
        "gov:reprisk_hi",
        "flag",
        -1,
        EXPLORATORY
        + "同順位（RRI = 0）で Q5 が空になる gov:reprisk のフラグ版（RRI > 0 の中で上位 1/3）。gov:reprisk_ctrl から支配の条件を外したもの",
    ),
)


# --------------------------------------------------------------------------- 部品（データを読まない）
def as_flag(x: pd.DataFrame) -> pd.DataFrame:
    """第 1 ラウンドの形のフラグ（1.0 / 0.0 / NaN）を真偽にする（NaN は False）。

    Args:
        x (pd.DataFrame): スコア月 × 銘柄の 1.0 / 0.0 / NaN。

    Returns:
        pd.DataFrame: 同じ形の真偽（1.0 の所だけ True）。

    Examples:
        >>> as_flag(pd.DataFrame({"a": [1.0, 0.0, np.nan]}))["a"].tolist()
        [True, False, False]
    """
    return x.eq(1.0)


def level_flags(levels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """保有者構成の水準から、第 1 ラウンドに無いフラグを作る（閾値は計画のとおり）。

    - ``own:govt_minor``: 0 < 政府 < :data:`PSU_MIN`
    - ``own:mnc_mps``: 外国 ≥ :data:`MNC_MPS_MIN`
    - ``own:invst_any``: 投資会社 ≥ :data:`INVST_MIN`

    第 1 ラウンドのフラグと同じく、浮動株比率が欠損の銘柄（保有者構成が無い・``strat_hold_pct > 100`` の誤り）は
    False にする。

    Args:
        levels (dict[str, pd.DataFrame]): ``ff_pct``・``govt_pct``・``foreign_pct``・``invst_pct`` → スコア月 × 銘柄
            （%、ラグ済み）。

    Returns:
        dict[str, pd.DataFrame]: シグナル名 → 真偽のパネル。

    Examples:
        >>> lv = {
        ...     "ff_pct": pd.DataFrame({"a": [20.0, 50.0, 50.0, np.nan]}),
        ...     "govt_pct": pd.DataFrame({"a": [0.0, 26.0, 50.0, 10.0]}),
        ...     "foreign_pct": pd.DataFrame({"a": [75.0, 74.0, np.nan, 80.0]}),
        ...     "invst_pct": pd.DataFrame({"a": [5.0, 0.0, 4.0, 9.0]}),
        ... }
        >>> f = level_flags(lv)
        >>> f["own:govt_minor"]["a"].tolist(), f["own:mnc_mps"]["a"].tolist(), f["own:invst_any"]["a"].tolist()
        ([False, True, False, False], [True, False, False, False], [True, False, False, False])
    """
    valid = levels["ff_pct"].notna()
    g = levels["govt_pct"]
    return {
        "own:govt_minor": (g > 0) & (g < PSU_MIN) & valid,
        "own:mnc_mps": (levels["foreign_pct"] >= MNC_MPS_MIN) & valid,
        "own:invst_any": (levels["invst_pct"] >= INVST_MIN) & valid,
    }


def change_flags(changes: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """保有者構成の変化（%pt）からフラグを作る（閾値は両端を含む。変化の欠損は False）。

    Args:
        changes (dict[str, pd.DataFrame]): ``d12_promoter``・``d3_promoter``・``d12_ff``・``d12_govt``・
            ``d12_invst``・``d12_foreign`` → スコア月 × 銘柄の変化（%pt、ラグ済みの値どうしの差）。

    Returns:
        dict[str, pd.DataFrame]: ``own:prom_buy``・``own:prom_sell``・``own:prom_buy3``・``own:prom_sell3``・
        ``own:ff_up``・``own:govt_sale``・``own:invst_up``・``own:foreign_up`` → 真偽のパネル。

    Examples:
        >>> one = pd.DataFrame({"a": [1.0, -1.0, 0.5, np.nan]})
        >>> keys = ("d12_promoter", "d3_promoter", "d12_ff", "d12_govt", "d12_invst", "d12_foreign")
        >>> f = change_flags({k: one for k in keys})
        >>> f["own:prom_buy"]["a"].tolist(), f["own:prom_sell"]["a"].tolist()
        ([True, False, False, False], [False, True, False, False])
        >>> f["own:ff_up"]["a"].tolist()  # 浮動株は +2%pt 以上
        [False, False, False, False]
    """
    d12p = changes["d12_promoter"]
    d3p = changes["d3_promoter"]
    return {
        "own:prom_buy": d12p >= PROM_STEP,
        "own:prom_sell": d12p <= -PROM_STEP,
        "own:prom_buy3": d3p >= PROM_STEP,
        "own:prom_sell3": d3p <= -PROM_STEP,
        "own:ff_up": changes["d12_ff"] >= FF_UP,
        "own:govt_sale": changes["d12_govt"] <= GOVT_SALE,
        "own:invst_up": changes["d12_invst"] >= INVST_UP,
        "own:foreign_up": changes["d12_foreign"] >= FOREIGN_UP,
    }


def top_share_flag(
    x: pd.DataFrame, members: pd.DataFrame, share: float = RRI_TOP_SHARE
) -> pd.DataFrame:
    """各月、構成銘柄のうち値が正の銘柄の中で、上位 ``share`` に入るかを返す。

    順位は月ごとの横断面の中央順位パーセンタイル ``(rank − 0.5) / N``（同順位は平均順位）で、
    ``1 − share`` 以上を上位とする。値が 0・欠損の銘柄と構成外の銘柄は順位に入れず、False。

    Args:
        x (pd.DataFrame): スコア月 × 銘柄の値（例: RRI）。
        members (pd.DataFrame): スコア月 × 銘柄の構成フラグ。
        share (float): 上位の割合。

    Returns:
        pd.DataFrame: ``x`` と同じ形の真偽。

    Examples:
        >>> x = pd.DataFrame([[0.0, 10.0, 20.0, 30.0, 99.0]], columns=list("abcde"))
        >>> m = pd.DataFrame([[True, True, True, True, False]], columns=list("abcde"))
        >>> top_share_flag(x, m).iloc[0].tolist()  # e は構成外、a は 0 なので順位に入らない
        [False, False, False, True, False]
    """
    m = members.reindex(index=x.index, columns=x.columns).fillna(False).astype(bool)
    pos = x.where(m & (x > 0))
    r = pos.rank(axis=1, method="average")
    n = pos.notna().sum(axis=1)
    pct = r.sub(0.5).div(n.replace(0, np.nan), axis=0)
    return pct.ge(1.0 - share - _TOL)


def reprisk_flags(
    rri: pd.DataFrame, promoter: pd.DataFrame, members: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """RepRisk のフラグ（上位 1/3、と支配株主ありとの掛け合わせ）。

    Args:
        rri (pd.DataFrame): スコア月 × 銘柄の RRI（ファイル ``t`` = 月 ``t`` の末の値）。
        promoter (pd.DataFrame): スコア月 × 銘柄のプロモーター持分（%、ラグ済み）。
        members (pd.DataFrame): スコア月 × 銘柄の構成フラグ。

    Returns:
        dict[str, pd.DataFrame]: ``gov:reprisk_hi``（RRI > 0 の中で上位 1/3）と ``gov:reprisk_ctrl``
        （それかつプロモーター ≥ :data:`CTRL_MIN`）→ 真偽のパネル。

    Examples:
        >>> x = pd.DataFrame([[5.0, 10.0, 20.0]], columns=list("abc"))
        >>> m = pd.DataFrame([[True, True, True]], columns=list("abc"))
        >>> p = pd.DataFrame([[60.0, 60.0, 49.0]], columns=list("abc"))
        >>> f = reprisk_flags(x, p, m)
        >>> f["gov:reprisk_hi"].iloc[0].tolist(), f["gov:reprisk_ctrl"].iloc[0].tolist()
        ([False, False, True], [False, False, False])
    """
    hi = top_share_flag(rri, members)
    ctrl = hi & promoter.reindex(index=hi.index, columns=hi.columns).ge(CTRL_MIN)
    return {"gov:reprisk_hi": hi, "gov:reprisk_ctrl": ctrl}


def non_financial(flag: pd.DataFrame, sector: pd.DataFrame) -> pd.DataFrame:
    """フラグを、GICS セクターが分かっていて金融（40）でない銘柄に絞る。

    Args:
        flag (pd.DataFrame): スコア月 × 銘柄の真偽。
        sector (pd.DataFrame): スコア月 × 銘柄の GICS セクター（2 桁、月 ``t`` の値）。

    Returns:
        pd.DataFrame: ``flag`` と同じ形の真偽。

    Examples:
        >>> f = pd.DataFrame({"a": [True, True, True], "b": [False, True, True]})
        >>> s = pd.DataFrame({"a": [40.0, 20.0, np.nan], "b": [20.0, 20.0, 40.0]})
        >>> non_financial(f, s).to_numpy().tolist()
        [[False, False], [True, True], [False, False]]
    """
    s = sector.reindex(index=flag.index, columns=flag.columns)
    return flag & s.notna() & s.ne(FIN_SECTOR)


# --------------------------------------------------------------------------- データからパネルを作る
@lru_cache(maxsize=1)
def panels() -> dict[str, pd.DataFrame]:
    """全シグナルのパネルを作る（:data:`SIGNALS` の名前 → スコア月 × 銘柄）。

    第 1 ラウンドの定義が計画と同じもの（``own:psu``・``own:mnc``・``own:group``・``own:family``・``own:wide``・
    ``own:mps``（= ``own:mps_over`` > 0）・``own:churn24``・``own:govt_sale``（= ``own:d12_govt`` ≤ −1））は
    :func:`auto_research_india.common.structure.ownership_signals` をそのまま使う。プロモーターの変化は入力の
    ``d12_promoter`` / ``d3_promoter``（同じ INFOCODE のときだけ作った変化）を使う。

    Returns:
        dict[str, pd.DataFrame]: フラグは真偽、連続値は float（構成外・期間外を含んでよい。評価の側で
        ユニバースとスコア月に絞る）。

    Examples:
        >>> p = panels()  # doctest: +SKIP
        >>> p["own:psu"].dtypes.unique().tolist()  # doctest: +SKIP
        [dtype('bool')]
    """
    sh = shareholdings()
    own = ownership_signals()
    mem = data.members()
    psu = as_flag(own["own:psu"])
    mps = own["own:mps_over"] > 0
    changes = {
        k: data.alpha(f"shareholdings/{k}")
        for k in ("d12_promoter", "d3_promoter", "d12_ff", "d12_invst", "d12_foreign")
    }
    changes["d12_govt"] = own["own:d12_govt"]
    rri = data.alpha("reprisk/repr_current_rri")
    out: dict[str, pd.DataFrame] = {
        "own:psu": psu,
        "own:mnc": as_flag(own["own:mnc"]),
        "own:group": as_flag(own["own:group"]),
        "own:family": as_flag(own["own:family"]),
        "own:wide": as_flag(own["own:wide"]),
        "own:promoter_pct": sh["promoter_pct"].astype(float),
        "own:ff_pct": sh["ff_pct"].astype(float),
        "own:mps": mps,
        "own:churn24": own["own:churn24"].astype(float),
        "gov:reprisk": rri.astype(float),
        "own:psu_xfin": non_financial(psu, data.monthly("sector")),
        "own:mps_xpsu": mps & ~psu.reindex_like(mps).fillna(False).astype(bool),
    }
    out.update(level_flags(sh))
    out.update(change_flags(changes))
    out.update(reprisk_flags(rri, sh["promoter_pct"], mem))
    missing = [n for n, *_ in SIGNALS if n not in out]
    if missing:
        raise KeyError(f"パネルの無いシグナル: {missing}")
    return {n: out[n] for n, *_ in SIGNALS}


def specs() -> list[sa.Spec]:
    """s04 のシグナルを :class:`~auto_research_india.common.standalone.Spec` の一覧で返す（:data:`SIGNALS` の順）。

    Returns:
        list[sa.Spec]: 計画の 22 本と探索的な 3 本。

    Examples:
        >>> sp = specs()  # doctest: +SKIP
        >>> [(s.name, s.kind, s.sign) for s in sp][:2]  # doctest: +SKIP
        [('own:psu', 'flag', -1), ('own:govt_minor', 'flag', -1)]
    """
    p = panels()
    return [
        sa.Spec(name, FAMILY, p[name], sign=sign, kind=kind, hypothesis=hyp)
        for name, kind, sign, hyp in SIGNALS
    ]
