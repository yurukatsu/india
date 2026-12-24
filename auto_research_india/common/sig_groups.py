"""企業グループのシグナル（第 2 ラウンド s08。各シグナルを単独のロングオンリーで評価する）。

インドの上場企業の多くは、Tata・Adani・Birla・Bajaj・Mahindra などの企業グループ（創業家・持株会社が支配する
企業の集まり）に属する。グループの所属は、スコア月 ``t`` のユニバースのファイル ``data/universe/{t:%Y%m}.pkl`` の
銘柄名を、事前に作った一覧 :data:`GROUPS`（名前のトークン = 先頭一致と、明示した銘柄名）に当てて決める。
一覧は **リターンを計算する前に、銘柄名と公知のグループ構成だけで作った**（[PLAN_round2.md](../PLAN_round2.md) の
s08）。グループとして数えるのは、その月のユニバースに 2 社（発行体）以上いる月だけ。

| 名前 | 種類 | 向き | 定義 | 仮説（インドの構造） |
| --- | --- | --- | --- | --- |
| ``grp:member`` | flag | −1 | その月のユニバースに 2 社以上いる企業グループの所属 | トンネリング（グループ内取引・資金の付け替えで少数株主の価値が移る） |
| ``grp:mom1`` | rank | +1 | 同じグループの他社（同じ発行体を除く）の当月リターンの等ウェイト平均（GEMLT ``rtn`` の行 ``t``） | グループ内の情報の遅い波及 |
| ``grp:mom12`` | rank | +1 | 同じく他社の 12−1 か月リターン（月 ``t−11``〜``t−1`` の複利 = ``mom_12_1``）の等ウェイト平均 | 同上（遅い版） |
| ``grp:mom1_psu`` | rank | +1 | ``grp:mom1`` で、PSU（``own:psu`` = 1）を 1 つのグループ ``GOVT`` にまとめたもの（名前のグループにも当たる PSU は ``GOVT`` だけ） | 政府グループの波及 |
| ``grp:rel12`` | rank | −1 | 自社の ``mom_12_1`` − ``grp:mom12`` | グループ内の遅れの追いつき（探索的） |
| ``grp:mom1_xsec`` | rank | +1 | ``grp:mom1`` を、自社と GICS セクターの違うグループ企業だけで測ったもの（追加の探索的なシグナル） | グループの経路の波及のうち、業種の波及で説明できない部分 |

``grp:member`` 以外は、2 社以上のグループに属する銘柄だけに値がある（ほかは NaN）。

時点の扱い（スコア月 ``t`` の値は ``t`` の月末の引けまでに分かる情報だけ）:

- 所属: ファイル ``t`` の銘柄名（``t`` より後のファイルは読まない）。古いファイルの銘柄名は後の社名で埋められて
  いることがある（2008 年のファイルに ``JSW_ISPAT_STEEL`` = 当時は Ispat Industries）。名前が変わらずに支配株主が
  変わった銘柄と、名前が支配株主の交代より前から入っている銘柄は、:data:`WINDOWS` で所属の期間を公知の完了日の
  月に限る（買収の完了の月から / 売却の前の月まで）。
- 同じ発行体の別の銘柄（DVR・権利・組織再編の一時的な重複）は :data:`ISSUER_ALIAS` で 1 社にまとめ、他社の平均にも
  社数にも 1 社として数える。
- リターン: ``grp:mom1`` は GEMLT の月 ``t`` のリターン（月末の引けで確定）。``grp:mom12`` と ``grp:rel12`` は
  :func:`auto_research.common.features.price_features` の ``mom_12_1`` = ``P[t−1]/P[t−12] − 1``（ユニバースに
  入る前の月も日次の価格から測れる。GEMLT はユニバースの月しか無い）。
- PSU: :func:`auto_research_india.common.structure.ownership_signals` の ``own:psu``（保有者構成は 1 か月ラグ済み）。
- セクター: ``data.monthly("sector")`` の月 ``t``。

Examples:
    >>> from auto_research_india.common import sig_groups as sg
    >>> sg.match_group("TATA_MOTORS", pd.Timestamp("2015-06-30"))
    'TATA'
    >>> sg.match_group("KOTAK_MAHINDRA_BANK", pd.Timestamp("2015-06-30"))
    'KOTAK'
    >>> specs = sg.specs()  # doctest: +SKIP
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from auto_research.common import config, data
from auto_research.common.features import price_features

from . import standalone as sa
from .structure import ownership_signals

#: 系統の名前（``Spec.family``）
FAMILY: str = "group"
#: PSU をまとめたグループの名前（``grp:mom1_psu``）
GOVT: str = "GOVT"
#: グループとして数えるのに要る、その月のユニバース内の発行体の数
MIN_ISSUERS: int = 2
#: ユニバースの月次ファイル（銘柄名の出どころ）
UNIVERSE_DIR: Path = config.DATA_DIR / "universe"


class GroupDef(NamedTuple):
    """1 つの企業グループの定義。

    Attributes:
        label (str): 支配株主・持株会社などの説明。
        tokens (tuple[str, ...]): 銘柄名の先頭に一致させるトークン。
        names (tuple[str, ...]): 明示した銘柄名（トークンに当たらない傘下企業）。
    """

    label: str
    tokens: tuple[str, ...] = ()
    names: tuple[str, ...] = ()


class Window(NamedTuple):
    """所属に期間のある銘柄（支配株主の交代）。

    Attributes:
        group (str): グループのキー。
        first (str | None): 最初の月（``"YYYY-MM"``、None は制限なし）。
        last (str | None): 最後の月（同上）。
        note (str): 根拠（公知の出来事）。
    """

    group: str
    first: str | None
    last: str | None
    note: str


# --------------------------------------------------------------------------- 事前に作った一覧（リターンを見る前）
#: 企業グループ → 定義。分かれた家族（Ambani、Bajaj、Birla、Goenka、O.P. Jindal の兄弟、Raheja、Singhania、
#: Lalbhai）は別のグループにする。開発期間の途中で分かれた RPG（2010-08 に分割を公表）は、分割の前は 1 つの
#: グループとして :data:`WINDOWS` で扱う（``CESC``）。PSU の系列（SBI・ONGC など）と外資の親会社の系列は名前の
#: グループにしない（PSU は ``grp:mom1_psu`` の ``GOVT``、外資は ``own:mnc`` で扱う）。
GROUPS: dict[str, GroupDef] = {
    "TATA": GroupDef(
        "Tata Sons（タタ）",
        ("TATA_",),
        ("TITAN_COMPANY", "VOLTAS", "TRENT", "INDIAN_HOTELS_CO", "RALLIS_INDIA", "CMC", "TRF", "TRF_(NSE)"),
    ),
    "ADITYA_BIRLA": GroupDef(
        "Aditya Birla（Kumar Mangalam Birla）",
        ("ADITYA_BIRLA_",),
        ("HINDALCO_INDUSTRIES", "GRASIM_INDUSTRIES", "ULTRATECH_CEMENT", "IDEA_CELLULAR", "IDEA_CELLULAR_LTD",
         "VODAFONE_IDEA", "VODAFONE_IDEA_RIGHT"),
    ),
    "BK_BIRLA": GroupDef("B.K. Birla", (), ("CENTURY_TEXTILES_&_IND", "KESORAM_INDUSTRIES")),
    "CK_BIRLA": GroupDef(
        "C.K. Birla", (), ("ORIENT_PAPER_INDUSTRIES", "ORIENT_CEMENT", "ORIENT_ELECTRIC", "BIRLASOFT")
    ),
    "ADANI": GroupDef("Adani（Gautam Adani）", ("ADANI_",)),
    "BAJAJ": GroupDef(
        "Bajaj（Rahul / Shekhar Bajaj、Bajaj Holdings）",
        (),
        ("BAJAJ_AUTO", "BAJAJ_FINANCE", "BAJAJ_FINSERV", "BAJAJ_HLDGS_&_INVESTMENT", "BAJAJ_ELECTRICALS",
         "MAHARASHTRA_SCOOTERS"),
    ),
    "BAJAJ_SHISHIR": GroupDef(
        "Bajaj（Shishir / Kushagra Bajaj）", (), ("BAJAJ_HINDUSTHAN", "BAJAJ_CORP", "BAJAJ_CONSUMER_CARE")
    ),
    "MAHINDRA": GroupDef("Mahindra & Mahindra", ("MAHINDRA_", "M_&_M_"), ("TECH_MAHINDRA",)),
    "GODREJ": GroupDef("Godrej", ("GODREJ_",)),
    "JSW": GroupDef("JSW（Sajjan Jindal）", ("JSW_",), ("JINDAL_SOUTH_WEST",)),
    "JINDAL_STAINLESS": GroupDef(
        "Jindal Stainless（Ratan Jindal、O.P. Jindal 家）", (), ("JINDAL_STAINLESS", "JINDAL_STAINLESS_HISAR")
    ),
    "VEDANTA": GroupDef("Vedanta（Anil Agarwal）", ("VEDANTA", "STERLITE_")),
    "MURUGAPPA": GroupDef(
        "Murugappa",
        ("CHOLAMANDALAM_",),
        ("TI_FINANCIAL_HOLDINGS", "TUBE_INVESTMENT_(NEW)", "COROMANDEL_INTERNATIONAL", "CARBORUNDUM_UNIVERSAL",
         "E.I.D._PARRY_(INDIA)"),
    ),
    "TVS": GroupDef(
        "TVS（T V Sundram Iyengar 家）", ("TVS_",), ("SUNDARAM_CLAYTON", "SUNDRAM_FASTENERS", "SUNDARAM_FINANCE")
    ),
    "HINDUJA": GroupDef(
        "Hinduja",
        ("HINDUJA_",),
        ("ASHOK_LEYLAND", "INDUSIND_BANK", "GULF_OIL_CORP", "GULF_OIL_CORP_(NSE)", "GULF_OIL_LUBRICANT_INDIA"),
    ),
    "KOTAK": GroupDef("Kotak（Uday Kotak）", ("KOTAK_",)),
    "HDFC": GroupDef("HDFC（Housing Development Finance Corp）", ("HDFC_",), ("HOUSING_DEV_FINANCE_CORP", "GRUH_FINANCE")),
    "ICICI": GroupDef("ICICI Bank", ("ICICI_",)),
    "BHARTI": GroupDef("Bharti（Sunil Mittal）", ("BHARTI_",), ("INDUS_TOWERS",)),
    "PIRAMAL": GroupDef("Piramal（Ajay Piramal）", ("PIRAMAL_",)),
    "TORRENT": GroupDef("Torrent（Mehta 家）", ("TORRENT_",)),
    "MAX": GroupDef("Max（Analjit Singh）", (), ("MAX_FINANCIAL_SERVICES", "MAX_INDIA_(NEW)")),
    "SHRIRAM": GroupDef("Shriram（チェンナイ）", ("SHRIRAM_",)),
    "MUTHOOT": GroupDef("Muthoot", ("MUTHOOT_",)),
    "ESSAR": GroupDef("Essar（Ruia）", ("ESSAR_",)),
    "GMR": GroupDef("GMR", ("GMR_",)),
    "JAYPEE": GroupDef("Jaypee（Gaur）", ("JAIPRAKASH_",)),
    "DLF": GroupDef("DLF（K.P. Singh）", (), ("DLF",)),
    "RPSG": GroupDef(
        "RP-Sanjiv Goenka",
        (),
        ("CESC_VENTURES", "SPENCER`S_RETAIL", "PHILLIPS_CARBON_BLACK", "SAREGAMA_INDIA"),
    ),
    "RPG": GroupDef(
        "RPG（Harsh Goenka。2010 年の分割の前は R.P. Goenka の RPG 全体）",
        (),
        ("CEAT", "KEC_INTERNATIONAL", "ZENSAR_TECHNOLOGIES"),
    ),
    "WADIA": GroupDef("Wadia", (), ("BOMBAY_DYEING_&_MFG_CO", "BOMBAY_BURMAH_TRADING", "BRITANNIA_INDUSTRIES")),
    "KIRLOSKAR": GroupDef("Kirloskar", ("KIRLOSKAR_",)),
    "LT": GroupDef("Larsen & Toubro", ("LARSEN_", "L&T_", "L_AND_T_")),
    "RIL": GroupDef(
        "Reliance Industries（Mukesh Ambani）",
        (),
        ("RELIANCE_INDUSTRIES", "RELIANCE_INDUS_INFRA", "RELIANCE_PETROLEUM"),
    ),
    "ADAG": GroupDef(
        "Reliance ADAG（Anil Ambani）",
        (),
        ("RELIANCE_CAPITAL", "RELIANCE_COMMUNICATION", "RELIANCE_INFRASTRUCTURE", "RELIANCE_POWER",
         "RELIANCE_NATURAL_RESOURC", "RELIANCE_MEDIAWORKS"),
    ),
    "ZYDUS": GroupDef("Zydus / Cadila（Patel 家）", ("CADILA_", "ZYDUS_")),
    "EMAMI": GroupDef("Emami", (), ("EMAMI", "ZANDU_PHARMACEUTICAL_WOR")),
    "DALMIA": GroupDef("Dalmia Bharat", (), ("DALMIA_BHARAT", "DALMIA_BHARAT_SUGAR_IND", "ODCL")),
    "ESSEL": GroupDef("Essel（Subhash Chandra の Goel 家）", ("ZEE_",), ("DISH_TV_INDIA", "SITI_NETWORKS")),
    "KALYANI": GroupDef(
        "Kalyani（Baba Kalyani）", (), ("BHARAT_FORGE", "BF_UTILITIES", "BF_UTILITIES_(NSE)", "KALYANI_STEELS")
    ),
    "UB": GroupDef(
        "UB（Vijay Mallya）",
        (),
        ("UNITED_BREWERIES", "UNITED_BREWERIES_HLDGS", "UNITED_BREWERIE_HLD(NSE)", "KINGFISHER_AIRLINES"),
    ),
    "SINGH_RHC": GroupDef("Malvinder / Shivinder Singh（RHC Holding）", (), ("RELIGARE_ENTERPRISES",)),
    "ILFS": GroupDef("IL&FS", ("IL&FS_", "IL_&_FS_"), ("NOIDA_TOLL_BRIDGE_CO",)),
    "INDIABULLS": GroupDef("Indiabulls（Sameer Gehlaut）", ("INDIABULLS_",), ("DHANI_SERVICES",)),
    "FUTURE": GroupDef("Future（Kishore Biyani）", ("FUTURE_",)),
    "JUBILANT": GroupDef("Jubilant Bhartia", ("JUBILANT_",)),
    "INOX": GroupDef(
        "INOX（Jain 家）", ("INOX_",), ("GUJARAT_FLUOROCHEMICALS", "GFL", "GUJARAT_FLUORO_(NEW)")
    ),
    "K_RAHEJA": GroupDef(
        "K Raheja Corp（Chandru Raheja）", (), ("SHOPPERS_STOP", "CHALET_HOTELS", "MINDSPACE_BUSINESS_REIT")
    ),
    "RAJAN_RAHEJA": GroupDef(
        "Rajan Raheja", (), ("PRISM_CEMENT", "PRISM_JOHNSON", "HATHWAY_CABLES_&_DATACOM")
    ),
    "JK_ORG": GroupDef(
        "JK Organisation（Hari Shankar Singhania）", (), ("J.K._LAKSHMI_CEMENT", "JK_TYRE_&_INDUSTRIES")
    ),
    "LALBHAI": GroupDef("Lalbhai（Sanjay Lalbhai）", (), ("ARVIND", "ARVIND_FASHIONS")),
    "WILLIAMSON_MAGOR": GroupDef(
        "Williamson Magor（B.M. Khaitan）", (), ("MCLEOD_RUSSEL_INDIA", "EVEREADY_INDUSTRIES")
    ),
    "ADVENTZ": GroupDef(
        "Adventz（Saroj Poddar、K.K. Birla 系）",
        ("ZUARI_", "TEXMACO"),
        ("CHAMBAL_FERT_&_CHEM",),
    ),
    "NETWORK18": GroupDef("Network18（Raghav Bahl）", (), ("TELEVISION_EIGHTEEN", "NETWORK_18_MEDIA_&_INV")),
    "HCL": GroupDef("HCL（Shiv Nadar）", ("HCL_", "HCL-")),
    "BIOCON": GroupDef("Biocon（Kiran Mazumdar-Shaw）", (), ("BIOCON_LTD", "SYNGENE_INTERNATIONAL")),
    "SUN_PHARMA": GroupDef("Sun Pharma（Dilip Shanghvi）", ("SUN_PHARMA",)),
    "STRIDES": GroupDef(
        "Strides（Arun Kumar）",
        ("STRIDES_", "SEQUENT_SCIENTIFIC"),
        ("SOLARA_ACTIVE_PHARMA",),
    ),
    "UPL": GroupDef("UPL（Shroff 家）", (), ("UPL", "ADVANTA")),
    "AARTI": GroupDef("Aarti", ("AARTI_",)),
    "AMTEK": GroupDef("Amtek（Arvind Dham）", (), ("AMTEK_AUTO", "CASTEX_TECHNOLOGIES")),
    "GTL": GroupDef("GTL（Manoj Tirodkar）", ("GTL_",)),
    "GAMMON": GroupDef("Gammon（Abhijit Rajan）", ("GAMMON_",)),
    "ELECTROSTEEL": GroupDef("Electrosteel（Kejriwal 家）", ("ELECTROSTEEL_",)),
    "WELSPUN": GroupDef("Welspun（B.K. Goenka）", ("WELSPUN_",)),
    "FINOLEX": GroupDef("Finolex（Chhabria 家）", ("FINOLEX_",)),
    "TRIVENI": GroupDef("Triveni（Sawhney 家）", ("TRIVENI_",)),
    "SINTEX": GroupDef("Sintex（Patel 家）", ("SINTEX_",)),
    "REI": GroupDef("REI（Sanjay Jhunjhunwala）", (), ("REI_AGRO", "REI_SIX_TEN_RETAIL")),
    "RJ_CORP": GroupDef("RJ Corp（Ravi Jaipuria）", (), ("VARUN_BEVERAGES", "DEVYANI_INTERNATIONAL")),
    "IDFC": GroupDef("IDFC", ("IDFC",)),
    "IIFL": GroupDef("IIFL（Nirmal Jain）", ("IIFL_",)),
    "PTC": GroupDef("PTC India", ("PTC_",)),
    "NIIT": GroupDef("NIIT（Rajendra Pawar / Vijay Thadani）", (), ("NIIT",)),
    "FT": GroupDef("Financial Technologies（Jignesh Shah）", (), ("FINANCIAL_TECHN_(INDIA)",)),
    "BSE": GroupDef("BSE", (), ("BOMBAY_STOCK_EXCHANGE", "CENTRAL_DEPOSITORY")),
    "MAFATLAL": GroupDef("Arvind Mafatlal", (), ("NAVIN_FLUORINE_INTL", "NOCIL")),
    "NIRMA": GroupDef("Nirma（Karsanbhai Patel）", (), ("NIRMA", "NUVOCO_VISTAS")),
}  # fmt: skip

#: 期間を限った所属（名前が変わらずに支配株主が変わった / 名前が交代より前のファイルに入っている）。
#: ここに載せた銘柄名は、期間の外ではどのグループにも属さない。完了の月が曖昧なものは遅い側に寄せた。
WINDOWS: dict[str, tuple[Window, ...]] = {
    "JSW_ISPAT_STEEL": (Window("JSW", "2011-01", None, "JSW Steel が Ispat Industries の支配権を取得（2010-12 合意）"),),
    "SATYAM_COMPUTER_SERVICES": (Window("MAHINDRA", "2009-05", None, "Tech Mahindra が Satyam を取得（2009-05 割当）"),),
    "CAIRN_INDIA": (Window("VEDANTA", "2011-12", None, "Vedanta が Cairn Energy から過半を取得（2011-12 完了）"),),
    "CG_POWER_&_INDUSTRIAL": (Window("MURUGAPPA", "2020-11", None, "Tube Investments（Murugappa）が取得（2020-11 完了）"),),
    "MINDTREE": (Window("LT", "2019-07", None, "L&T が支配権を取得（2019-07）"),),
    "JUST_DIAL": (Window("RIL", "2021-09", None, "Reliance Retail Ventures が取得（2021-09 完了）"),),
    "TV18_BROADCAST": (
        Window("NETWORK18", None, "2014-06", "Network18（Raghav Bahl）の傘下"),
        Window("RIL", "2014-07", None, "RIL が Network18 の支配権を取得（2014-07 完了）"),
    ),
    "UNITED_SPIRITS": (Window("UB", None, "2014-06", "Diageo が過半を取得（2014-07）するまで UB"),),
    "RANBAXY_LABORATORIES": (Window("SINGH_RHC", None, "2008-10", "第一三共への売却（2008-11 完了）まで"),),
    "FORTIS_HEALTHCARE": (Window("SINGH_RHC", None, "2017-12", "担保の処分で創業家の持分が消える（2017-12）まで"),),
    "NIIT_TECHNOLOGIES": (Window("NIIT", None, "2019-04", "Baring PE への売却（2019-05 以降）まで"),),
    "FIRSTSOURCE_SOLUTIONS": (
        Window("ICICI", None, "2012-09", "ICICI Bank がプロモーター（ICICI OneSource）"),
        Window("RPSG", "2013-06", None, "RP-Sanjiv Goenka が ICICI Bank の持分を取得（2012〜13）"),
    ),
    "IL&FS_ENGR_AND_CONSTR_CO": (Window("ILFS", "2009-10", None, "旧 Maytas Infra。IL&FS が 2009 年に取得"),),
    "ESSEL_PROPACK": (Window("ESSEL", None, "2019-07", "Blackstone への売却（2019-08）まで"),),
    "MULTI_CMDTY_EXCH_INDIA": (Window("FT", None, "2014-06", "Financial Technologies の持分売却（2014）まで"),),
    "CESC": (
        Window("RPG", None, "2010-07", "R.P. Goenka の RPG の兄弟への分割の公表（2010-08）まで KEC と同じグループ（検証で追加）"),
        Window("RPSG", "2010-08", None, "分割で Sanjiv Goenka の側に（2010-08 に公表、RP-Sanjiv Goenka）"),
    ),
}  # fmt: skip

#: トークンや似た名前に当たるが、どのグループにも入れない銘柄名（理由）
EXCLUDE: dict[str, str] = {
    "MAHINDRA_CIE_AUTOMOTIVE": "CIE Automotive（スペイン）が支配。M&M は少数持分の共同プロモーター",
    "MAX_HEALTHCARE_INSTITUTE": "2020 年の Radiant との合併後は KKR / Abhay Soi が支配（Max は名前だけ）",
    "JINDAL_STEEL_&_POWER": "Naveen Jindal（O.P. Jindal 家の別の兄弟が別に経営）。ユニバースに傘下の他社なし",
    "JINDAL_SAW": "Prithviraj Jindal（同上）。ユニバースに傘下の他社なし",
    "JINDAL_POLY_FILMS": "B.C. Jindal（O.P. Jindal 家とは別の家族）",
    "CUMMINS_INDIA_KIRLOSKAR": "Cummins Inc. の子会社（Kirloskar は名前の名残）",
}

#: 同じ発行体の別の銘柄 → 代表の銘柄名（DVR・権利・組織再編で同じ月に 2 つの BID がある）
ISSUER_ALIAS: dict[str, str] = {
    "TATA_MOTORS_A": "TATA_MOTORS",
    "VODAFONE_IDEA_RIGHT": "VODAFONE_IDEA",
    "ODCL": "DALMIA_BHARAT",
}

#: シグナルの定義（名前、種類、向き、仮説）。``grp:mom1_xsec`` は計画に無い追加の探索的なシグナル
SIGNALS: list[tuple[str, str, int, str]] = [
    ("grp:member", "flag", -1, "トンネリング（企業グループの傘下は、グループ内取引・資金の付け替えで少数株主の価値が移る）"),
    ("grp:mom1", "rank", 1, "グループ内の情報の遅い波及（同じグループの他社の当月リターン）"),
    ("grp:mom12", "rank", 1, "グループ内の情報の遅い波及（遅い版: 他社の 12−1 か月リターン）"),
    ("grp:mom1_psu", "rank", 1, "政府グループの波及（PSU を 1 つのグループとみなす）"),
    ("grp:rel12", "rank", -1, "グループ内の遅れの追いつき（探索的）"),
    (
        "grp:mom1_xsec",
        "rank",
        1,
        "（探索的）グループの経路の波及のうち業種の波及で説明できない部分（セクターの違うグループ企業だけで測る）",
    ),
]  # fmt: skip


def _build_name_index() -> dict[str, str]:
    """明示した銘柄名 → グループの辞書を作る（2 つのグループに載った名前は誤り）。

    Returns:
        dict[str, str]: 銘柄名 → グループのキー。

    Raises:
        ValueError: 同じ名前が 2 つのグループに明示されているとき。
    """
    out: dict[str, str] = {}
    for g, d in GROUPS.items():
        for n in d.names:
            if n in out and out[n] != g:
                raise ValueError(f"{n} が {out[n]} と {g} の両方に明示されている")
            out[n] = g
    return out


_NAME_TO_GROUP: dict[str, str] = _build_name_index()


def _month_end(ym: str | None) -> pd.Timestamp | None:
    """``"YYYY-MM"`` を月末の日付にする。

    Args:
        ym (str | None): 年月。

    Returns:
        pd.Timestamp | None: 月末（None はそのまま）。

    Examples:
        >>> _month_end("2020-02")
        Timestamp('2020-02-29 00:00:00')
    """
    return None if ym is None else pd.Timestamp(ym) + pd.offsets.MonthEnd(0)


def _in_window(month: pd.Timestamp, first: str | None, last: str | None) -> bool:
    """スコア月が所属の期間に入るか（両端を含む）。

    Args:
        month (pd.Timestamp): スコア月（月末）。
        first (str | None): 最初の月。
        last (str | None): 最後の月。

    Returns:
        bool: 期間に入れば True。

    Examples:
        >>> _in_window(pd.Timestamp("2011-01-31"), "2011-01", None)
        True
        >>> _in_window(pd.Timestamp("2010-12-31"), "2011-01", None)
        False
    """
    a, b = _month_end(first), _month_end(last)
    return (a is None or month >= a) and (b is None or month <= b)


def token_groups(name: str) -> list[str]:
    """銘柄名がトークン（先頭一致）で当たるグループの一覧。

    Args:
        name (str): 銘柄名。

    Returns:
        list[str]: グループのキー（ふつうは 0 か 1 個）。

    Examples:
        >>> token_groups("ADANI_POWER")
        ['ADANI']
        >>> token_groups("CUMMINS_INDIA_KIRLOSKAR")
        []
    """
    return [g for g, d in GROUPS.items() if any(name.startswith(t) for t in d.tokens)]


def match_group(name: str, month: pd.Timestamp) -> str | None:
    """銘柄名とスコア月から企業グループを決める。

    優先の順: :data:`WINDOWS`（期間の外は所属なし）→ :data:`EXCLUDE` → 明示した銘柄名 → トークン（先頭一致）。

    Args:
        name (str): その月のユニバースのファイルの銘柄名。
        month (pd.Timestamp): スコア月（月末）。

    Returns:
        str | None: グループのキー（所属なしは None）。

    Raises:
        ValueError: トークンが 2 つのグループに当たるとき（一覧の誤り）。

    Examples:
        >>> match_group("RELIANCE_POWER", pd.Timestamp("2015-06-30"))
        'ADAG'
        >>> match_group("JSW_ISPAT_STEEL", pd.Timestamp("2009-06-30")) is None
        True
        >>> match_group("TV18_BROADCAST", pd.Timestamp("2016-06-30"))
        'RIL'
    """
    name = str(name).strip()
    if name in WINDOWS:
        for w in WINDOWS[name]:
            if _in_window(month, w.first, w.last):
                return w.group
        return None
    if name in EXCLUDE:
        return None
    if name in _NAME_TO_GROUP:
        return _NAME_TO_GROUP[name]
    hits = token_groups(name)
    if len(hits) > 1:
        raise ValueError(f"{name} がトークンで {hits} に当たる")
    return hits[0] if hits else None


def issuer_of(name: str) -> str:
    """発行体のキー（同じ発行体の別の銘柄は代表の名前にまとめる）。

    Args:
        name (str): 銘柄名。

    Returns:
        str: 発行体のキー。

    Examples:
        >>> issuer_of("TATA_MOTORS_A")
        'TATA_MOTORS'
        >>> issuer_of("INFOSYS")
        'INFOSYS'
    """
    name = str(name).strip()
    return ISSUER_ALIAS.get(name, name)


# --------------------------------------------------------------------------- 所属の表
@lru_cache(maxsize=1)
def universe_names() -> pd.DataFrame:
    """各スコア月のユニバースの銘柄名（``data/universe/YYYYMM.pkl``、最終スコア月までのファイルだけ）。

    Returns:
        pd.DataFrame: 列 ``month``（月末）・``bid``・``name``。

    Examples:
        >>> names = universe_names()  # doctest: +SKIP
        >>> names["month"].max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    last = int(f"{config.last_score_month():%Y%m}")
    frames = []
    for path in sorted(UNIVERSE_DIR.glob("*.pkl")):
        if not path.stem.isdigit() or int(path.stem) > last:
            continue
        df = pd.read_pickle(path)[["yyyymm", "bid", "name"]]
        frames.append(df[df["yyyymm"] <= last])
    out = pd.concat(frames, ignore_index=True)
    out["month"] = pd.to_datetime(
        out["yyyymm"].astype(str), format="%Y%m"
    ) + pd.offsets.MonthEnd(0)
    out["name"] = out["name"].astype(str).str.strip()
    return out[["month", "bid", "name"]].reset_index(drop=True)


def assign_groups(names: pd.DataFrame) -> pd.DataFrame:
    """銘柄名の表に、グループと発行体のキーを付ける。

    Args:
        names (pd.DataFrame): 列 ``month``・``bid``・``name``（:func:`universe_names`）。

    Returns:
        pd.DataFrame: 列 ``month``・``bid``・``name``・``group``（所属なしは NaN）・``issuer``。

    Examples:
        >>> df = pd.DataFrame({"month": [pd.Timestamp("2015-06-30")] * 2, "bid": ["a", "b"],
        ...                    "name": ["TATA_STEEL", "INFOSYS"]})
        >>> assign_groups(df)["group"].tolist()
        ['TATA', nan]
    """
    uniq = names[["month", "name"]].drop_duplicates()
    groups = [match_group(n, m) for n, m in zip(uniq["name"], uniq["month"])]
    uniq = uniq.assign(group=[np.nan if g is None else g for g in groups])
    out = names.merge(uniq, on=["month", "name"], how="left")
    out["issuer"] = out["name"].map(issuer_of)
    return out


def qualify(
    memb: pd.DataFrame, group_col: str = "group", min_issuers: int = MIN_ISSUERS
) -> pd.DataFrame:
    """その月にユニバース内の発行体が ``min_issuers`` 以上いるグループの行だけを残す。

    Args:
        memb (pd.DataFrame): :func:`assign_groups` の表（構成銘柄の行だけ）。
        group_col (str): グループの列。
        min_issuers (int): 要る発行体の数。

    Returns:
        pd.DataFrame: 残した行（列はそのまま）。

    Examples:
        >>> df = pd.DataFrame({"month": [1, 1, 1, 1], "bid": list("abcd"), "group": ["G", "G", "H", "H"],
        ...                    "issuer": ["x", "y", "z", "z"]})
        >>> qualify(df)["bid"].tolist()
        ['a', 'b']
    """
    m = memb.dropna(subset=[group_col])
    n = m.groupby(["month", group_col])["issuer"].transform("nunique")
    return m[n >= min_issuers]


def _lookup(panel: pd.DataFrame, months: pd.Series, bids: pd.Series) -> np.ndarray:
    """パネルから (月, 銘柄) の値を取り出す（無い組は NaN）。

    Args:
        panel (pd.DataFrame): 月末 × 銘柄。
        months (pd.Series): 月。
        bids (pd.Series): 銘柄。

    Returns:
        np.ndarray: 値。

    Examples:
        >>> p = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
        >>> _lookup(p, pd.Series(pd.to_datetime(["2020-02-29", "2020-03-31"])), pd.Series(["a", "a"])).tolist()
        [2.0, nan]
    """
    ri = panel.index.get_indexer(pd.DatetimeIndex(months))
    ci = panel.columns.get_indexer(pd.Index(bids))
    arr = panel.to_numpy(dtype=float)
    ok = (ri >= 0) & (ci >= 0)
    out = np.full(len(ri), np.nan)
    out[ok] = arr[ri[ok], ci[ok]]
    return out


def peer_mean(
    memb: pd.DataFrame,
    values: pd.DataFrame,
    group_col: str = "group",
    sector: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """同じグループの他の発行体の値の等ウェイト平均（同じ月の値だけを使う）。

    発行体の値は、その発行体の銘柄（BID）の値の平均。自社と同じ発行体は除く。``sector`` を渡すと、自社と同じ
    セクターの発行体も除く（セクターの欠損した発行体は、自社なら NaN、他社なら平均に入れない）。他の発行体に
    値が 1 つも無ければ NaN。

    Args:
        memb (pd.DataFrame): :func:`qualify` 済みの表（列 ``month``・``bid``・``group_col``・``issuer``）。
        values (pd.DataFrame): 月末 × 銘柄の値（例: 月 ``t`` のリターン）。
        group_col (str): グループの列。
        sector (pd.DataFrame | None): 月末 × 銘柄のセクター（None なら除かない）。

    Returns:
        pd.DataFrame: 月末 × 銘柄の他社の平均（``memb`` に無い組は列ごと無い / NaN）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> memb = pd.DataFrame({"month": idx.repeat(3), "bid": ["a", "b", "c"], "group": ["G"] * 3,
        ...                      "issuer": ["a", "b", "c"]})
        >>> vals = pd.DataFrame({"a": [0.1], "b": [0.2], "c": [0.6]}, index=idx)
        >>> peer_mean(memb, vals).iloc[0].round(2).tolist()
        [0.4, 0.35, 0.15]
    """
    keys = ["month", group_col, "issuer"]
    m = memb[["month", "bid", group_col, "issuer"]].copy()
    m["x"] = _lookup(values, m["month"], m["bid"])
    if sector is not None:
        m["sector"] = _lookup(sector, m["month"], m["bid"])
    agg = {"x": ("x", "mean")}
    if sector is not None:
        agg["sector"] = ("sector", "first")
    iss = m.groupby(keys, as_index=False).agg(**agg)
    ok = iss["x"].notna()
    if sector is not None:
        # セクターの分からない他社は「別のセクター」と確かめられないので数えない
        ok &= iss["sector"].notna()
    iss["ok"] = ok.astype(float)
    iss["x0"] = iss["x"].where(ok, 0.0)
    tot = iss.groupby(["month", group_col])[["x0", "ok"]].transform("sum")
    if sector is None:
        s_sum, s_cnt = tot["x0"] - iss["x0"], tot["ok"] - iss["ok"]
    else:
        same = iss.groupby(["month", group_col, "sector"])[["x0", "ok"]].transform(
            "sum"
        )
        s_sum, s_cnt = tot["x0"] - same["x0"], tot["ok"] - same["ok"]
    iss["peer"] = (s_sum / s_cnt).where(s_cnt >= 1)
    m = m.merge(iss[keys + ["peer"]], on=keys, how="left")
    out = m.pivot(index="month", columns="bid", values="peer")
    out.index.name, out.columns.name = None, None
    return out.astype(float)


def flag_panel(memb: pd.DataFrame) -> pd.DataFrame:
    """表の行（月, 銘柄）を真にした真偽のパネル。

    Args:
        memb (pd.DataFrame): 列 ``month``・``bid`` の表。

    Returns:
        pd.DataFrame: 月末 × 銘柄の bool（表に無い組は False）。

    Examples:
        >>> df = pd.DataFrame({"month": pd.to_datetime(["2020-01-31"]), "bid": ["a"]})
        >>> flag_panel(df).iloc[0, 0]
        True
    """
    p = memb.assign(v=True).pivot_table(
        index="month", columns="bid", values="v", aggfunc="any"
    )
    p.index.name, p.columns.name = None, None
    return p.fillna(False).astype(bool)


def govt_membership(memb: pd.DataFrame, psu: pd.DataFrame) -> pd.DataFrame:
    """PSU を 1 つのグループ :data:`GOVT` にした所属の表（名前のグループにも当たる PSU は GOVT だけ）。

    Args:
        memb (pd.DataFrame): :func:`assign_groups` の表（所属なしの行も含む）。
        psu (pd.DataFrame): 月末 × 銘柄の PSU フラグ（1 = PSU。欠損は PSU でない）。

    Returns:
        pd.DataFrame: ``group`` を置き換えた表。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> memb = pd.DataFrame({"month": idx.repeat(2), "bid": ["a", "b"], "group": ["TATA", np.nan],
        ...                      "issuer": ["a", "b"]})
        >>> govt_membership(memb, pd.DataFrame({"a": [1.0], "b": [1.0]}, index=idx))["group"].tolist()
        ['GOVT', 'GOVT']
    """
    is_psu = _lookup(psu, memb["month"], memb["bid"]) == 1
    out = memb.copy()
    out["group"] = out["group"].astype(object)
    out.loc[is_psu, "group"] = GOVT
    return out


# --------------------------------------------------------------------------- シグナル
@lru_cache(maxsize=1)
def group_signals() -> dict[str, pd.DataFrame]:
    """企業グループのシグナル（モジュールの docstring の表）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄（``grp:member`` は bool、ほかは float）。

    Examples:
        >>> sig = group_signals()  # doctest: +SKIP
        >>> sorted(sig)[:2]  # doctest: +SKIP
        ['grp:member', 'grp:mom1']
    """
    memb = assign_groups(universe_names())
    named = qualify(memb)
    rtn = data.returns("rtn")
    mom12 = price_features()["mom_12_1"]
    govt = qualify(govt_membership(memb, ownership_signals()["own:psu"]))
    out: dict[str, pd.DataFrame] = {
        "grp:member": flag_panel(named),
        "grp:mom1": peer_mean(named, rtn),
        "grp:mom12": peer_mean(named, mom12),
        "grp:mom1_psu": peer_mean(govt, rtn),
        "grp:mom1_xsec": peer_mean(named, rtn, sector=data.monthly("sector")),
    }
    g12 = out["grp:mom12"]
    out["grp:rel12"] = mom12.reindex(index=g12.index, columns=g12.columns) - g12
    return out


def specs() -> list[sa.Spec]:
    """s08 の評価に渡すシグナルの一覧。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順。

    Examples:
        >>> [s.name for s in specs()][:2]  # doctest: +SKIP
        ['grp:member', 'grp:mom1']
    """
    sig = group_signals()
    return [
        sa.Spec(name, FAMILY, sig[name], sign=sign, kind=kind, hypothesis=hyp)
        for name, kind, sign, hyp in SIGNALS
    ]


# --------------------------------------------------------------------------- 一覧の確認（リターンを使わない）
def window_note(name: str) -> str:
    """期間を限った銘柄の注記（``group first〜last``）。

    Args:
        name (str): 銘柄名。

    Returns:
        str: 注記（期間の限定が無ければ空文字）。

    Examples:
        >>> window_note("MINDTREE")
        'LT 2019-07〜'
    """
    ws = WINDOWS.get(name, ())
    return "; ".join(f"{w.group} {w.first or ''}〜{w.last or ''}" for w in ws)


def explicit_names() -> set[str]:
    """一覧に明示した銘柄名（:data:`GROUPS`・:data:`WINDOWS`・:data:`EXCLUDE`・:data:`ISSUER_ALIAS`）。

    Returns:
        set[str]: 銘柄名。

    Examples:
        >>> "TITAN_COMPANY" in explicit_names()
        True
    """
    out = set(_NAME_TO_GROUP) | set(WINDOWS) | set(EXCLUDE)
    return out | set(ISSUER_ALIAS) | set(ISSUER_ALIAS.values())


def mapping_table() -> pd.DataFrame:
    """グループごとに、所属した銘柄名と期間（ユニバース内の月）を返す（リターンは使わない）。

    Returns:
        pd.DataFrame: 列 ``group``・``label``・``name``・``bid``・``first``・``last``・``n_months``
        （所属した月数）・``n_qualified``（2 社以上のグループだった月数）・``n_dev_qualified``（そのうち
        開発期間）・``window``（期間の限定）。

    Examples:
        >>> t = mapping_table()  # doctest: +SKIP
        >>> t.loc[t["group"] == "TATA", "name"].head(3).tolist()  # doctest: +SKIP
    """
    memb = assign_groups(universe_names()).dropna(subset=["group"])
    q = qualify(memb)
    qk = set(zip(q["month"], q["bid"]))
    memb = memb.assign(
        qualified=[(m, b) in qk for m, b in zip(memb["month"], memb["bid"])]
    )
    dev = memb["month"].between(config.EVAL_START, config.DEV_END)
    memb = memb.assign(dev_qualified=memb["qualified"] & dev)
    t = (
        memb.groupby(["group", "name", "bid"])
        .agg(
            first=("month", "min"),
            last=("month", "max"),
            n_months=("month", "size"),
            n_qualified=("qualified", "sum"),
            n_dev_qualified=("dev_qualified", "sum"),
        )
        .reset_index()
    )
    t["label"] = t["group"].map(lambda g: GROUPS[g].label)
    t["window"] = t["name"].map(window_note)
    cols = ["group", "label", "name", "bid", "first", "last", "n_months", "n_qualified"]
    return t[cols + ["n_dev_qualified", "window"]].sort_values(
        ["group", "first", "name"]
    )


def mapping_markdown(table: pd.DataFrame | None = None) -> str:
    """:func:`mapping_table` を README 用の Markdown の表にする（1 行 1 グループ）。

    Args:
        table (pd.DataFrame | None): :func:`mapping_table` の表（None なら作る）。

    Returns:
        str: Markdown の表。

    Examples:
        >>> print(mapping_markdown())  # doctest: +SKIP
    """
    t = mapping_table() if table is None else table
    lines = [
        "| グループ | 支配株主など | トークン（先頭一致） | 所属した銘柄名（ユニバース内の所属の期間） | 2 社以上の月（開発期間） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for g, d in GROUPS.items():
        rows = t[t["group"] == g]
        items = []
        for _, r in rows.iterrows():
            span = f"{r['first']:%Y-%m}〜{r['last']:%Y-%m}"
            items.append(
                f"`{r['name']}`（{span}{'、期間限定' if r['window'] else ''}）"
            )
        tok = "・".join(f"`{x}`" for x in d.tokens) or "−"
        n_dev = _group_dev_months(g)
        names = "、".join(items) or "（ユニバースに無い）"
        lines.append(f"| {g} | {d.label} | {tok} | {names} | {n_dev} |")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _qualified_months() -> pd.DataFrame:
    """月 × グループの、2 社以上だったか（開発期間の月数を数える用）。

    Returns:
        pd.DataFrame: 列 ``month``・``group`` の重複なしの表（2 社以上の組だけ）。
    """
    q = qualify(assign_groups(universe_names()))
    return q[["month", "group"]].drop_duplicates()


def _group_dev_months(group: str) -> int:
    """グループが 2 社以上だった開発期間の月数。

    Args:
        group (str): グループのキー。

    Returns:
        int: 月数。
    """
    q = _qualified_months()
    q = q[q["month"].between(config.EVAL_START, config.DEV_END)]
    return int((q["group"] == group).sum())


def coverage() -> pd.DataFrame:
    """月ごとの、2 社以上のグループの数・所属銘柄の数・各シグナルの有効な銘柄の数。

    Returns:
        pd.DataFrame: スコア月 × 列（``n_universe``・``n_groups``・``n_member`` と各シグナルの ``n_*``）。

    Examples:
        >>> cov = coverage()  # doctest: +SKIP
    """
    mem = data.members().reindex(data.score_months())
    sig = group_signals()
    q = _qualified_months()
    out = pd.DataFrame(index=mem.index)
    out["n_universe"] = mem.sum(axis=1)
    out["n_groups"] = q.groupby("month")["group"].nunique().reindex(mem.index)
    for k, v in sig.items():
        p = v.reindex(index=mem.index, columns=mem.columns)
        if k == "grp:member":
            out["n_member"] = (p.fillna(False).astype(bool) & mem).sum(axis=1)
        else:
            out[f"n_{k.split(':')[1]}"] = p.where(mem).notna().sum(axis=1)
    return out.fillna(0).astype(int)
