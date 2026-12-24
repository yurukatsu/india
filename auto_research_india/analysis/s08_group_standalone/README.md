# s08 企業グループ（単独の強さ）

## 目的

第 2 ラウンド（[PLAN_round2.md](../../PLAN_round2.md) の s08）の 1 つ。インドの上場企業の多くは、創業家・持株会社が支配する企業グループ（Tata・Adani・Birla・Bajaj・Mahindra など）に属する。グループへの所属そのもの（トンネリングで少数株主が損をするか）と、同じグループの他社のリターンの波及（グループ内の情報が遅れて伝わるか）が、**それだけで組んだロングオンリーのポートフォリオとして効くか**を測った。t014 への上乗せではなく、単独の強さを見る。

## シグナル

向きは計画で事前に決めたもの（結果を見て変えていない）。`grp:member` 以外は、その月に 2 社以上いるグループの銘柄だけに値がある（ほかは NaN）。

| 名前 | 種類 | 向き | 定義 | インドの構造との関係 |
| --- | --- | --- | --- | --- |
| `grp:member` | flag | −1 | その月のユニバースに 2 社（発行体）以上いるグループに属する | トンネリング（グループ内取引・資金の付け替えで少数株主の価値が移る） |
| `grp:mom1` | rank | +1 | 同じグループの他社（自社と同じ発行体を除く）の月 t のリターン（`data.returns("rtn")` の行 t）の等ウェイト平均 | グループ内の情報（資金繰り・信用・事業の連関）の遅い波及 |
| `grp:mom12` | rank | +1 | 同じく他社の 12−1 か月リターン（月 t−11〜t−1 の複利、`price_features` の `mom_12_1`）の等ウェイト平均 | 同上（遅い版） |
| `grp:mom1_psu` | rank | +1 | `grp:mom1` で、PSU（`own:psu` = 1）を 1 つのグループ「GOVT」にまとめたもの。名前のグループにも当たる PSU は GOVT だけに入れる | 政府グループ（同じ株主 = 政府の政策・売り出し）の波及 |
| `grp:rel12` | rank | −1 | 自社の `mom_12_1` − `grp:mom12` | グループ内の遅れの追いつき（計画の時点で探索的） |
| `grp:mom1_xsec` | rank | +1 | `grp:mom1` を、自社と GICS セクターの違う他社だけで測ったもの | （探索的）グループの波及のうち、業種の波及で説明できない部分 |

`grp:mom1_xsec` は計画に無い追加のシグナル（探索的、1 本だけ）。

## グループの一覧

決め方:

- 支配株主（創業家・持株会社）が同じ企業をまとめた。銘柄名の先頭のトークン（`TATA_` など）と、名前にグループ名が無い傘下企業の銘柄名（`TITAN_COMPANY`・`HINDALCO_INDUSTRIES`・`ASHOK_LEYLAND` など）の両方で当てる。
- 家族が分かれたグループは分けた: Reliance（Mukesh Ambani、`RIL`）と Reliance ADAG（Anil Ambani、`ADAG`）、Bajaj（Rahul Bajaj 系）と Bajaj（Shishir Bajaj 系）、Birla の 3 系統（Aditya Birla・B.K. Birla・C.K. Birla）、RPG（Harsh Goenka）と RP-Sanjiv Goenka、O.P. Jindal 家の兄弟（JSW = Sajjan Jindal、Jindal Stainless = Ratan Jindal）、K Raheja と Rajan Raheja。開発期間の途中で分かれた RPG（2010-08 に分割を公表）だけは、分割の前は CESC と KEC を 1 つのグループ（`RPG`）にした（検証で直した。下の「検証で直した点」）。
- 同じ語を含む別の家族・別の会社は当てない: `APOLLO_HOSPITALS` と `APOLLO_TYRES`、`KOTAK_MAHINDRA_BANK`（Kotak であって Mahindra ではない）、`CUMMINS_INDIA_KIRLOSKAR`、`DCM_SHRIRAM`、`BIRLA_CORP`（M.P. Birla）、`SUN_TV`、`HIMACHAL_FUTURE_COMMU` など（テストで確認）。
- PSU の系列（SBI・ONGC など）と外資の親会社（Holcim・Fairfax・GSK など）は名前のグループにしない（PSU は `grp:mom1_psu` の GOVT で扱う）。
- 同じ発行体の別の銘柄（DVR・権利・組織再編の一時的な重複）は 1 社と数える: `TATA_MOTORS_A` → `TATA_MOTORS`、`VODAFONE_IDEA_RIGHT` → `VODAFONE_IDEA`、`ODCL` → `DALMIA_BHARAT`。
- 一覧は銘柄名と公知のグループ構成だけで作り、**リターンを計算する前に固定した**（結果を見てからの足し引きはしていない。例外は検証で事実に合わせた 1 か所 = RPG の分割前の扱いで、直す向きは結果と関係なく史実で決まる）。後に破綻したグループ（Reliance ADAG・Jaypee・Essar・Amtek・Future・IL&FS・UB・Singh（RHC）・GTL・Gammon など）も入れた。

支配株主が途中で変わった銘柄（期間限定の所属。月はスコア月。期間の外は所属なし）:

| 銘柄名 | グループ | 期間 | 理由 |
| --- | --- | --- | --- |
| `JSW_ISPAT_STEEL` | JSW | 2011-01〜 | JSW Steel が Ispat Industries の支配権を取得（2010-12 合意）。2008 年のファイルから後の社名で入っている |
| `SATYAM_COMPUTER_SERVICES` | MAHINDRA | 2009-05〜 | Tech Mahindra が Satyam を取得（2009-05 割当） |
| `CAIRN_INDIA` | VEDANTA | 2011-12〜 | Vedanta が Cairn Energy から過半を取得（2011-12 完了） |
| `CG_POWER_&_INDUSTRIAL` | MURUGAPPA | 2020-11〜 | Tube Investments（Murugappa）が取得（2020-11 完了） |
| `MINDTREE` | LT | 2019-07〜 | L&T が支配権を取得（2019-07） |
| `JUST_DIAL` | RIL | 2021-09〜 | Reliance Retail Ventures が取得（2021-09 完了） |
| `TV18_BROADCAST` | NETWORK18 → RIL | 〜2014-06 / 2014-07〜 | RIL が Network18 の支配権を取得（2014-07 完了） |
| `UNITED_SPIRITS` | UB | 〜2014-06 | Diageo が過半を取得（2014-07）するまで |
| `RANBAXY_LABORATORIES` | SINGH_RHC | 〜2008-10 | 第一三共への売却（2008-11 完了）まで |
| `FORTIS_HEALTHCARE` | SINGH_RHC | 〜2017-12 | 担保の処分で創業家の持分が消える（2017-12）まで |
| `NIIT_TECHNOLOGIES` | NIIT | 〜2019-04 | Baring PE への売却（2019-05 以降）まで |
| `FIRSTSOURCE_SOLUTIONS` | ICICI → RPSG | 〜2012-09 / 2013-06〜 | ICICI Bank がプロモーター → RP-Sanjiv Goenka が ICICI Bank の持分を取得（2012〜13） |
| `IL&FS_ENGR_AND_CONSTR_CO` | ILFS | 2009-10〜 | 旧 Maytas Infra。IL&FS が 2009 年に取得 |
| `ESSEL_PROPACK` | ESSEL | 〜2019-07 | Blackstone への売却（2019-08）まで |
| `MULTI_CMDTY_EXCH_INDIA` | FT | 〜2014-06 | Financial Technologies の持分売却（2014）まで |
| `CESC` | RPG → RPSG | 〜2010-07 / 2010-08〜 | R.P. Goenka の RPG を兄弟に分ける分割の公表（2010-08）までは KEC と同じ RPG。分割で Sanjiv Goenka の側（RP-Sanjiv Goenka）へ（検証で追加） |

トークンに当たるが一覧から外した銘柄:

| 銘柄名 | 理由 |
| --- | --- |
| `MAHINDRA_CIE_AUTOMOTIVE` | CIE Automotive（スペイン）が支配。M&M は少数持分の共同プロモーター |
| `MAX_HEALTHCARE_INSTITUTE` | 2020 年の Radiant との合併後は KKR / Abhay Soi が支配（Max は名前だけ） |
| `JINDAL_STEEL_&_POWER` | Naveen Jindal（O.P. Jindal 家の別の兄弟が別に経営）。ユニバースに傘下の他社なし |
| `JINDAL_SAW` | Prithviraj Jindal（同上）。ユニバースに傘下の他社なし |
| `JINDAL_POLY_FILMS` | B.C. Jindal（O.P. Jindal 家とは別の家族） |
| `CUMMINS_INDIA_KIRLOSKAR` | Cummins Inc. の子会社（Kirloskar は名前の名残） |

全体の一覧（2003〜2021 年のユニバースに現れた所属銘柄と、ユニバースにいた期間。「2 社以上の月」は開発期間 156 か月のうち、そのグループがユニバースに 2 社以上いた月数で、0 のグループは評価に入らない。`output/group_mapping.md` と同じ）:

| グループ | 支配株主など | トークン（先頭一致） | 所属した銘柄名（ユニバース内の所属の期間） | 2 社以上の月（開発期間） |
| --- | --- | --- | --- | --- |
| TATA | Tata Sons（タタ） | `TATA_` | `TATA_MOTORS`（2003-11〜2021-12）、`TATA_STEEL`（2003-11〜2021-12）、`TATA_CONSULTANCY`（2004-08〜2021-12）、`INDIAN_HOTELS_CO`（2006-05〜2021-12）、`TATA_POWER_CO`（2006-05〜2021-12）、`TATA_COMMUNICATIONS`（2007-05〜2021-12）、`TATA_CHEMICALS`（2007-06〜2021-12）、`TATA_GLOBAL_BEVERAGES`（2007-06〜2020-03）、`TITAN_COMPANY`（2007-06〜2021-12）、`VOLTAS`（2007-06〜2021-12）、`TATA_INVESTMENT_CORP`（2007-11〜2021-12）、`TATA_TELESVCS_MAHARASHTR`（2008-11〜2021-12）、`CMC`（2009-11〜2015-08）、`RALLIS_INDIA`（2010-05〜2021-12）、`TRF`（2010-05〜2011-01）、`TATA_COFFEE`（2010-11〜2011-01）、`TRENT`（2010-11〜2021-12）、`TRF_(NSE)`（2011-02〜2011-04）、`TATA_ELXSI`（2015-05〜2021-12）、`TATA_MOTORS_A`（2015-11〜2018-04）、`TATA_CONSUMER_PRODUCTS`（2020-04〜2021-12） | 156 |
| ADITYA_BIRLA | Aditya Birla（Kumar Mangalam Birla） | `ADITYA_BIRLA_` | `HINDALCO_INDUSTRIES`（2003-01〜2021-12）、`GRASIM_INDUSTRIES`（2003-11〜2021-12）、`ADITYA_BIRLA_NUVO`（2006-11〜2017-06）、`IDEA_CELLULAR_LTD`（2007-03〜2007-04）、`ULTRATECH_CEMENT`（2007-05〜2021-12）、`IDEA_CELLULAR`（2009-05〜2018-08）、`ADITYA_BIRLA_FASHION`（2016-05〜2021-12）、`VODAFONE_IDEA`（2018-09〜2021-12）、`VODAFONE_IDEA_RIGHT`（2019-04〜2019-04）、`ADITYA_BIRLA_CAPITAL`（2020-11〜2021-12） | 156 |
| BK_BIRLA | B.K. Birla | − | `CENTURY_TEXTILES_&_IND`（2007-06〜2021-12）、`KESORAM_INDUSTRIES`（2007-06〜2011-10） | 34 |
| CK_BIRLA | C.K. Birla | − | `ORIENT_PAPER_INDUSTRIES`（2009-05〜2013-04）、`ORIENT_CEMENT`（2013-07〜2018-10）、`BIRLASOFT`（2019-02〜2021-12）、`ORIENT_ELECTRIC`（2019-11〜2021-12） | 20 |
| ADANI | Adani（Gautam Adani） | `ADANI_` | `ADANI_ENTERPRISES`（2007-06〜2021-12）、`ADANI_PORTS_AND_SEZ`（2011-05〜2021-12）、`ADANI_POWER`（2015-06〜2021-12）、`ADANI_TRANSMISSION`（2015-07〜2021-12）、`ADANI_GAS`（2020-11〜2020-12）、`ADANI_GREEN_ENERGY`（2020-11〜2021-12）、`ADANI_TOTAL_GAS`（2021-01〜2021-12） | 128 |
| BAJAJ | Bajaj（Rahul / Shekhar Bajaj、Bajaj Holdings） | − | `BAJAJ_HLDGS_&_INVESTMENT`（2003-11〜2011-10）、`BAJAJ_FINANCE`（2008-05〜2021-12）、`BAJAJ_FINSERV`（2008-11〜2021-12）、`BAJAJ_AUTO`（2009-05〜2021-12）、`BAJAJ_ELECTRICALS`（2010-05〜2021-12）、`MAHARASHTRA_SCOOTERS`（2019-05〜2020-04） | 156 |
| BAJAJ_SHISHIR | Bajaj（Shishir / Kushagra Bajaj） | − | `BAJAJ_HINDUSTHAN`（2007-06〜2013-10）、`BAJAJ_CORP`（2010-11〜2018-10）、`BAJAJ_CONSUMER_CARE`（2018-11〜2021-12） | 6 |
| MAHINDRA | Mahindra & Mahindra | `MAHINDRA_`・`M_&_M_` | `MAHINDRA_&_MAHINDRA`（2004-11〜2021-12）、`MAHINDRA_LIFESPACE_DEV`（2007-06〜2011-10）、`M_&_M_FINANCIAL_SVCS`（2007-06〜2021-12）、`SATYAM_COMPUTER_SERVICES`（2009-05〜2013-06、期間限定）、`TECH_MAHINDRA`（2013-11〜2021-12）、`MAHINDRA_HLDYS_&_RESORTS`（2015-11〜2018-10）、`MAHINDRA_LOGISTICS`（2021-11〜2021-12） | 156 |
| GODREJ | Godrej | `GODREJ_` | `GODREJ_INDUSTRIES`（2008-11〜2021-12）、`GODREJ_CONSUMER_PRDCTS`（2012-05〜2021-12）、`GODREJ_PROPERTIES`（2013-05〜2021-12） | 116 |
| JSW | JSW（Sajjan Jindal） | `JSW_` | `JSW_STEEL`（2008-05〜2021-12）、`JINDAL_SOUTH_WEST`（2009-11〜2011-10）、`JSW_ISPAT_STEEL`（2011-01〜2013-05、期間限定）、`JSW_ENERGY`（2018-05〜2021-10） | 85 |
| JINDAL_STAINLESS | Jindal Stainless（Ratan Jindal、O.P. Jindal 家） | − | `JINDAL_STAINLESS`（2007-11〜2021-12）、`JINDAL_STAINLESS_HISAR`（2021-11〜2021-12） | 2 |
| VEDANTA | Vedanta（Anil Agarwal） | `VEDANTA`・`STERLITE_` | `VEDANTA`（2007-06〜2021-12）、`STERLITE_INDUSTRIES`（2007-11〜2013-07）、`STERLITE_TECHNOLOGIES`（2009-11〜2021-12）、`CAIRN_INDIA`（2012-05〜2017-03、期間限定） | 156 |
| MURUGAPPA | Murugappa | `CHOLAMANDALAM_` | `COROMANDEL_INTERNATIONAL`（2008-05〜2021-12）、`E.I.D._PARRY_(INDIA)`（2008-05〜2021-12）、`TI_FINANCIAL_HOLDINGS`（2008-05〜2019-03）、`CHOLAMANDALAM_INV_&_FIN`（2010-11〜2021-12）、`CARBORUNDUM_UNIVERSAL`（2016-11〜2021-12）、`TUBE_INVESTMENT_(NEW)`（2017-11〜2021-12）、`CHOLAMANDALAM_FINANCIAL`（2019-04〜2021-12）、`CG_POWER_&_INDUSTRIAL`（2021-05〜2021-12、期間限定） | 156 |
| TVS | TVS（T V Sundram Iyengar 家） | `TVS_` | `TVS_MOTOR_CO`（2009-05〜2021-12）、`SUNDRAM_FASTENERS`（2010-05〜2021-12）、`SUNDARAM_FINANCE`（2010-11〜2021-12）、`SUNDARAM_CLAYTON`（2021-11〜2021-12） | 140 |
| HINDUJA | Hinduja | `HINDUJA_` | `ASHOK_LEYLAND`（2007-05〜2021-12）、`GULF_OIL_CORP`（2007-11〜2011-01）、`INDUSIND_BANK`（2007-11〜2012-01）、`GULF_OIL_CORP_(NSE)`（2011-02〜2011-04）、`GULF_OIL_LUBRICANT_INDIA`（2017-11〜2021-10） | 85 |
| KOTAK | Kotak（Uday Kotak） | `KOTAK_` | `KOTAK_MAHINDRA_BANK`（2006-05〜2021-12） | 0 |
| HDFC | HDFC（Housing Development Finance Corp） | `HDFC_` | `HDFC_BANK`（2003-01〜2014-10）、`HOUSING_DEV_FINANCE_CORP`（2003-01〜2021-12）、`GRUH_FINANCE`（2010-11〜2019-09）、`HDFC_LIFE_INSURANCE_CO`（2019-08〜2021-12）、`HDFC_ASSET_MANAGEMENT`（2019-11〜2021-12） | 156 |
| ICICI | ICICI Bank | `ICICI_` | `ICICI_BANK`（2003-01〜2021-12）、`FIRSTSOURCE_SOLUTIONS`（2007-11〜2011-04、期間限定）、`ICICI_SECURITIES`（2018-11〜2021-12）、`ICICI_LOMBARD_GENL_INS`（2019-05〜2021-12）、`ICICI_PRUDENTIAL_LIFE`（2019-11〜2021-12） | 66 |
| BHARTI | Bharti（Sunil Mittal） | `BHARTI_` | `BHARTI_AIRTEL`（2011-11〜2021-12）、`BHARTI_INFRATEL`（2015-05〜2020-11）、`INDUS_TOWERS`（2020-12〜2021-12） | 80 |
| PIRAMAL | Piramal（Ajay Piramal） | `PIRAMAL_` | `PIRAMAL_ENTERPRISES`（2007-06〜2021-12） | 0 |
| TORRENT | Torrent（Mehta 家） | `TORRENT_` | `TORRENT_POWER`（2007-11〜2021-12）、`TORRENT_PHARMACEUTICALS`（2008-11〜2021-12） | 51 |
| MAX | Max（Analjit Singh） | − | `MAX_FINANCIAL_SERVICES`（2008-11〜2021-12）、`MAX_INDIA_(NEW)`（2016-07〜2018-10） | 28 |
| SHRIRAM | Shriram（チェンナイ） | `SHRIRAM_` | `SHRIRAM_TRANSPORT_FIN`（2007-06〜2021-12）、`SHRIRAM_CITY_UNION_FIN`（2021-05〜2021-12） | 8 |
| MUTHOOT | Muthoot | `MUTHOOT_` | `MUTHOOT_FINANCE`（2015-05〜2021-12） | 0 |
| ESSAR | Essar（Ruia） | `ESSAR_` | `ESSAR_OIL`（2007-06〜2009-04）、`ESSAR_SHIPPING_PORTS`（2008-05〜2009-10） | 4 |
| GMR | GMR | `GMR_` | `GMR_INFRASTRUCTURE`（2007-11〜2021-12） | 0 |
| JAYPEE | Jaypee（Gaur） | `JAIPRAKASH_` | `JAIPRAKASH_ASSOCIATES`（2007-05〜2018-10）、`JAIPRAKASH_PWR_VENTURES`（2007-11〜2015-10） | 34 |
| DLF | DLF（K.P. Singh） | − | `DLF`（2007-11〜2021-12） | 0 |
| RPSG | RP-Sanjiv Goenka | − | `CESC`（2010-08〜2021-12、期間限定）、`FIRSTSOURCE_SOLUTIONS`（2018-05〜2021-12、期間限定）、`PHILLIPS_CARBON_BLACK`（2018-05〜2020-04）、`CESC_VENTURES`（2019-01〜2019-04）、`SPENCER`S_RETAIL`（2019-01〜2019-04）、`SAREGAMA_INDIA`（2021-11〜2021-12） | 38 |
| RPG | RPG（Harsh Goenka。2010 年の分割の前は R.P. Goenka の RPG 全体） | − | `CESC`（2007-06〜2010-07、期間限定）、`KEC_INTERNATIONAL`（2007-06〜2021-12）、`CEAT`（2014-11〜2021-12）、`ZENSAR_TECHNOLOGIES`（2015-05〜2021-12） | 99 |
| WADIA | Wadia | − | `BOMBAY_DYEING_&_MFG_CO`（2007-06〜2018-10）、`BRITANNIA_INDUSTRIES`（2007-06〜2021-12）、`BOMBAY_BURMAH_TRADING`（2015-05〜2021-12） | 69 |
| KIRLOSKAR | Kirloskar | `KIRLOSKAR_` | `KIRLOSKAR_BROTHERS`（2007-06〜2008-10）、`KIRLOSKAR_INDUSTRIES`（2007-06〜2010-10）、`KIRLOSKAR_OIL_ENGINES`（2010-12〜2011-04） | 0 |
| LT | Larsen & Toubro | `LARSEN_`・`L&T_`・`L_AND_T_` | `LARSEN_&_TOUBRO`（2003-05〜2021-12）、`L_AND_T_FINANCE_HOLDINGS`（2015-05〜2021-12）、`LARSEN_AND_TOUBRO_INFO`（2017-05〜2021-12）、`L&T_TECHNOLOGY_SERVICES`（2019-05〜2021-12）、`MINDTREE`（2019-07〜2021-12、期間限定） | 74 |
| RIL | Reliance Industries（Mukesh Ambani） | − | `RELIANCE_INDUSTRIES`（2003-01〜2021-12）、`RELIANCE_PETROLEUM`（2006-05〜2009-08）、`RELIANCE_INDUS_INFRA`（2008-05〜2011-04）、`TV18_BROADCAST`（2014-07〜2021-12、期間限定）、`JUST_DIAL`（2021-09〜2021-12、期間限定） | 118 |
| ADAG | Reliance ADAG（Anil Ambani） | − | `RELIANCE_INFRASTRUCTURE`（2003-11〜2019-10）、`RELIANCE_CAPITAL`（2006-05〜2019-10）、`RELIANCE_COMMUNICATION`（2006-05〜2019-04）、`RELIANCE_MEDIAWORKS`（2007-06〜2011-04）、`RELIANCE_NATURAL_RESOURC`（2007-06〜2010-10）、`RELIANCE_POWER`（2010-11〜2021-12） | 130 |
| ZYDUS | Zydus / Cadila（Patel 家） | `CADILA_`・`ZYDUS_` | `CADILA_HEALTHCARE`（2007-06〜2019-04）、`ZYDUS_WELLNESS`（2010-05〜2021-12） | 39 |
| EMAMI | Emami | − | `ZANDU_PHARMACEUTICAL_WOR`（2008-11〜2009-04）、`EMAMI`（2010-05〜2021-12） | 0 |
| DALMIA | Dalmia Bharat | − | `DALMIA_BHARAT_SUGAR_IND`（2008-11〜2010-10）、`DALMIA_BHARAT`（2011-01〜2021-12）、`ODCL`（2018-11〜2019-01）、`ODCL`（2019-02〜2019-03） | 0 |
| ESSEL | Essel（Subhash Chandra の Goel 家） | `ZEE_` | `ZEE_ENTERTAINMENT_ENT`（2004-05〜2021-12）、`DISH_TV_INDIA`（2007-06〜2020-04）、`SITI_NETWORKS`（2007-06〜2018-04）、`ZEE_NEWS`（2009-05〜2010-03）、`ESSEL_PROPACK`（2016-05〜2019-07、期間限定） | 103 |
| KALYANI | Kalyani（Baba Kalyani） | − | `BHARAT_FORGE`（2006-05〜2021-12）、`BF_UTILITIES`（2007-11〜2011-01）、`KALYANI_STEELS`（2007-11〜2008-10）、`BF_UTILITIES_(NSE)`（2011-02〜2013-04） | 52 |
| UB | UB（Vijay Mallya） | − | `UNITED_SPIRITS`（2006-12〜2014-06、期間限定）、`UNITED_BREWERIES_HLDGS`（2007-06〜2011-01）、`KINGFISHER_AIRLINES`（2008-05〜2011-10）、`UNITED_BREWERIES`（2010-05〜2016-04）、`UNITED_BREWERIE_HLD(NSE)`（2011-02〜2011-10） | 54 |
| SINGH_RHC | Malvinder / Shivinder Singh（RHC Holding） | − | `RANBAXY_LABORATORIES`（2003-01〜2008-10、期間限定）、`FORTIS_HEALTHCARE`（2008-05〜2017-12、期間限定）、`RELIGARE_ENTERPRISES`（2014-05〜2015-10） | 18 |
| ILFS | IL&FS | `IL&FS_`・`IL_&_FS_` | `IL&FS_INVESTSMART`（2007-06〜2008-04）、`NOIDA_TOLL_BRIDGE_CO`（2009-05〜2011-04）、`IL&FS_ENGR_AND_CONSTR_CO`（2010-05〜2011-03、期間限定）、`IL_&_FS_INVESTMENT_MNGRS`（2010-11〜2011-10）、`IL&FS_TRANSPORT_NETWORK`（2012-05〜2013-04） | 12 |
| INDIABULLS | Indiabulls（Sameer Gehlaut） | `INDIABULLS_` | `INDIABULLS_HOUSING_FIN`（2006-11〜2021-12）、`INDIABULLS_REAL_ESTATE`（2007-05〜2021-12）、`INDIABULLS_VENTURES`（2008-04〜2020-09）、`INDIABULLS_POWER`（2012-05〜2012-10）、`INDIABULLS_INFRA_&_POWER`（2012-07〜2013-04）、`DHANI_SERVICES`（2020-10〜2021-12） | 156 |
| FUTURE | Future（Kishore Biyani） | `FUTURE_` | `FUTURE_RETAIL_(NEW)`（2007-06〜2021-12）、`FUTURE_ENTERPRISES`（2016-05〜2016-07）、`FUTURE_LIFESTYLE_FASHION`（2017-05〜2020-10）、`FUTURE_CONSUMER`（2018-11〜2020-04） | 33 |
| JUBILANT | Jubilant Bhartia | `JUBILANT_` | `JUBILANT_LIFE_SCIENCES`（2007-06〜2021-01）、`JUBILANT_FOODWORKS`（2010-05〜2021-12）、`JUBILANT_PHARMOVA`（2021-02〜2021-12）、`JUBILANT_INGREVIA`（2021-11〜2021-12） | 86 |
| INOX | INOX（Jain 家） | `INOX_` | `GUJARAT_FLUOROCHEMICALS`（2007-06〜2019-06）、`INOX_LEISURE`（2016-11〜2021-12）、`GFL`（2019-07〜2019-10）、`GUJARAT_FLUORO_(NEW)`（2019-10〜2021-12） | 62 |
| K_RAHEJA | K Raheja Corp（Chandru Raheja） | − | `SHOPPERS_STOP`（2007-06〜2020-04）、`CHALET_HOTELS`（2019-05〜2021-12）、`MINDSPACE_BUSINESS_REIT`（2020-11〜2021-12） | 14 |
| RAJAN_RAHEJA | Rajan Raheja | − | `PRISM_CEMENT`（2007-11〜2018-04）、`HATHWAY_CABLES_&_DATACOM`（2010-11〜2015-01）、`PRISM_JOHNSON`（2018-05〜2021-12） | 39 |
| JK_ORG | JK Organisation（Hari Shankar Singhania） | − | `J.K._LAKSHMI_CEMENT`（2012-11〜2021-12）、`JK_TYRE_&_INDUSTRIES`（2016-11〜2018-10） | 24 |
| LALBHAI | Lalbhai（Sanjay Lalbhai） | − | `ARVIND`（2007-06〜2019-10）、`ARVIND_FASHIONS`（2019-03〜2020-04） | 8 |
| WILLIAMSON_MAGOR | Williamson Magor（B.M. Khaitan） | − | `MCLEOD_RUSSEL_INDIA`（2009-05〜2018-04）、`EVEREADY_INDUSTRIES`（2015-05〜2018-10） | 36 |
| ADVENTZ | Adventz（Saroj Poddar、K.K. Birla 系） | `ZUARI_`・`TEXMACO` | `CHAMBAL_FERT_&_CHEM`（2007-11〜2021-12）、`TEXMACO`（2008-05〜2011-04）、`ZUARI_INDUSTRIES`（2009-11〜2012-04）、`TEXMACO_RAIL_&_ENGR`（2011-03〜2017-04）、`ZUARI_AGRO_CHEMICALS`（2012-11〜2013-04） | 52 |
| NETWORK18 | Network18（Raghav Bahl） | − | `TELEVISION_EIGHTEEN`（2007-11〜2011-05）、`TV18_BROADCAST`（2009-05〜2014-06、期間限定）、`NETWORK_18_MEDIA_&_INV`（2010-05〜2012-04） | 36 |
| HCL | HCL（Shiv Nadar） | `HCL_`・`HCL-` | `HCL_TECHNOLOGIES`（2004-11〜2021-12）、`HCL-INFOSYSTEMS_LTD`（2007-06〜2013-10） | 58 |
| BIOCON | Biocon（Kiran Mazumdar-Shaw） | − | `BIOCON_LTD`（2007-06〜2021-12）、`SYNGENE_INTERNATIONAL`（2017-05〜2021-12） | 32 |
| SUN_PHARMA | Sun Pharma（Dilip Shanghvi） | `SUN_PHARMA` | `SUN_PHARMACEUTICAL_IND`（2004-11〜2021-12）、`SUN_PHARMA_ADVANCED_RSCH`（2007-11〜2021-12） | 156 |
| STRIDES | Strides（Arun Kumar） | `STRIDES_`・`SEQUENT_SCIENTIFIC` | `STRIDES_SHASUN`（2010-05〜2018-07）、`SEQUENT_SCIENTIFIC`（2015-11〜2016-10）、`SEQUENT_SCIENTIFIC_(IS)`（2016-11〜2018-04）、`SOLARA_ACTIVE_PHARMA`（2018-06〜2021-12）、`STRIDES_PHARMA_SCIENCE`（2018-08〜2021-12） | 43 |
| UPL | UPL（Shroff 家） | − | `UPL`（2007-06〜2021-12）、`ADVANTA`（2007-11〜2016-06） | 36 |
| AARTI | Aarti | `AARTI_` | `AARTI_INDUSTRIES`（2015-05〜2021-12）、`AARTI_DRUGS`（2020-11〜2021-12） | 14 |
| AMTEK | Amtek（Arvind Dham） | − | `AMTEK_AUTO`（2007-06〜2015-10）、`CASTEX_TECHNOLOGIES`（2007-06〜2015-10） | 82 |
| GTL | GTL（Manoj Tirodkar） | `GTL_` | `GTL_LTD(GLOBAL_TELE-S)`（2007-06〜2011-10）、`GTL_INFRASTRUCTURE`（2007-11〜2011-04） | 28 |
| GAMMON | Gammon（Abhijit Rajan） | `GAMMON_` | `GAMMON_INDIA`（2007-06〜2012-04）、`GAMMON_INFRA_PROJ`（2010-05〜2011-04） | 12 |
| ELECTROSTEEL | Electrosteel（Kejriwal 家） | `ELECTROSTEEL_` | `ELECTROSTEEL_CASTINGS`（2008-05〜2012-04）、`ELECTROSTEEL_STEELS`（2011-05〜2012-04） | 12 |
| WELSPUN | Welspun（B.K. Goenka） | `WELSPUN_` | `WELSPUN_CORP`（2007-06〜2020-04）、`WELSPUN_INDIA`（2015-05〜2021-12） | 42 |
| FINOLEX | Finolex（Chhabria 家） | `FINOLEX_` | `FINOLEX_CABLES`（2007-06〜2021-12）、`FINOLEX_INDUSTRIES`（2010-11〜2021-12） | 98 |
| TRIVENI | Triveni（Sawhney 家） | `TRIVENI_` | `TRIVENI_ENGR_&_IND`（2007-11〜2021-12）、`TRIVENI_TURBINE`（2011-10〜2012-10） | 1 |
| SINTEX | Sintex（Patel 家） | `SINTEX_` | `SINTEX_PLASTICS_TECH`（2007-06〜2018-10）、`SINTEX_INDUSTRIES_(NEW)`（2017-05〜2017-07） | 3 |
| REI | REI（Sanjay Jhunjhunwala） | − | `REI_AGRO`（2008-05〜2013-10）、`REI_SIX_TEN_RETAIL`（2009-04〜2010-10） | 19 |
| RJ_CORP | RJ Corp（Ravi Jaipuria） | − | `VARUN_BEVERAGES`（2018-05〜2021-12）、`DEVYANI_INTERNATIONAL`（2021-11〜2021-12） | 2 |
| IDFC | IDFC | `IDFC` | `IDFC`（2007-05〜2021-12）、`IDFC_BANK`（2016-11〜2018-10）、`IDFC_FIRST_BANK`（2018-11〜2021-12） | 50 |
| IIFL | IIFL（Nirmal Jain） | `IIFL_` | `IIFL_HOLDINGS`（2007-11〜2019-05）、`IIFL_FINANCE`（2019-06〜2021-12）、`IIFL_SECURITIES`（2019-09〜2019-10）、`IIFL_WEALTH_MANAGEMENT`（2019-09〜2021-12） | 28 |
| PTC | PTC India | `PTC_` | `PTC_INDIA`（2008-05〜2020-04）、`PTC_INDIA_FINANCIAL_SVCS`（2015-05〜2018-04） | 36 |
| NIIT | NIIT（Rajendra Pawar / Vijay Thadani） | − | `NIIT`（2007-06〜2021-12）、`NIIT_TECHNOLOGIES`（2007-06〜2019-04、期間限定） | 46 |
| FT | Financial Technologies（Jignesh Shah） | − | `FINANCIAL_TECHN_(INDIA)`（2008-05〜2013-10）、`MULTI_CMDTY_EXCH_INDIA`（2012-11〜2013-09、期間限定） | 11 |
| BSE | BSE | − | `BOMBAY_STOCK_EXCHANGE`（2017-05〜2021-12）、`CENTRAL_DEPOSITORY`（2017-11〜2021-12） | 14 |
| MAFATLAL | Arvind Mafatlal | − | `NAVIN_FLUORINE_INTL`（2019-11〜2021-12）、`NOCIL`（2021-11〜2021-12） | 2 |
| NIRMA | Nirma（Karsanbhai Patel） | − | `NIRMA`（2010-05〜2011-02）、`NUVOCO_VISTAS`（2021-11〜2021-12） | 0 |

開発期間の月平均（最小〜最大）: ユニバース 308.3 銘柄（211〜424）、2 社以上のグループ 26.6（17〜35）、所属銘柄 78.5（50〜114）。GOVT を足した `grp:mom1_psu` の対象は 101.3（72〜136）、`grp:mom1_xsec` の対象は 59.8（37〜85）。

## 時点の扱い

スコア月 t の値は、t の最終営業日の引けまでに分かる情報だけで作った。

- 所属: スコア月 t のユニバースのファイル `data/universe/{t:%Y%m}.pkl` の銘柄名で決める。読むのは 2021-12 以前のファイルだけ（封印期間のファイルは開かない。テストで確認）。
- 古いファイルの銘柄名は、後の社名で入っていることがある（2008 年のファイルの `JSW_ISPAT_STEEL` は当時の Ispat Industries、2007 年の `TATA_GLOBAL_BEVERAGES` は当時の Tata Tea）。支配株主が途中で変わった銘柄は、上の期間限定の表で、公知の完了の月から（売却なら前の月まで）だけ所属にした。
- 2 社以上の判定も、他社の平均も、その月のユニバースにいる発行体だけで数える。
- `grp:mom1`: 他社の月 t のリターン（月 t の引けで確定）。`grp:mom12`・`grp:rel12`: `mom_12_1` = P[t−1]/P[t−12] − 1（月 t−11〜t−1）。月 t+1 以降のリターンは使わない（テストで、月 t の値が同じ月の他社の値だけで決まることを確認）。
- `grp:mom1_psu` の PSU: `structure.ownership_signals()["own:psu"]` の月 t（保有者構成は 1 か月ラグ済み）。
- `grp:mom1_xsec` のセクター: `data.monthly("sector")` の月 t。

## 方法

[PLAN_round2.md](../../PLAN_round2.md) の規約どおり、[common/standalone.py](../../common/standalone.py) の `scan` で 1 本ずつ、それだけで組んだポートフォリオとして評価した（開発期間 2009-01〜2021-12 のスコア月のうち有効な銘柄が 60 以上の月、%/年、t は Newey–West ラグ 6）。シグナルは [common/sig_groups.py](../../common/sig_groups.py)。

実行: `uv run python -m auto_research_india.analysis.s08_group_standalone.run`（キャッシュがあれば 1 分ほど）。出力は `output/` の `standalone.csv`・`standalone_monthly.pkl`・`group_members.csv`・`group_mapping.md`・`group_coverage.csv`。

## 結果

判定: **strong 0・pass 0・fail 6・n/a 0**。

| シグナル | 判定 | Q5 − EW（t） | セクター内（t） | 規模内（t） | 勝ち | LO − EW 税後（t） | HY − EW 税後 | LO の回転（回/年） | alpha_ref（t） | corr_b | 有効な月 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `grp:member` | fail | −2.21（−1.60） | −2.84（−2.47） | −2.36（−1.91） | 0/3 | −0.76（−1.56） | — | 0.66 | −2.30（−1.45） | 0.00 | 156 |
| `grp:mom1` | fail | 2.23（0.79） | 3.91（1.18） | 2.56（0.99） | 2/3 | −0.29（−0.18） | −0.69 | 7.84 | 0.43（0.15） | 0.04 | 136 |
| `grp:mom12` | fail | 6.60（1.84） | 2.80（0.98） | 6.81（2.57） | 3/3 | 5.31（2.43） | 5.08 | 2.65 | 4.07（1.53） | 0.18 | 136 |
| `grp:mom1_psu` | fail | 2.49（1.30） | 4.21（1.79） | 1.48（0.69） | 2/3 | −2.47（−1.52） | −2.31 | 8.36 | 0.72（0.35） | 0.04 | 156 |
| `grp:rel12` | fail | 3.10（0.84） | 2.90（0.92） | 1.97（0.51） | 3/3 | 1.54（0.56） | 1.90 | 2.68 | 6.14（1.60） | −0.54 | 136 |
| `grp:mom1_xsec` | fail | 5.12（0.95） | −0.92（−0.29） | 5.26（1.00） | 1/1 | −1.83（−0.64） | −2.02 | 7.63 | 2.51（0.60） | 0.02 | 74 |

- Q5 − EW: 上位 20% の等ウェイト − ユニバース等ウェイト（税・コスト控除前、%/年）。フラグは 向き ×（フラグ銘柄 − EW）。`grp:member` は向き −1 なので、負の値は「所属銘柄の方が EW より良い」。
- 勝ち: 正のサブ期間の数 / 判定できる（有効な月 24 以上の）サブ期間の数。
- LO − EW: 上位 20%（最低 30 銘柄）を毎月組み直す税後のポートフォリオ − 同じ税後評価のユニバース等ウェイト。フラグ（向き −1）は所属銘柄を除いた等ウェイト。HY は上位 20% で買い、上位 40% から落ちたら売る版。
- alpha_ref: Q5 − EW を sleeve_a（予想改訂）・sleeve_b（モメンタム + CGO）・sleeve_d（財務規律）・規模の Q5 − EW で回帰した切片。corr_b: sleeve_b との順位相関の平均（フラグは平均パーセンタイルの傾き）。

サブ期間とロングオンリーの中身（%/年）:

| シグナル | 2009–13 | 2014–17 | 2018–21 | LO の BM 超過 税後（t） | LO の税の負担 | LO の保有数 | Q5 の銘柄数 / フラグ銘柄数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `grp:member` | −1.55 | −2.13 | −3.13 | 0.52（0.13） | 0.71 | 229.8 | 78.5 |
| `grp:mom1` | 2.10 | 8.18 | −1.96 | −0.58（−0.13） | 2.39 | 30.0 | 16.4 |
| `grp:mom12` | 3.13 | 3.43 | 12.73 | 5.02（1.47） | 2.78 | 30.0 | 16.2 |
| `grp:mom1_psu` | 3.05 | 5.03 | −0.73 | −1.19（−0.31） | 2.95 | 30.0 | 20.2 |
| `grp:rel12` | 4.15 | 2.03 | 2.72 | 1.25（0.22） | 2.92 | 30.0 | 15.8 |
| `grp:mom1_xsec` | −3.58 | 8.15 | 4.94 | −2.96（−0.52） | 4.03 | 30.0 | 14.6 |

参考（判定には使わない）:

| シグナル | Q5 − Q1（t） | 順位 IC（t） | Q1 − EW（t） | corr_a | corr_d | corr_size | 判定の理由 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `grp:member` | −3.02（−1.62） | — | — | 0.00 | −0.02 | −0.08 | t<2、税後でEW以下、サブ期間<2勝、セクター/規模内で負 |
| `grp:mom1` | 4.78（0.96） | 0.0247（2.32） | −2.55（−0.68） | 0.03 | 0.04 | −0.04 | t<2、税後でEW以下 |
| `grp:mom12` | 11.23（1.91） | 0.0544（4.11） | −4.63（−1.12） | 0.06 | 0.05 | −0.06 | t<2 |
| `grp:mom1_psu` | 8.43（2.16） | 0.0248（2.49） | −5.93（−1.99） | 0.03 | 0.02 | −0.02 | t<2、税後でEW以下 |
| `grp:rel12` | −3.16（−0.43） | −0.0250（−1.46） | 6.26（1.32） | −0.23 | 0.02 | 0.08 | t<2 |
| `grp:mom1_xsec` | −0.67（−0.08） | −0.0008（−0.05） | 5.79（0.85） | 0.02 | 0.03 | −0.03 | t<2、税後でEW以下、サブ期間<2勝、セクター/規模内で負 |

## 考察

1. **事前の向きで pass は 0 本**。家族支配の企業グループという構造は、この系統の形（所属・グループ内の波及）では、単独のロングオンリーの源泉として確かめられなかった。構造の軸の合成（計画の 4 節）に s08 から入るシグナルは無い。
2. **所属は事前の仮説と逆の向き（事後）**。`grp:member`（所属を避ける）は −2.21%/年（t −1.60）で、3 つのサブ期間すべてで負（−1.55・−2.13・−3.13）、セクター内 −2.84（t −2.47）、規模内 −2.36（t −1.91）。所属銘柄の方が EW より年 2〜3% 良く、所属を除いた等ウェイトは税後で EW を 0.76%/年 下回った（t −1.56）。トンネリングの割引は、所属銘柄の平均としては見えない。第 1 ラウンドの [s02](../s02_ownership_decomp/README.md)（保有構成で決めた企業グループ、12 か月先）でも EW 比 +2.1%/年（t 2.4）と同じ向きだった。ただし向きは結果を見てからのもので、約 100 本の中のセクター内の t −2.47 なので採用しない（「向きが逆（事後）」）。「大きなグループの所属は信用・資金調達の補完として評価される」という逆の仮説は、ここでは仮説として残すだけにする。
3. **グループ内の波及は、業種の波及と区別できない**。最も近いのは 12−1 か月の `grp:mom12` で、Q5 − EW 6.60%/年（t 1.84）、規模内 6.81（t 2.57）、サブ期間 3 勝、税後の LO − EW 5.31%/年（t 2.43、回転 2.65 回/年）、所属銘柄の中の順位 IC 0.0544（t 4.11、参考）。しかしセクター内の版は 2.80（t 0.98）に縮むので、同じ業種のグループ会社を通じた業種のモメンタムと重なる部分が大きいとみられる（業種のモメンタムで回帰して確かめてはいない）。主指標の t が 2 に届かないので fail（基準は事後に緩めない）。業種をまたぐ 12−1 の版は測っていない。
4. 1 か月の `grp:mom1`（2.23%/年、t 0.79）と `grp:mom1_psu`（2.49、t 1.30）は、順位 IC は正（t 2.32・2.49、参考）だが上位 20% の超過は弱く、回転が年 7.8〜8.4 回で税後は EW を下回った。業種の違う他社だけで測った探索的な `grp:mom1_xsec` はセクター内で −0.92（t −0.29）で、業種をまたぐグループ固有の 1 か月の波及は見えない。
5. `grp:rel12`（探索的、グループに遅れた銘柄を買う）は 3.10%/年（t 0.84）。sleeve_b（モメンタム + CGO）との順位相関が −0.54 で、中身の多くは自社の 12−1 の逆張り。alpha_ref は 6.14（t 1.60）で有意でない。
6. 多重検定: 第 2 ラウンドでは約 100 本を見るので、t ≥ 2 は偶然でも 2〜3 本は出る。この系統で主指標（Q5 − EW）の t が 2 を超えたものは無い。|t| ≥ 2 は `grp:member` のセクター内（−2.47、事後の向き）、`grp:mom12` の規模内（2.57）・LO − EW（2.43）・HY − EW（2.30）、参考の列（順位 IC、`grp:mom1_psu` の Q5 − Q1（2.16））だけで、この数なら偶然でも出うる。`grp:mom12` の順位 IC（t 4.11）は偶然だけでは説明しにくいが、セクター内の版が弱いので、業種のモメンタムとの重なりとみるのが自然。
7. 結果は所属の決め方の小さな違いにも動く。検証で 2 銘柄（CESC と KEC）の 19 か月分の所属を直しただけで、`grp:mom1_psu` の Q5 − EW は 3.04 → 2.49%/年（2009–13 は 4.46 → 3.05）、`grp:rel12` は 3.60 → 3.10 に動いた（下の「検証で直した点」）。Q5 が約 16〜20 銘柄と少ないためで、この系統の 1 本 1 本の値は ±0.5%/年 ほどの幅で読む。

## 注意

- グループの一覧は今（2026 年）の知識で作った。所属は当時も公表されていた情報だが、どの家族をどこまで 1 つのグループとみなすかには判断が入る。たとえば TVS の各社（TVS Motor・Sundram Fasteners・Sundaram Finance）は 1 つのグループとした。RPG の兄弟の分割は、公表の月（2010-08）で分けた（検証で直した点）。分割の完了（2010 年末〜2011 年）や RP-Sanjiv Goenka の発足（2011-07）で分ける読み方もあり、どちらにしても動くのは開発期間の数か月・2 銘柄だけ。
- 期間限定の表は、銘柄名を見て気付いた支配の移転だけ。後の社名で入った銘柄の移転を見落としていれば、所属が早すぎる（先読み）か遅すぎる。
- 所属銘柄は約 80（ユニバースの 4 分の 1 ほど）で、順位のシグナルの Q5 は約 16 銘柄と少ない。ロングオンリーは最低 30 銘柄を持つので、LO と HY の列は所属銘柄の上位 30（約 4 割）で、Q5 − EW とは中身が違う。Q5 − EW は所属銘柄の上位をユニバース全体の EW と比べるので、所属銘柄全体の超過（上の 2. の約 2%/年）も含む。
- `grp:mom1`・`grp:mom12`・`grp:rel12` は、ユニバースが小さかった 2013-06〜2014-10 と 2015-02〜04 の 20 か月で有効な銘柄が 60 未満になり、指標から外れた（136 か月で測った）。`grp:mom1_xsec` は 74 か月（2010-11 から）で、判定できるサブ期間は 1 つだけ。
- 封印期間（2022-01〜2026-06）は読んでいない。

## 検証で直した点

別の検証者が、先読み・封印・計画との一致・実装の誤りを探した（グループの所属・他社の平均・PSU・セクターの値を手計算と照合 = TATA の 2016-06（DVR を含む）、JSW の 2010-12・2011-01、NETWORK18・RIL の 2014-06・2014-07、GOVT の 2015-06、ユニバースのファイルの BID が `data.members()` と全月で一致することを確認、元のコードで `standalone.csv` が再現することを確認）。直したのは 1 か所。

- **RPG の分割前の所属（所属の一覧の先読み）**。元の一覧は、2010-08 に公表された R.P. Goenka の RPG の兄弟への分割（CESC は Sanjiv Goenka、KEC は Harsh Goenka）を全期間に当てていた。分割の後に分かった構成を分割の前の月に使っていたので、2009-01〜2010-07 の CESC と KEC は、同じグループ（RPG）なのにどちらも所属なしになっていた。`WINDOWS` に `CESC`（〜2010-07 は `RPG`、2010-08〜は `RPSG`）を足し、`RPSG` の明示の銘柄名から `CESC` を外した（[common/sig_groups.py](../../common/sig_groups.py)、テストを追加）。月は公表の月（Business Standard 2010-08-20「12 月までに分割を終える」）。
- 効果: 開発期間の 19 か月で 2 社のグループが 1 つ増えた（所属銘柄の月平均 78.3 → 78.5、RPG の 2 社以上の月 80 → 99）。判定は 6 本とも fail のままで、理由も同じ。主な値（%/年、前 → 後）:

| シグナル | Q5 − EW（t） | セクター内 | 規模内 | 2009–13 | LO − EW 税後 | alpha_ref の t |
| --- | --- | --- | --- | --- | --- | --- |
| `grp:member` | −2.22（−1.59） → −2.21（−1.60） | −2.83 → −2.84 | −2.37 → −2.36 | −1.56 → −1.55 | −0.76 → −0.76 | −1.37 → −1.45 |
| `grp:mom1` | 2.15（0.77） → 2.23（0.79） | 4.19 → 3.91 | 2.61 → 2.56 | 1.89 → 2.10 | −0.23 → −0.29 | 0.06 → 0.15 |
| `grp:mom12` | 6.66（1.85） → 6.60（1.84） | 2.50 → 2.80 | 6.57 → 6.81 | 3.30 → 3.13 | 5.26 → 5.31 | 1.53 → 1.53 |
| `grp:mom1_psu` | 3.04（1.57） → 2.49（1.30） | 4.28 → 4.21 | 1.71 → 1.48 | 4.46 → 3.05 | −2.46 → −2.47 | 0.62 → 0.35 |
| `grp:rel12` | 3.60（0.93） → 3.10（0.84） | 3.07 → 2.90 | 1.63 → 1.97 | 5.42 → 4.15 | 1.33 → 1.54 | 1.76 → 1.60 |
| `grp:mom1_xsec` | 変化なし（2010-10 までは有効な銘柄が 60 未満の月） | | | | | |

2026-12-18 の第 2 ラウンド全体の検証の後、回転を抑えた版（hy）の組み方の誤り（シグナルの無い月（ユニバース等ウェイト）の次の月にユニバースが増えていると、前の月の保有を「持ち続ける」候補にして上位 40% まで持っていた。common/standalone.py の `topq_weights`）を直して、この走査を流し直した。該当する月があったのは `grp:mom1`・`grp:mom12`・`grp:rel12`・`grp:mom1_xsec` の 4 本だが、該当する月の有効な銘柄はどれも 61〜73 で、上位 40% が最少 30 銘柄に届かないので、直す前も後も上位 30 銘柄になり、値は変わらない。`standalone.csv` には、税の台帳を切り捨てた参考の列（`*_rs`、[s10](../s10_reset_ledger/README.md)）が増えた。

直さずに残したもの（誤りではないが読むときの注意）:

- 順位のシグナルは所属銘柄（約 80）だけに値があるので、Q5 − EW には所属銘柄全体の EW 超過（約 2%/年）が入り、LO・HY は最低 30 銘柄の規則で所属銘柄の上位約 4 割を持つ（上の「注意」）。評価の部品の設計で、この系統では直せない。
- 同じ発行体の DVR（`TATA_MOTORS_A`、2015-11〜2018-04）は他社の平均では 1 社と数えるが、銘柄としては 2 つとも同じ値で Q5・フラグに入る。
