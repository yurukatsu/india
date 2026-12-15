# input

分析に用いるインプットデータ。フォーマットの定義は `./template/` 配下の README を参照。
`data/` の生データから `scripts/build_input.py` で生成する（`.dat` / `.pkl` は git 管理外）。
ユニバースごとにディレクトリを分け、現状は `msci_india_imi/` のみ。

```bash
uv run python scripts/build_input.py all            # すべて生成（既定の出力先 input/msci_india_imi）
uv run python scripts/build_input.py univ bm        # 一部のみ
uv run python scripts/build_input.py alpha --alpha-groups core alt --gzip
uv run python scripts/build_input.py all --out-dir input/another_universe
```

## ディレクトリ構造

```txt
./input/
├── msci_india_imi/
│   ├── univ/YYYYMM.dat                     # ユニバース（MSCI India IMI 想定、時価総額ウェイト）
│   ├── bm/
│   │   ├── msci_india/YYYYMM.dat           # MSCI India プロキシ（universe.size ∈ {1,2}）
│   │   ├── msci_india_imi/YYYYMM.dat       # MSCI India IMI プロキシ（全銘柄）
│   │   └── LIST.md
│   ├── risk_models/GEMLT/                 # BARRA GEMLT
│   │   ├── exposure/YYYYMM.pkl             # date, bid, factor_id, value
│   │   ├── factor_covariance/YYYYMM.pkl    # date, factor_id_1, factor_id_2, value（上三角 + 対角）
│   │   ├── factor_return/YYYYMM.pkl        # date, factor_id, value
│   │   ├── return/YYYYMM.pkl               # date, bid, rtn, srtn, *_usd, fwd_*_{1..12}m
│   │   ├── factor_list.csv
│   │   └── return_list.csv
│   └── alpha/
│       ├── core/{factor}/YYYYMM.dat        # コアファクター 123 本
│       ├── ai/ai_v1/YYYYMM.dat             # AI スコア（月末スナップショット）
│       ├── alt/{id}_{name}/YYYYMM.dat      # オルタナティブファクター 36 本
│       ├── cgo/{cgo_Nm}/YYYYMM.dat         # Capital Gain Overhang
│       ├── composite/{score}/YYYYMM.dat    # 合成スコア v1（comp_ew 等）と、comp_ew × 自作 AI の複合スコア（composite/README.md）
│       ├── reprisk/repr_current_rri/YYYYMM.dat  # RepRisk Index（RRI）
│       ├── revision/{revision_ntm,revision_ntm_t0}/YYYYMM.dat  # NTM 予想改訂（旧 R、scripts/build_revision.py、revision/README.md）
│       ├── shareholdings/{ff_pct,promoter_pct,d12_ff,...}/YYYYMM.dat  # 保有者割合 13 本（Datastream、scripts/build_shareholdings.py、shareholdings/README.md）
│       ├── sentiment/{sent12,sent3,sent_chg,...}/YYYYMM.dat  # 従業員口コミセンチメント 6 本（scripts/build_sentiment.py、sentiment/README.md）
│       ├── macro_beta/beta_{inr,oil,oil_inr,in_rate,us_rate,em,gold,copper,vix}/YYYYMM.dat  # マクロ・ベータ 9 本（市場を制御した部分ベータ、scripts/build_macro_beta.py、macro_beta/README.md）
│       ├── daynight/{r,id,on}_{1,7_2,12_2,60_13}, lowvol_*, *_12_2_xc, vr_12_2, zon_12_2/YYYYMM.dat  # 日中 / 夜間のモメンタム・リバーサル 23 本（scripts/build_daynight.py、daynight/README.md）
│       ├── ml_core/{ridge,lasso,enet,ols}_{comp,comp_ret,comp_peer,all,sleeve}/YYYYMM.dat  # comp_ew の構成ファクターから翌月リターンを予測する線形回帰 16 本（scripts/ml_core.py、ml_core/README.md）
│       ├── holding_age/{lt_share,mean_age,cgo_st,cgo_lt,cross_gain,...}/YYYYMM.dat  # 出来高から推定した株の年齢分布と STCG / LTCG の 12 か月の崖の前後の層・2018 年の経過措置で分けた含み益 19 本（scripts/build_holding_age.py、holding_age/README.md）
│       ├── attributes/{gics,size,cap,...}/YYYYMM.dat  # 銘柄属性（data/universe 由来、アルファではない）
│       ├── my_ai/{score_name}/YYYYMM.dat  # 自作 AI モデル（india-ai-model の export、--my-ai-dir）
│       ├── my_ai_neu/{name}/YYYYMM.dat    # 自作 AI モデルの中立化版（scripts/build_neutralize.py、定義は my_ai_neu/README.md）
│       └── LIST.md
└── template/                               # フォーマット定義
```

## 銘柄コード

すべての出力の銘柄コードは BID（`IND` + 英数字 3 桁 + 数字 1 桁、計 7 桁。例 `INDAAA1`, `INDB201`）。
`data/` の全データセット（universe / barra / core / ai / alt / cgo / composite）を走査し、
SEDOL・CUSIP・ISIN・GID が混入していないことを確認済み（`gid == bid` も全期間で成立）。
スクリプトは出力時に BID 形式を検証し、不一致があれば例外で停止するため、`map_code` による変換は不要。

## 変換ルール

| 出力 | 元データ | ルール |
| --- | --- | --- |
| `univ` | `data/universe` | `weight = cap / Σcap`（浮動株調整後時価総額）。`cap` 欠損・非正は除外 |
| `bm/msci_india` | `data/universe` | `size ∈ {1, 2}` を `cap` で正規化。MSCI 公式ウェイトではなくプロキシ |
| `bm/msci_india_imi` | `data/universe` | 全銘柄を `cap` で正規化（`univ` と同一内容） |
| `risk_models/.../exposure` | `data/barra/exp` | 列名変更のみ（`yyyymm→date`, `fcd→factor_id`, `exp→value`） |
| `risk_models/.../factor_covariance` | `data/barra/fctcov` | `fcd1/fcd2` を int 化。元データ同様 **上三角 + 対角のみ**（年率 %²）。行列化時は対称補完が必要 |
| `risk_models/.../factor_return` | `data/barra/fctrtn` | `fcd` を int 化。小数表記（0.0174 = 1.74%） |
| `risk_models/.../return` | `data/barra/rtn`, `data/fx.csv` | `lag == 0` を当月、`lag == 1〜12` を将来単月リターンとして横持ち。％ → **小数** に換算。USD 建ては下記 |
| `risk_models/.../factor_list.csv` | `data/barra/barra_factor_list.csv` | `id=fcd`, `symbol=fac` の `GEMLTL_` 除去, `name=fdname` の `GEM_` 除去, `group=fgroup` の番号除去 |
| `alpha/core` | `data/factor/core` | 列ごとに 1 スコア。`-1e9` センチネルを欠損として除外。`Seasonality` は生成しない |
| `alpha/ai/ai_v1` | `data/factor/ai` | 月内最終営業日の値 |
| `alpha/alt` | `data/factor/alt/{id}` | `effective_yyyymmdd ≤ 月末` の行のみ（ルックアヘッド防止）。同一 `bid` は最新発効日を採用 |
| `alpha/my_ai` | `../india-ai-model/output` | 自作 AI モデルのスコア（日付内 z スコア）を BID 検証のうえ再書き出し。`scores.csv` を同梱し LIST.md に説明・指標を載せる。ベンダーの `alpha/ai/ai_v1` とは別グループ |
| `alpha/composite/comp_ew_{w}_ai_{..}`, `..._ai_hl1_{..}` | `composite/comp_ew`, `my_ai/ens_lgbm_dnn(_hl1)` | 2 スコアを各月 Blom 化して加重平均し再 Blom 化した複合スコア（`scripts/build_blend.py`）。定義は `alpha/composite/README.md` |
| `alpha/my_ai_neu` | `my_ai/*`, `univ/`, `attributes/gics`, `core/vola60` | 各月ユニバース内でスコアを Blom 化し、log 時価総額・`vola60`・セクターダミーへの OLS 残差を再 Blom 化（`scripts/build_neutralize.py`） |
| `alpha/attributes` | `data/universe` | `gics`（8 桁整数）/ `size` / `cap` / `shares` / `price` を数値スコアとして格納。業種・サイズ分析用 |
| `alpha/cgo`, `alpha/composite`, `alpha/reprisk` | `data/cgo`, `data/composite`, `data/reprisk` | 列ごとに 1 スコア（`YYYYMM.pkl` / `YYYYMM.csv`）。NaN 行は除外 |
| `alpha/revision` | `data/revision` | `scripts/build_revision.py`。元データの 0 埋め（欠損）を NaN に戻し、各月ユニバースに絞る（元データには将来ユニバース入りする銘柄の行がある）。`revision_ntm` は t−1 月の値（1 か月ラグ、推奨）、`revision_ntm_t0` は t 月の値（取得時点が未確認で、t+1 の改訂情報を一部含む疑い。研究用）。`build_input.py all` では生成しない |
| `alpha/shareholdings` | `data/shareholdings`（SEDOL キー） | `scripts/build_shareholdings.py`。SEDOL → BID は `build_market_panel.sedol_map`。ファイル 200806 以降、`VALDATE` が 3 か月超古い行は除外。仮置き（`strat_hold_pct` 欠損・浮動株 100）は過去 12 か月のファイルだけを見て「戦略保有なし」か欠損かを決める。変化は同じ `INFOCODE` どうしのみ。**スコア月 t にファイル t−1**（1 か月ラグ）。各月ユニバースに絞る。`build_input.py all` では生成しない |
| `alpha/macro_beta` | `data/market_panel_px`, `data/macro/daily.pkl`, `data/universe` | `scripts/build_macro_beta.py`。月末 t までの週次リターン（水曜終値、直近 104 週・最低 52 週）で `r_i = a + b_mkt·r_cw_imi + b_f·f` を推定し、GICS セクターへ経験ベイズ縮小した `b_f`。海外系列は基準日の 1 営業日前の値（`market_states.month_end_values`）、ブレントは `co3` のロール日を `cl3` の変化で置換。201401〜。各月ユニバースに絞る。生ベータ・標準誤差・Dimson 版・多変量版は `data/macro_beta/`。`build_input.py all` では生成せず `alpha/LIST.md` にも載らない |
| `alpha/daynight` | `data/price`（`data/events_cache/raw_price.pkl`）、`data/market_panel_px` の営業日・BID | `scripts/build_daynight.py`。Barardehi–Bogousslavsky–Muravyev (2026) の日中 / 夜間シグナル。調整済み始値・終値（クリップなし）から 24 時間 `log(C/C_prev)`・日中 `log(C/O)`・夜間（差）を作り、形成期間（1、7-2、12-2、60-13 か月）で足す。低（高）出来高日版、値幅制限の張り付き日を除く `_xc` 版、日中 / 夜間のボラ比 `vr_12_2`、夜間 0 の日の割合 `zon_12_2`。月末 t まで。200301〜（12-2 は 200312〜、60-13 は 200712〜）。各月ユニバースに絞る。日次の分解・フラグ・月次集計は `data/daynight/`。`build_input.py all` では生成せず `alpha/LIST.md` にも載らない |
| `alpha/sentiment` | `data/sentiment/sentiment_score_all.csv`, `factset_bid_map.csv` | `scripts/build_sentiment.py`。rcid → BID は社名マッチング + LLM 判定 + `MAP_OVERRIDES`（`accepted` 行のみ、`valid_from`/`valid_to` はスコア月に適用）。口コミ件数で加重した 12 / 3 か月平均（最低 30 / 15 件）。**月末 t は口コミ月 t−1 まで**（公表ラグ 1 か月、仮定）。ポイント・イン・タイムではない。各月ユニバースに絞る。`build_input.py all` では生成しない |

### リターン（`risk_models/GEMLT/return`）

`barra/rtn` の `rtn` / `srtn` はともに INR 建て・％表記。これを小数に直し、`fx.csv`（1USD あたり INR）で USD 建てを追加する。
さらに `lag = 1〜12` の行を将来単月リターン `fwd_*` として横持ちにする（計 52 列。一覧は `return_list.csv`）。

| 列 | 定義 |
| --- | --- |
| `rtn` | `barra/rtn.rtn / 100`（基準月 t の INR 建てトータルリターン、`lag = 0`） |
| `srtn` | `barra/rtn.srtn / 100`（基準月 t の INR 建て固有リターン、`lag = 0`） |
| `rtn_usd` | `(1 + rtn) · fx[t−1] / fx[t] − 1` |
| `srtn_usd` | `(1 + srtn) · fx[t−1] / fx[t] − 1`（機械的換算。下記注意） |
| `fwd_rtn_{k}m` | t+k 月の **単月** トータルリターン（INR、`lag = k`）。k = 1〜12 |
| `fwd_srtn_{k}m` | t+k 月の単月固有リターン（INR、`lag = k`） |
| `fwd_rtn_usd_{k}m` | `(1 + fwd_rtn_{k}m) · fx[t+k−1] / fx[t+k] − 1` |
| `fwd_srtn_usd_{k}m` | `fwd_srtn_{k}m` を同じ式で機械的に USD 換算 |

- 行は `lag = 0` を持つ銘柄。将来月の行が無い場合（期間末尾、途中で脱落した銘柄、為替レートが無い月）は NaN。
- `fwd_*_{k}m` は単月リターンなので、k ヶ月累積が必要なら `Π(1 + fwd_rtn_{i}m) − 1`（i = 1..k）と複利計算する。
- 基準月 t の `fwd_rtn_{k}m` は t+k 月ファイルの `rtn` と一致することを確認済み（INR / USD、total / specific とも）。
- `rtn` は `universe.drtn`（配当込み現地通貨リターン）と大半の銘柄で一致し、`rtn_usd` の換算式は `universe.rtn_usd` を誤差 1e-5 で再現することを確認済み。
- 固有リターンは本来ニューメレール（表示通貨）に依存しない。GEM モデルでは為替の影響は通貨ファクターに帰属し、残差である `srtn` は INR 建てでも USD 建てでも同じ値になる。`srtn_usd` / `fwd_srtn_usd_*` は「リターン列をすべて USD 換算する」用途のために機械的に作った列であり、為替リターン分だけ INR 建てから乖離する。リスク分解・固有リターン分析には INR 建てをそのまま使うことを推奨。

注意:

- `build_input.py` が作る `alpha` はユニバースで絞り込んでいない（`alt` は universe 外の銘柄を含む）。利用側で `univ` と結合すること。個別スクリプトで作るグループ（`revision`, `shareholdings`, `sentiment`, `abn_to`, `macro_beta`, `daynight` など）は各月ユニバースに絞ってある。
- `build_input.py` 以外で作るグループは `alpha/LIST.md` に載らない。定義は各グループの `README.md` を参照。
- `data/turnover`, `data/map_code` は変換対象外。

## alpha/ml_core（コアファクターの線形回帰）

`scripts/ml_core.py` で作る。`comp_ew` の構成要素と推定したコアファクター（`comp` 23 本。スリーブの正確なレシピは無く、スリーブの Blom スコアの横断面回帰で特定した**経験的な再構成**）などを特徴量に、
翌月 `drtn` を Ridge / Lasso / Elastic Net / OLS で予測した値。学習方法は `../india-ai-model` に合わせた（日付内の一様順位・欠損 0.5、ターゲットは日付内ガウス順位、拡大窓・2012-12 から年 1 回再学習・検証 12 か月・エンバーゴ 1 か月、ハイパーパラメータは検証の平均順位 IC で選ぶ）。

- 値はスコア月 t の予測（各月ユニバースの構成銘柄、2012-12〜2026-07）。`*_ret` は期待超過リターン（小数 / 月、日付内平均 0）、それ以外は予測ガウス順位。z 化はしていない。
- 学習の記録（再学習ごとのパラメータ・検証 IC・係数・非ゼロ係数の数）は `data/ml_core/{name}/{pred.pkl,fit_info.json,coefs.pkl}` と `data/ml_core/meta.json`。
- 変種の一覧と IC は `alpha/ml_core/README.md`。

## 会社環境での再生成手順（最適化の入力に使う場合）

```bash
uv run python scripts/build_input.py all                       # univ / bm / risk_models / alpha（core, ai, alt, cgo, composite, attributes, my_ai）
uv run python scripts/build_revision.py                         # alpha/revision（NTM 予想改訂、univ/ を先に作っておく）
uv run python scripts/build_shareholdings.py                    # alpha/shareholdings（data/shareholdings の CSV を先に作っておく。下記）
uv run python scripts/build_sentiment.py                        # alpha/sentiment（data/sentiment/factset_bid_map.csv が必要）
uv run python scripts/build_macro.py                            # data/macro/{daily.pkl,series.csv,monthly.pkl}（alpha ではなく市場の状態変数）
uv run python scripts/build_macro_beta.py                       # alpha/macro_beta + data/macro_beta（data/market_panel_px と data/macro/daily.pkl が必要。30 秒ほど）
uv run python scripts/build_daynight.py                         # alpha/daynight + data/daynight（data/market_panel_px と data/price が必要。raw_price のキャッシュがあれば 30 秒ほど）
uv run python scripts/ml_core.py                                # alpha/ml_core + data/ml_core（core / cgo / composite のスリーブと GEMLT の rtn から。2 分ほど）
uv run python scripts/build_input.py alpha --alpha-groups my_ai --my-ai-dir /path/to/india-ai-model/output   # 自作 AI の export 先を指定
uv run python scripts/build_blend.py --score-a composite/comp_ew --score-b my_ai/ens_lgbm_dnn     --weights 50 60 70 80 90 --name "comp_ew_{a}_ai_{b}"     --group composite
uv run python scripts/build_blend.py --score-a composite/comp_ew --score-b my_ai/ens_lgbm_dnn_hl1 --weights 50 60 70 80 90 --name "comp_ew_{a}_ai_hl1_{b}" --group composite
# AI スコアの中立化版（サイズ + vola60 + セクター）とその複合
uv run python scripts/build_neutralize.py --score my_ai/ens_lgbm_dnn --size --sector --controls core/vola60 --name ens_lgbm_dnn_neu    --group my_ai_neu
uv run python scripts/build_neutralize.py --score my_ai/ens_lgbm_dnn --size --sector                        --name ens_lgbm_dnn_neu_sz --group my_ai_neu
uv run python scripts/build_blend.py --score-a composite/comp_ew --score-b my_ai_neu/ens_lgbm_dnn_neu --weights 50 60 70 80 90 --name "comp_ew_{a}_ai_neu_{b}" --group composite
```

最適化（bax）の `fn_alpha` には `input/msci_india_imi/alpha/composite/<score>/$L.dat` を指定する（ファイル形式は bax の alpha 入力と同じ `#bid score` + 空白区切り）。

## 追加データ（2026-12）

受け取ったアーカイブ 3 つ（`prices.zip`, `shareholdings.zip`, 日次株価の `india.zip`）と Bloomberg のマクロ系列を、次のように `data/` に置いた（`data/*` は git 管理外）。

| 置き場所 | 元 | 中身・使い方 |
| --- | --- | --- |
| `data/archive/{prices.zip,shareholdings.zip,india_price.zip}` | 受け取ったまま | 元のアーカイブ（再展開用に保管）。`india_price.zip` は Notion で共有された日次株価の `india.zip` を改名したもの |
| `data/price_raw/YYYYMM.pkl` | `india_price.zip` の `india/price/` | Datastream の日次株価（200301〜202607、283 ファイル、SEDOL キー、NSE / BSE）。2026-11-30 に取り直したもので、`data/turnover_org` と同じフィードの新しい版。pandas 3 / numpy 2 で保存（数値は Decimal） |
| `data/price/YYYYMM.csv` | `scripts/convert_price.py` | 上を一時環境で CSV に変換（列名は `turnover_org` と同じ、Decimal → float 以外は無損失）。発行済株数の列は無い |
| `data/market_panel_px/` | `build_market_panel.py --price-source price` | `data/price` の終値・OHLC・売買代金で作った共有パネル（回転率は `data/turnover`）。**イベントスタディ（`experiments/event_studies`）以降の標準**。従来の `data/market_panel` は旧来の notebook の再現用に残す |
| `data/macro/macro.xlsx` | Bloomberg | インド国債・米国債 3M〜30Y、USDINR・DXY、コモディティ第 1・3 限月、SENSEX・NIFTY・SPX・SOX・VIX・MSCI World / EM / ACWI（暦日、2012-12〜2026-11） |
| `data/macro/{daily.pkl,series.csv,monthly.pkl}` | `scripts/build_macro.py` | 日次 80 系列（週末のコピー行・張り付き・取り込みミスの `GIND10YR` を除去）と系列表、月次の状態 18 個。状態は `scripts/market_states.py` の `macro_states`（月末 t に確定。インド系列は月末のインド最終取引日、海外系列はその 1 営業日前まで） |
| `data/macro_beta/{uni,multi,prior,factors_weekly,returns_weekly}.pkl` | `scripts/build_macro_beta.py` | 個別銘柄のマクロ・ベータ（月末 × BID の生・縮小後・標準誤差・Dimson 版・多変量版）と、推定に使った週次のファクター・株式リターン。読み方は `alpha/macro_beta/README.md` |
| `data/daynight/{daily_lr,daily_lid,daily_lon,daily_vol,daily_flags,monthly,signals}.pkl` | `scripts/build_daynight.py` | 日次の 24 時間 / 日中 / 夜間の対数リターン（営業日 × BID、float32、有効日以外 NaN）、分割調整済み出来高、ビットフラグ（有効日・夜間 0・低 / 高出来高日・値幅制限・`_xc` 除外）、月次集計、ユニバースで絞る前のシグナル。`build_daynight.load_panels` で読む。レイアウトは `alpha/daynight/README.md` |
| `data/shareholdings_raw/YYYYMM.pkl` | `shareholdings.zip` | Datastream の保有者割合（200301〜202607、283 ファイル、SEDOL キー）。pandas 3 / numpy 2 で保存されていてプロジェクト環境では読めない |
| `data/shareholdings/YYYYMM.csv` | `scripts/convert_shareholdings.py` | 上を一時環境（pandas 3）で CSV に変換したもの（Decimal → float 以外は無損失）。`build_shareholdings.py` の入力 |
| `data/revision/YYYYMM.csv` | `prices.zip` の `india/revision/` | 旧 R の `Revision_NTM`（201001〜202510）。列名だけ `revision_ntm` に小文字化（値は同一）。`build_revision.py` の入力 |
| `data/sentiment/sentiment_score_all.csv` | `prices.zip` の `india/gv/` | 従業員口コミの 13 項目センチメント（rcid × 口コミ月、2015-01〜2024-09、世界 8,712 社） |
| `data/sentiment/{ds_names.csv,match_candidates.csv,factset_bid_map.csv}` | `scripts/sentiment_match_candidates.py` ほか | 社名マッチングの材料（Datastream 名）、候補、LLM 判定後の BID ↔ rcid 対応表。**対応表は git 管理外なのでバックアップすること**（人手の修正は `build_sentiment.py` の `MAP_OVERRIDES` にも残してある） |
| `data/volume_bbg/india_volume.xlsx` | `prices.zip` の `india/gv/` | 月次売買代金（SEDOL × 月）。`data/turnover_org` から作れる売買代金と重複するため、ファクターは作っていない（参照用に保管） |

`prices.zip` のうち取り込まなかったもの:

- `india/ret/`（月次 `dret`, `sret`）、`india/barra/`（Barra エクスポージャー）: `data/barra` と重複（`dret` は `barra/rtn` の `rtn/100`、エクスポージャーは同値。ユニバース外の銘柄の行が多いだけ）。
- `india/earnings_dt/`: 決算日が 7 銘柄分だけ。
- `india/gv/` のその他（pptx / pdf / rds / xlsx の分析資料、MSCI 指数の月次、コスト表など）、`india/script/india_an.R`・`india/lib/india_lib.R`（旧 R コード。`revision` の 0 埋めや対象銘柄の確認に参照）、`BM_List.xlsx`・`msci_india*.xlsx`: 資料。
- **日次の株価は含まれていない**（日次株価は別に受け取った `india.zip` → `data/price`）。

`data/price` と従来の価格の違い（`data/market_panel` vs `data/market_panel_px`、2003-01〜2026-07）:

- 出来高・VWAP・非調整価格は `turnover_org` とほぼ同じ（非調整の値が訂正された行が約 0.5%）。累積調整係数が更新された銘柄が月 10 銘柄ほどある（以降の分割・無償増資の反映。比が一定ならリターンは変わらない）。
- 日次リターンは 99.98% のセルで一致（|差| > 1% は 685 セル、0.017%）。差はほぼ 2 銘柄（`INDGXO1` 2011〜2018、`INDACB1` 2003）で、旧来の終値が ±50% のクリップに張り付く誤りだった。新しい価格の方がきれい。
- 指数（`cw_imi`, `ew_imi`, `ew_small`）の年率は小数第 2 位まで同じ。過去の結論は変わらない。
- 従来は終値を `data/turnover`、OHLC を `turnover_org` から取っていたが、`market_panel_px` は終値・OHLC が同じ出所（値幅制限の判定などで終値 = 高値を比べられる）。

再生成（生データから）:

```bash
# shareholdings: 生 pkl → CSV（pandas 3 の一時環境で 1 回だけ）→ alpha
uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \
    python -I scripts/convert_shareholdings.py --src data/shareholdings_raw --dst data/shareholdings
uv run python scripts/build_shareholdings.py
# 日次株価: zip → 生 pkl → CSV（pandas 3 の一時環境）→ 共有パネル
unzip -j data/archive/india_price.zip 'india/price/*.pkl' -d data/price_raw
uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \
    python -I scripts/convert_price.py --src data/price_raw --dst data/price
uv run python scripts/build_market_panel.py --price-source price --panel-dir data/market_panel_px
# macro: xlsx → daily.pkl / series.csv / monthly.pkl（カレンダーは data/market_panel/daily_index.pkl）
uv run python scripts/build_macro.py
# マクロ・ベータ（共有パネル data/market_panel_px と data/macro/daily.pkl から。README も作り直す）
uv run python scripts/build_macro_beta.py
# 日中 / 夜間シグナル（data/price と共有パネルから。値幅制限の検出に data/events_cache/raw_price.pkl を作る・使う。README も作り直す）
uv run python scripts/build_daynight.py
# revision / sentiment
uv run python scripts/build_revision.py
uv run python scripts/build_sentiment.py
# sentiment の対応候補を作り直す場合（Datastream 名のダンプは pandas 3 の一時環境で）
uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \
    python -I scripts/sentiment_match_candidates.py --dump-ds-names
uv run python scripts/sentiment_match_candidates.py --batch-dir /path/to/sentiment_batches
```

いずれも `univ/`（`build_input.py univ`）と `data/universe` を先に用意しておく。`build_input.py alpha` で `univ/` を作り直したら、これら 3 グループも作り直す。
