# alphaeval

`input/template` のデータスキーマに基づくアルファ評価ライブラリ。特定のデータセットや市場に依存せず、
日付 × 銘柄のワイドパネル（`pandas.DataFrame`）で動作する。評価方法は `docs/india_tcg.md` に従う。

```txt
alphaeval/
├── io/            # input/template スキーマの読み書き（InputStore, dat/csv, risk_models）
├── dates.py       # YYYYMM ⇄ Timestamp
├── panel.py       # 期間リターン合成、フォワードリターン、ユニバースマスク
├── coverage.py    # カバレッジ
├── ic.py          # IC（Spearman / Pearson）、IC 要約、IC decay
├── quantile.py    # 分位分析（通常 / バッファ付き、等・時価・√時価ウェイト、キャップ、回転率）
├── industry.py    # 業種間・業種内分解（業種中央値 / MAD 標準化、混合比率 w、業種 R²、EW ユニバース対比の分位超過）
├── metrics.py     # Return / Risk / R/R / MaxDD / Turnover / TE / IR / β
├── report.py      # アルファ横断レポート（Q5 EW/CW 超過・Q5−Q1・税後・IC の累積図、年率棒グラフ、指標表。drtn/srtn 対応）
├── walsh.py       # ブール型ルールの Walsh 分解（交互作用プロファイル、予測回転率・二次コスト、打ち切り、持続性の実測）
├── event.py       # イベントスタディ（日次パネル読み込み、サイズ×セクターのマッチ基準、異常リターン、イベント窓、CAR のクラスタ t・BMP、カレンダータイム、市場全体イベントの置換検定、BH）
├── tax/
│   ├── schedule.py  # 税率スケジュール（インド FPI プリセット、CSV 読み込み、定数）
│   └── ledger.py    # FIFO ロット台帳による税控除後シミュレーション
└── pipeline.py    # evaluate_alpha: 上記を一括実行
```

## データ規約

| オブジェクト | 形 | 意味 |
| --- | --- | --- |
| `universe` / `benchmark` | 日付 × 銘柄（ウェイト、非構成銘柄は NaN） | `univ/` `bm/{name}/` の `dat` |
| `score` | 日付 × 銘柄（スコア、欠損は NaN） | `alpha/{name}/` の `dat` |
| `returns` | 日付 × 銘柄（小数） | 行 `t` は「`t` で終わる期間のリターン」 |
| `weights` | 日付 × 銘柄（合計 1） | 行 `t` は「`t` 時点のリバランス後ウェイト」で、次の期間に適用 |

- 日付は `YYYYMM`（月末扱い）/ `YYYYMMDD` の整数でも `Timestamp` でもよい。内部では `DatetimeIndex` に揃える。
- 順位パーセンタイルは中央順位 `(rank − 0.5) / N`。「上位 20%」は `p ≥ 0.8`。
- 分位番号は **`Q5`（`Q{n}`）が最上位（スコア高）**、`Q1` が最下位（合成スコア仕様書と同じ規約）。`QuantileResult.top` / `.bottom` にラベルが入る。`q1_is_top=True` で旧規約（`Q1` が最上位）。`higher_is_better=False` でスコアの向きを反転。

## 使い方

```python
from alphaeval import InputStore, evaluate_alpha, india_tax_schedule

store = InputStore("input/msci_india_imi")
univ = store.universe(200812, 202606)
bm = store.benchmark("msci_india", 200812, 202606)
rtn = store.returns("GEMLT", "rtn", 200812, 202607)  # 評価に使う 1 か月先まで読む
score = store.alpha("core/roe_act", 200812, 202606)

res = evaluate_alpha(
    score,
    univ,
    rtn,
    bm,
    n_quantiles=5,
    buffers=(0.0, 0.1, 0.2),  # 通常分位 + バッファ付き
    scheme="equal",  # "size" / "sqrt_size" も可（size 省略時は univ のウェイトを使う）
    max_weight=None,  # 分位内 1 銘柄上限
    tax_schedule=india_tax_schedule("trust"),  # FPI 区分に応じて "company"
    tax_quantiles=(1,),  # 税シミュレーションを行う分位
    cost_buy=0.0015,
    cost_sell=0.0025,  # 手数料 + STT + スプレッド等
    burn_in=12,  # 初期化バイアス回避（§5.4）
)
res.coverage_summary  # カバレッジ
res.ic_summary  # ホライズン別 IC（mean / std / ICIR / t 値 / hit rate）
res.summary  # バッファ × 分位ごとの基本指標 + 税控除後指標
res.quantiles[0.1].returns  # バッファ 0.1 の分位別リターン系列
res.tax[
    (0.0, 1)
].annual  # 税務年度別（グロス / コスト後 / 税後、回転率、短期比率、繰越）
res.tax[(0.0, 1)].realized  # ロット単位の実現損益（監査・再計算用）
```

部品を個別に使う例:

```python
from alphaeval import (
    quantile_analysis,
    performance_table,
    portfolio_returns,
    simulate_after_tax,
    constant_tax_schedule,
)

q = quantile_analysis(
    score, rtn, univ, n_quantiles=5, buffer=0.1, scheme="sqrt_size", max_weight=0.05
)
table = performance_table(q.returns, portfolio_returns(bm, rtn), q.turnover)
sim = simulate_after_tax(
    q.weights[1],
    rtn,
    constant_tax_schedule(0.2392, 0.1495),
    cost_buy=0.001,
    cost_sell=0.002,
)
```

## 税シミュレーションの仕様（`docs/india_tcg.md` §4）

- 価格は `returns` から作る価格指数（`Π(1 + r)`）。配当込みリターンを渡すと配当分もキャピタルゲインに含まれる。
- 売却は FIFO でロット充当。長期判定は日付ベース `sell > acq + ltcg_months`（12 か月ちょうどは短期）。
- 税額は税務年度内の累計損益に相殺ルール（短期損失 → 短期益 → 長期益、長期損失 → 長期益のみ）を適用し、
  年初来累計税額の差分として月次に計上する（損失実現月は税の戻し）。未使用損失は年度末に繰越（既定 8 年で失効）。
- 出力は `monthly`（`r_gross` / `r_net_tc` / `r_net`、回転率、コスト、税、未実現損益、清算時税額）、
  `annual`（短期比率、繰越）、`realized`（ロット単位）、`trades`。
- ウェイトは外生なので税を意識した売却先送りは反映しない（評価のみ）。

## テスト

```bash
uv run pytest
```

## 最適化出力（bax）の評価: `alphaeval.bax`

最適化システム bax の出力ディレクトリ（`A*.dat` `O*.dat` `S*.dat` `me_*.dat` `op_*.dat` `st_*.dat` `bc.txt`）を読み、
パフォーマンス・エクスポージャー・保有・寄与・アルファ実現度・税控除後を評価する。ファイル仕様と単位の規約は
`bax/reader.py` の冒頭に記載。ウェイト・リターン・回転率・コスト・`omega` は小数に変換して返す。

```python
from alphaeval.bax import BaxOutput, evaluate_bax, after_tax
from alphaeval import InputStore, india_tax_schedule

out = BaxOutput("bax/output/v0")
store = InputStore("input/msci_india_imi")
sector = (store.alpha("attributes/gics") // 1_000_000).reindex(
    index=out.rebalance_dates
)

res = evaluate_bax(
    out,
    mapping=sector,
    tax_schedule=india_tax_schedule("trust"),
    tax_returns=store.returns("GEMLT", "rtn"),
)  # 税は INR 建てリターンで評価
res.summary  # 年率リターン、超過（コスト前後）、実現 TE / 推定 TE、IR、コストドラッグ、回転率 …
res.yearly  # 年別
(
    res.exposures["risk_index"],
    res.exposures["industry"],
)  # アクティブエクスポージャー統計と制約への張り付き
res.holdings  # 銘柄数、集中度、上下限への張り付き
res.contributions, res.group_contributions  # 銘柄・業種別の寄与
res.alpha_ic  # アルファスコアと翌月リターンの順位相関
res.tax.annual, res.tax_table  # 税務年度別、税控除後の月次表
```

使い方の Notebook: `notebooks/bax_evaluation_example.ipynb`。

### 最適化条件（NAV・制約）の確認

`bc.txt` の全パラメータ（説明書の項番 1〜105）をカタログ化している（`bax/params.py`）。

```python
out.settings()  # NAV、TE 目標、個別・業種・リスクインデックス制約、回転率、コスト、アルファ、期間 を解釈付きで一覧
out.describe_params()  # 全パラメータの値・既定値・既定値との差分（is_default）・説明
out.initial_nav()  # 最初の op ファイルの NAV
```

### リスクモデルによる分解（Style / Industry / Country / Currency / Market / Specific）

`A` ファイルのアクティブエクスポージャー（接頭辞 R = Style、I = Industry、C = Country、c = Currency）を
`factor_list.csv` のファクター ID に対応付け、超過リターンと推定リスクをグループ別に分解する。

```python
from alphaeval.bax import factor_attribution, risk_decomposition

fl = store.factor_list("GEMLT")
groups, per_factor = factor_attribution(
    out, store.factor_return("GEMLT"), fl
)  # 超過リターン（コスト前）= Σ x_k f_k + specific
rd = risk_decomposition(
    out, lambda d: store.factor_covariance("GEMLT", d), fl
)  # omega² = x'Fx（グループ別）+ specific
```

## アルファ横断レポート: `alphaeval.report`

スコアごとに `compute_alpha_report` で系列を作り、複数スコアをまとめて図表にする。リターン種別は辞書で渡す
（例: `{"drtn": トータルリターン, "srtn": 固有リターン}`）。累積は `drtn` が複利累積、`srtn` が累和。

```python
from alphaeval import (
    compute_alpha_report,
    plot_cumulative,
    plot_cross_alpha_bars,
    summary_table,
    india_tax_schedule,
)

returns = {
    "drtn": store.returns("GEMLT", "rtn"),
    "srtn": store.returns("GEMLT", "srtn"),
}
reports = {
    name: compute_alpha_report(
        name,
        store.alpha(path),
        univ,
        bm,
        returns,
        tax_schedule=india_tax_schedule("trust"),
        cost_buy=0.0015,
        cost_sell=0.0025,
        burn_in=12,
    )
    for name, path in {
        "comp_ew": "composite/comp_ew",
        "ai": "my_ai/ens_lgbm_dnn",
    }.items()
}
plot_cumulative(
    reports
)  # Q5 EW 超過 / Q5−Q1 / Q5 CW 超過 / 税控除後 / IC（累和・移動平均）× drtn, srtn
plot_cross_alpha_bars(reports)  # 同じ指標の年率（IC は平均）をスコア横断の棒グラフで
summary_table(reports)  # 行 = スコア、列 = (リターン種別, 指標) の表
```

## イベントスタディ: `alphaeval.event`

日次パネルを読む `load_daily_panel` と、日付 × 銘柄のワイドパネル向けの関数からなる。`scripts/` には依存しない。
日次パネルは既定で **新しい価格データ（`data/price`）から作った `data/market_panel_px/`** を読む
（`uv run python scripts/build_market_panel.py --price-source price --panel-dir data/market_panel_px`）。
旧価格ソースの `data/market_panel/` は過去のノートブックの再現用で、`load_daily_panel("data", panel_dir="market_panel")`
と明示したときだけ使う。

```python
from alphaeval.event import (
    load_daily_panel, matched_benchmark, abnormal_returns, membership_events,
    event_window, event_sigma, car_summary, calendar_time_alpha, market_event_test,
    plot_caar, bh_adjust,
)

p = load_daily_panel("data")  # data/market_panel_px。ret（クリップ済み）/ ret_raw / member / size / sector / index
# 追加フィールド: load_daily_panel("data", extra_fields=("turnover", "value"), monthly_fields=("drtn",))
bench = matched_benchmark(p.ret, p.size, p.sector, p.member)  # サイズ区分 × GICS の EW（自分を除く）
ar = abnormal_returns(p.ret, "matched", matched=bench)  # "market"（cw_imi 等）/ "market_model" も可
ev = membership_events(p.monthly["cap"], p.days).query("kind == 'entry'")  # 列 bid / date
w = event_window(ar, ev, pre=60, post=60)  # 行 = イベント、列 = 相対日
table = car_summary(w, ev, sigma=event_sigma(ar, ev))  # all / IS / OOS / ex2020 × 区間
table["q"] = bh_adjust(table["p_c"])  # 検定の族の中で BH
ct = calendar_time_alpha(ev, p.ret, p.market("cw_imi"), hold=(1, 60), matched=bench)
plot_caar({"採用": w}, start=-60)

# 市場全体のイベント（予算・RBI など）はイベント日を 1 観測として非イベント日の無作為抽出と比べる
res = market_event_test(p.market("cw_imi"), budget_dates, window=(0, 0), same_month=True)
```

規約と注意:

- 相対日 0 は `date` 以上の最初の営業日。取引時間後の発表は `strict=True`（翌営業日が 0 日目）。日次パネルは平日のみで、
  土曜の特別取引（2020-02-01・2025-02-01 の予算日など）は入っていない（月曜の終値前日比に含まれる）。
- 主要な検定は `car_summary` の `t_c` / `p_c`（同じ日のイベントを平均してから日付間で t）。`bmp_t` は横断相関を
  無視するので大きく出やすい。窓が重なる長期 CAR は `cluster="month"` や `calendar_time_alpha`（NW t）でも確認する。
- `ret` は |r| ≤ 0.5 でクリップ済み。値幅制限やサーキットの研究は `ret_raw`（クリップなし）を使う。
- `size` / `sector` は非構成の月も前後の値で埋めている（採用前・除外後の銘柄に基準を与えるため。採用前のサイズ区分は
  わずかに先読み）。基準の構成は `member` の銘柄だけ。
- `membership_events` の採用・除外は月末スナップショットで分かるもので、MSCI の実際の発表日（約 2 週間前）ではない。
- 市場全体のイベントの `market_event_test` は 1 日付 = 1 観測。イベントが 20 個程度なら検出力は低く、部分期間（IS など）で
  数個しか無いと t 値は意味を持たない。`p_perm`（非イベント日の無作為抽出、`same_month=True` で月を揃える）を主に見る。
- 列は月次ユニバースに一度でも入った全 BID（1063）。2003-01〜2026-07、5836 営業日。
