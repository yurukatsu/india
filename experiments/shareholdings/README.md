# 保有者割合の変化（d12_ff・d12_invst）の検証

`alpha/shareholdings/`（Datastream の戦略保有の内訳、13 本）のうち、素の翌月 IC が目立った `d12_ff`（浮動株比率の 12 か月変化）と
`d12_invst`（投資会社の戦略保有の 12 か月変化）が、規模・業種・既存ファクターを制御しても残る、`comp_ew` に上乗せできる情報かを確かめる。

- スコア生成: `scripts/build_shareholdings.py` → `input/msci_india_imi/alpha/shareholdings/`（`LAG = 1` 適用済み）
- 中立化版（診断用。素材には使わない、下記）: `build_neutralize.py` → `alpha/shareholdings_neu/{d12_ff_neu,d12_invst_neu}`
  （log 時価総額・mom1・mom12_1・tover・vola60・bp_est・ep_est・rev3r・illiq・abn_to・セクター）
- 複合: `build_blend.py` → `alpha/composite/comp_ew_{90,80}_d12ff_{10,20}`、`comp_ew_{90,80}_d12invstneg_{10,20}`
  （−`d12_invst` は今回 `build_blend.py` に足した `--negate-b` で符号を反転）
- 評価: `01_shareholdings.ipynb`（期間 2009-07〜2026-07、IS = 〜2017、OOS = 2018〜（どの表もスコア月で区切る）、t 値は Newey–West ラグ 6）
- 複合の評価はノートブック内で同じ `blend_scores` から作ったメモリ上の版で行う。ファイルは保有者割合の無い 2009-06 以前の月を持たず、
  そのまま評価すると税シミュレーションのバーンインが `comp_ew` と非対称になり、税控除後の差が上振れする（下記）。2009-07 以降はファイルと一致する。

```bash
uv run python scripts/build_shareholdings.py
uv run python scripts/build_neutralize.py --score shareholdings/d12_ff --size --sector --controls core/mom1 core/mom12_1 core/tover core/vola60 core/bp_est core/ep_est core/rev3r core/illiq abn_to/abn_to --name d12_ff_neu --group shareholdings_neu --start 200801 --end 202607
uv run python scripts/build_neutralize.py --score shareholdings/d12_invst --size --sector --controls core/mom1 core/mom12_1 core/tover core/vola60 core/bp_est core/ep_est core/rev3r core/illiq abn_to/abn_to --name d12_invst_neu --group shareholdings_neu --start 200801 --end 202607
uv run python scripts/build_blend.py --score-a composite/comp_ew --score-b shareholdings/d12_ff --weights 90 80 --name "comp_ew_{a}_d12ff_{b}" --group composite --start 200801 --end 202607
uv run python scripts/build_blend.py --score-a composite/comp_ew --score-b shareholdings/d12_invst --negate-b --weights 90 80 --name "comp_ew_{a}_d12invstneg_{b}" --group composite --start 200801 --end 202607
```

## 結論

**`d12_ff`・`d12_invst` とも、規模・業種・既存ファクターを制御すると有意でなくなる。素材としての採用は見送り。**
`comp_ew` 90 : −`d12_invst` 10 は税控除後の Q5 EW 超過を +0.058%/月（名目 t 2.7）改善し、並べ替えのプラセボは上回る（p ≈ 0.005〜0.01）。
ただし `d12_invst` とその符号は同じデータで 13 本から選んだもので、その選択を補正すると有意でない（Bonferroni / Holm p ≈ 0.10）。
OOS は t 1.5 に弱まり、IC と Q5−Q1 は動かないので、ウォッチリストに残すだけにする。

| | IC（t、IS / OOS） | FM 規模・業種 t | FM 全制御 t（IS / OOS） | 調整 IC 全制御 t | Q5 EW 超過 | 税控除後 Q5 EW 超過 | 回転率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `comp_ew` | 0.068（7.8、6.6 / 5.1） | | | | 12.6% | 7.8% | 4.0 |
| `d12_ff` | 0.010（1.9、3.0 / 0.1） | 1.1 | 1.1（1.9 / −0.6） | 1.3 | 2.4% | −0.5% | 2.4 |
| −`d12_invst` | 0.011（2.8、2.0 / 2.0） | 2.0 | 1.3（1.1 / 0.6） | 0.8 | 5.4% | 2.5% | 1.9 |
| `comp_ew` 90 : `d12_ff` 10 | 0.069 | | | | 12.9% | 8.1%（Δ +0.026%/月、t 1.2、OOS −0.2） | 4.0 |
| `comp_ew` 90 : −`d12_invst` 10 | 0.068 | | | | 13.3% | 8.5%（Δ +0.058%/月、名目 t 2.7、IS 2.3 / OOS 1.5。選択補正後 p ≈ 0.10） | 3.95 |
| `comp_ew` 80 : −`d12_invst` 20 | 0.068 | | | | 13.3% | 8.4%（Δ +0.057%/月、t 1.8） | 3.9 |

- 列の意味:
  - FM: 翌月 drtn を Blom 化スコア + 制御変数に回帰した Fama–MacBeth の t 値。
  - 全制御: log 時価総額・セクター・core 8 本（mom1・mom12_1・vola60・tover・bp_est・ep_est・rev3r・illiq）・abn_to・comp_ew。
  - 調整 IC: 素のスコアと、全制御に回帰した翌月リターンの残差との順位 IC。
  - t 値はすべて NW（ラグ 6）。`build_shareholdings.py` の参考表や `summary_table` の IC t（素の t）とは違い、`d12_ff` は素の t 2.2 → NW 1.9、`d12_invst` は −2.5 → −2.8。
  - 複合の Δ は `comp_ew` との月次差の平均（%/月）。複合はメモリ上の版。
- **多重検定**: 13 本の素の IC で Holm 補正すると、`d12_invst` p 0.066、`d12_ff` p 0.69。全制御の FM では Holm 補正後の最小 p が 0.23 で、制御後も有意で IS と OOS がそろうスコアは無い。
- **`d12_invst`**: 効きの半分は規模・業種、残りの多くはモメンタムで説明される（投資会社は上がった銘柄を減らす。`mom12_1` だけ足すと FM t 2.0 → 1.2）。IC は 12 か月先まで平坦で、短期のイベント（オーバーハング解消）ではなく、遅い特性の代理であることと整合する。
- **`d12_ff`**: 効きは 2018 年以降に消えている。`d12_invst` と順位相関 −0.56 の同じ現象で、投資会社の変化が無い銘柄では IC 0.002。プロモーターや PSU の売り出しの情報ではない。
- **疎なスコアの中立化・残差 IC は使えない**: 0 が 4〜6 割を占めるスコアを中立化（`build_neutralize.py`）したり、`comp_ew` に回帰して残差をとったりすると、0 の銘柄の並びが制御変数の当てはめ値で決まり、偽の IC が混ざる。
  - `neg_d12_invst_neu` は、変化 0 の銘柄の中だけで IC −0.021（t −2.0）。
  - `abn_to` と同じ方法の残差 IC は、−`d12_invst` で符号が逆になる（−0.010）。
  - 疎なスコアの制御には、FM か調整済みリターンとの IC を使う。
- **複合の上乗せ**:
  - プラセボ: `d12_invst` を各月並べ替えた 90:10 の税控除後の差は、無条件 200 本で平均 +0.002%/月（標準偏差 0.016）、
    サイズ × `mom12_1` × `comp_ew` の三分位内 100 本で平均 +0.008（同 0.017）。実際の +0.058 の p は 0.005 / 0.010 で、混ぜ方の機械的な効果ではない。
  - 選択の補正: 13 本 × 2 符号の 90:10 を掃引すると −`d12_invst` が 26 本中で最大（次は +0.031、t 1.0）。名目 p 0.007 を 13 本で補正すると p ≈ 0.095。
    素の IC の符号でそろえた `ff_pct`・−`govt_pct`・−`promoter_pct` の複合は IS t > 2 なのに OOS が負で、事後に符号を選ぶと IS が膨らむ。
  - 向き: 符号を逆にした +`d12_invst` の 90:10 は −0.042%/月（t −1.8）。上乗せの大半は向きによるもので、機械的な部分は約 +0.01%/月。
  - ただし 80:20 で上乗せが増えず、ΔIC・ΔQ5−Q1 は |t| < 1.3。
  - ファイルの複合をそのまま評価すると、バーンインの非対称で税控除後の差が上振れする（90 : −`d12_invst` 10 で +0.064、t 2.8。90 : `d12_ff` 10 で +0.033、t 1.4）。
    差は評価の初月に集中し、課税前の差は変わらない。bax などでファイルを使うときは、`comp_ew` も 2009-07 から始めるか、同じ埋め方の版を使う。
- **（探索的）欠損の銘柄**: `comp_ew` の Q5 のうち保有者割合が欠損の銘柄（12%）は、残りより +0.57%/月（t 2.4）、規模・業種・`mom12_1` 調整後も +0.60%/月（t 2.6）高い。
  ただし IS は t 0.8〜1.0 で OOS（2018〜）に集中し、事後に見つけた 1 つの比較で、欠損も無作為でない（上場直後と Datastream に紐付かない銘柄。大型株も含む）。仮説として扱う。
- **注意（ライブラリ全体）**: `alphaeval.panel.forward_returns` は t + 1 のリターンファイルに無い銘柄（多くはユニバースから外れる銘柄、翌月平均 −6%）を落とす。
  レビューでの再計算では、`fwd_rtn_1m` で補っても −`d12_invst` の全制御 FM t 1.3 → 1.2、複合の ΔQ5 EW t 2.5 → 2.6 で、結論は変わらない。

詳細はノートブックの所見を参照。

## 次の候補

1. （探索的な仮説）`comp_ew` の Q5 で保有者割合が欠損の銘柄が強い理由の確認。保有者割合と無関係な上場後の経過月数（IPO 効果）で定義し直し、紐付けの偏りと分けて、規模・業種・`mom12_1` を制御した FM で見る
2. `comp_ew` 90 : −`d12_invst` 10 を、2027 年以降のデータで、事前に固定した 90:10 だけ再評価する（選択の補正が不要な唯一の検定）。bax での比較は、それまで保留
3. `forward_returns` がユニバースから外れる銘柄の翌月リターンを落とす件を、ライブラリとして直すか明記するかを決める（全実験に共通）
4. 取引所の四半期の保有パターン（FII・DII・プロモーターの質入れ）の入手を検討する。Datastream の戦略保有は 5% 超の大口だけで、FII の増減は捉えていない
