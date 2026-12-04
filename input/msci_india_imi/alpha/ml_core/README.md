# コアファクターの線形回帰（ml_core）

`scripts/ml_core.py` で生成。旗艦アルファ `composite/comp_ew` の構成要素（コアファクター）を特徴量に、翌月リターン（GEMLT `rtn` = `drtn`、配当込み）を
Ridge / Lasso / Elastic Net / OLS で予測した値。学習方法は `../india-ai-model`（`common/{features,walkforward,runner}.py`、`models/ridge/model.py`）に合わせた。

## 学習方法

| 項目 | 内容 |
| --- | --- |
| 特徴量 | 各月ユニバースの構成銘柄の中で一様順位 `(rank − 0.5) / n`（同順位は平均順位、欠損は 0.5） |
| `peer` | 上に加えて、各特徴量の順位から GICS 産業グループ（`attributes/gics // 10000`）内の平均順位を引いた偏差（グループ内の非欠損 3 銘柄以上）を日付内で一様順位にしたもの（`{f}_pr`） |
| ターゲット | `gauss`: 翌月 `drtn` の日付内ガウス順位 `Φ⁻¹((rank − 0.5) / n)`。`ret`: 翌月 `drtn` を日付内 1% / 99% 点で winsorize し日付内平均を引いた超過リターン（小数 / 月）。どちらも構成銘柄のうちリターンのある銘柄が 50% 未満の月は使わない |
| 分割 | 月末グリッド上の拡大窓。学習開始 2007-01、初回再学習 2012-12、12 か月ごと。再学習点 T（位置 iT）で検証 = スコア月 iT−12〜iT−1、学習 = 2007-01〜iT−14（エンバーゴ 1 か月）、予測 = iT〜iT+11。学習の最後のターゲット（月 iT−13 のリターン）は検証の最初のスコア月より前に確定し、検証の最後のターゲットは T に確定する |
| 選択 | 再学習ごとに、検証期間の日付別順位 IC（予測 vs ターゲット）の平均が最大のパラメータ。検証期間は学習に戻さない |
| グリッド | Ridge `alpha` ∈ {1, 10, 10², 10³, 10⁴, 10⁵}。Lasso `alpha` ∈ 10⁻⁵〜10⁻¹（対数で 9 点）。Elastic Net は同じ `alpha` × `l1_ratio` ∈ {0.1, 0.5, 0.9}。OLS は調整なし。`ret` ターゲットは学習期間の標準偏差で割って学習し、予測と係数を元の単位に戻す（Lasso / Elastic Net の `alpha` を単位に依らなくするため。Ridge / OLS は結果が変わらない） |

## 特徴量セット

| セット | 中身 |
| --- | --- |
| `comp`（23 本） | `rev1p` `rev1r` `rev3p` `rev3r` / `mom12_1` `mom12` `mom60` `cgo_13m` `cgo_24m` `cgo_36m` `cgo_60m` / `xfin_bs` `xfin_cf` `xfin_sp` `dp_act` `dp_est` `npop` `npy` `gpy` `doe` `ta_grw_fy` `noa_grw_fy` `csi`。**スリーブの正確なレシピはリポジトリに無く、経験的な再構成**（各スリーブの Blom スコアを全コア・CGO の Blom スコアにプールした横断面回帰で特定。`sleeve_a` R² 0.92、`sleeve_b` 0.76、`sleeve_d` 0.89）に、相関の高い近縁ファクターを加えたもの |
| `sleeve`（3 本） | `composite/sleeve_a`・`sleeve_b`・`sleeve_d`（`comp_ew` の等ウェイトを学習で置き換える比較用。2008-01 から） |
| `all`（133 本） | コア 123 本 + CGO 16 本から、2007〜2026 のユニバース内で欠損率 50% 超の 6 本（`ltg`, `ois_est`, `rd_ta`, `rdp`, `roa_est`, `roic_est`）を除いたもの |

## スコア

値はスコア月 t（各月ユニバースの構成銘柄、2012-12〜2026-07、164 か月）。z 化していない。

| スコア | モデル | 特徴量 | ターゲット | 値 |
| --- | --- | --- | --- | --- |
| `ridge_comp` / `lasso_comp` / `enet_comp` / `ols_comp` | Ridge / Lasso / EN / OLS | `comp` | `gauss` | 予測ガウス順位（主の仕様） |
| `ridge_comp_ret` / `lasso_comp_ret` / `enet_comp_ret` / `ols_comp_ret` | 同上 | `comp` | `ret` | 期待超過リターン（小数 / 月） |
| `ridge_comp_peer` / `lasso_comp_peer` / `enet_comp_peer` | Ridge / Lasso / EN | `comp` + 産業グループ内偏差（46 本） | `gauss` | 予測ガウス順位 |
| `ridge_all` / `lasso_all` / `enet_all` | Ridge / Lasso / EN | `all` | `gauss` | 予測ガウス順位 |
| `ridge_sleeve` / `ols_sleeve` | Ridge / OLS | `sleeve` | `gauss` | 予測ガウス順位 |

## 確認用の IC（翌月 `drtn`、スコア月 2012-12〜2026-06 の 163 か月、各月ユニバース）

t は Newey–West（ラグ 6）。Δ は同じ月の `comp_ew` との差。順位相関は `comp_ew` との日付内順位相関の平均。
ポートフォリオ（分位・税控除後）の評価はこれから。

| スコア | IC | t | 2012-12〜2017 | 2018〜 | Δ IC | Δ t | `comp_ew` との相関 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `comp_ew`（参考） | 0.056 | 7.0 | 0.065 | 0.051 | | | |
| `ridge_comp` | 0.066 | 6.5 | 0.077 | 0.060 | +0.010 | 2.1 | 0.79 |
| `lasso_comp` | 0.068 | 7.3 | 0.074 | 0.065 | +0.012 | 2.6 | 0.75 |
| `enet_comp` | 0.065 | 6.4 | 0.072 | 0.062 | +0.009 | 1.8 | 0.75 |
| `ols_comp` | 0.068 | 7.9 | 0.073 | 0.066 | +0.012 | 2.6 | 0.75 |
| `ridge_comp_ret` | 0.062 | 6.6 | 0.074 | 0.054 | +0.005 | 1.0 | 0.75 |
| `lasso_comp_ret` | 0.062 | 7.4 | 0.073 | 0.055 | +0.005 | 0.9 | 0.69 |
| `enet_comp_ret` | 0.064 | 7.8 | 0.074 | 0.059 | +0.008 | 1.4 | 0.70 |
| `ols_comp_ret` | 0.062 | 8.7 | 0.063 | 0.061 | +0.006 | 0.8 | 0.66 |
| `ridge_comp_peer` | 0.065 | 7.3 | 0.067 | 0.063 | +0.008 | 1.6 | 0.71 |
| `lasso_comp_peer` | 0.065 | 7.4 | 0.065 | 0.066 | +0.009 | 1.7 | 0.70 |
| `enet_comp_peer` | 0.062 | 6.5 | 0.062 | 0.062 | +0.006 | 1.1 | 0.70 |
| `ridge_all` | 0.065 | 6.0 | 0.069 | 0.062 | +0.008 | 1.2 | 0.62 |
| `lasso_all` | 0.067 | 5.9 | 0.065 | 0.068 | +0.011 | 1.4 | 0.59 |
| `enet_all` | 0.066 | 5.7 | 0.063 | 0.068 | +0.010 | 1.3 | 0.61 |
| `ridge_sleeve` | 0.054 | 7.2 | 0.062 | 0.049 | −0.003 | −1.5 | 0.95 |
| `ols_sleeve` | 0.052 | 7.5 | 0.061 | 0.047 | −0.004 | −1.5 | 0.92 |

## 出力

| 置き場所 | 中身 |
| --- | --- |
| `alpha/ml_core/{name}/YYYYMM.dat` | `#bid {name}` + `bid value` |
| `data/ml_core/{name}/pred.pkl` | `date`, `bid`, `score`, `T`（どの再学習点のモデルか） |
| `data/ml_core/{name}/fit_info.json` | 再学習ごとの学習・検証の期間と標本数、選んだパラメータ、検証 IC、非ゼロ係数の数、収束したか、グリッド全体の検証 IC |
| `data/ml_core/{name}/coefs.pkl` | 再学習点 × (`intercept` + 特徴量) の係数（`ret` は小数 / 月の単位、`gauss` はガウス順位の単位。特徴量は 0〜1 の一様順位） |
| `data/ml_core/meta.json` | 特徴量セット、`all` から落としたファクターと欠損率、ウォークフォワードの設定と分割表、グリッド、各変種の期間 |

```bash
uv run python scripts/ml_core.py                              # 全 16 本（2 分ほど）
uv run python scripts/ml_core.py --variants ridge_comp lasso_comp --no-alpha   # 一部だけ、alpha を書かない
```
