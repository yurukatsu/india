# 中立化スコア

各月ユニバース内でスコアを Blom 正規化し、説明変数（Blom 化した連続変数 + セクターダミー）に OLS 回帰した残差を再 Blom 化したもの。`scripts/build_neutralize.py` で生成。

| スコア | 元スコア | 説明変数 | 期間 |
| --- | --- | --- | --- |
| `d12_ff_neu` | `shareholdings/d12_ff` | log 時価総額, core/mom1, core/mom12_1, core/tover, core/vola60, core/bp_est, core/ep_est, core/rev3r, core/illiq, abn_to/abn_to, GICS セクターダミー | 200907〜202607 |
| `d12_invst_neu` | `shareholdings/d12_invst` | log 時価総額, core/mom1, core/mom12_1, core/tover, core/vola60, core/bp_est, core/ep_est, core/rev3r, core/illiq, abn_to/abn_to, GICS セクターダミー | 200907〜202607 |

**注意（`experiments/shareholdings`）**: 元スコアは変化 0 の銘柄が 4〜6 割を占める。中立化すると、0 の銘柄の並びが制御変数の当てはめ値で決まり、
元スコアに無い情報が混ざる（`d12_invst_neu` は変化 0 の銘柄の中で IC −0.021、全体の IC はほぼ 0）。評価の診断用に残しており、素材としては使わない。
疎なスコアの制御には、Fama–MacBeth か、調整済みリターンとの IC を使う。
