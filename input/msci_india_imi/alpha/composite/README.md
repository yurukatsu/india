# 複合スコア

## `composite/comp_ew` × `my_ai/ens_lgbm_dnn`

`composite/comp_ew`（A）と `my_ai/ens_lgbm_dnn`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_50_ai_50` | 50% | 50% | 201212〜202607 |
| `comp_ew_60_ai_40` | 60% | 40% | 201212〜202607 |
| `comp_ew_70_ai_30` | 70% | 30% | 201212〜202607 |
| `comp_ew_80_ai_20` | 80% | 20% | 201212〜202607 |
| `comp_ew_90_ai_10` | 90% | 10% | 201212〜202607 |

## `composite/comp_ew` × `my_ai/ens_lgbm_dnn_hl1`

`composite/comp_ew`（A）と `my_ai/ens_lgbm_dnn_hl1`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_50_ai_hl1_50` | 50% | 50% | 201212〜202607 |
| `comp_ew_60_ai_hl1_40` | 60% | 40% | 201212〜202607 |
| `comp_ew_70_ai_hl1_30` | 70% | 30% | 201212〜202607 |
| `comp_ew_80_ai_hl1_20` | 80% | 20% | 201212〜202607 |
| `comp_ew_90_ai_hl1_10` | 90% | 10% | 201212〜202607 |

## `composite/comp_ew` × `my_ai_neu/ens_lgbm_dnn_neu`

`composite/comp_ew`（A）と `my_ai_neu/ens_lgbm_dnn_neu`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_50_ai_neu_50` | 50% | 50% | 201212〜202607 |
| `comp_ew_60_ai_neu_40` | 60% | 40% | 201212〜202607 |
| `comp_ew_70_ai_neu_30` | 70% | 30% | 201212〜202607 |
| `comp_ew_80_ai_neu_20` | 80% | 20% | 201212〜202607 |
| `comp_ew_90_ai_neu_10` | 90% | 10% | 201212〜202607 |

## `composite/comp_ew` × `hc/hc_all`

`composite/comp_ew`（A）と `hc/hc_all`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_hc_10` | 90% | 10% | 200801〜202606 |
| `comp_ew_80_hc_20` | 80% | 20% | 200801〜202606 |
| `comp_ew_70_hc_30` | 70% | 30% | 200801〜202606 |

## `composite/comp_ew` × `hc_neu/hc_all_neu`

`composite/comp_ew`（A）と `hc_neu/hc_all_neu`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_hcneu_10` | 90% | 10% | 200801〜202606 |
| `comp_ew_80_hcneu_20` | 80% | 20% | 200801〜202606 |
| `comp_ew_70_hcneu_30` | 70% | 30% | 200801〜202606 |

## `composite/comp_ew` × `abn_to/abn_to`

`composite/comp_ew`（A）と `abn_to/abn_to`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_abnto_10` | 90% | 10% | 200801〜202607 |
| `comp_ew_80_abnto_20` | 80% | 20% | 200801〜202607 |
| `comp_ew_70_abnto_30` | 70% | 30% | 200801〜202607 |

## `composite/comp_ew` × `abn_to_neu/abn_to_neu`

`composite/comp_ew`（A）と `abn_to_neu/abn_to_neu`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_abntoneu_10` | 90% | 10% | 200801〜202607 |
| `comp_ew_80_abntoneu_20` | 80% | 20% | 200801〜202607 |
| `comp_ew_70_abntoneu_30` | 70% | 30% | 200801〜202607 |

## `composite/comp_ew` × `agnostic_smooth/afa_ts_neu_avg12`

`composite/comp_ew`（A）と `agnostic_smooth/afa_ts_neu_avg12`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_afats12_10` | 90% | 10% | 200806〜202606 |
| `comp_ew_80_afats12_20` | 80% | 20% | 200806〜202606 |
| `comp_ew_70_afats12_30` | 70% | 30% | 200806〜202606 |

## `composite/comp_ew` × `agnostic_neu/afa_ts_neu`

`composite/comp_ew`（A）と `agnostic_neu/afa_ts_neu`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_afats_10` | 90% | 10% | 200801〜202606 |
| `comp_ew_80_afats_20` | 80% | 20% | 200801〜202606 |
| `comp_ew_70_afats_30` | 70% | 30% | 200801〜202606 |

## `composite/comp_ew` × `agnostic_neu/afa_lgbm_neu`

`composite/comp_ew`（A）と `agnostic_neu/afa_lgbm_neu`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_afalgbm_10` | 90% | 10% | 200801〜202606 |
| `comp_ew_80_afalgbm_20` | 80% | 20% | 200801〜202606 |
| `comp_ew_70_afalgbm_30` | 70% | 30% | 200801〜202606 |

## `composite/comp_ew` × `agnostic_neu/afa_rf_neu`

`composite/comp_ew`（A）と `agnostic_neu/afa_rf_neu`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_afarf_10` | 90% | 10% | 200801〜202606 |
| `comp_ew_80_afarf_20` | 80% | 20% | 200801〜202606 |
| `comp_ew_70_afarf_30` | 70% | 30% | 200801〜202606 |

## `composite/comp_ew` × `shareholdings/d12_ff`

`composite/comp_ew`（A）と `shareholdings/d12_ff`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_d12ff_10` | 90% | 10% | 200907〜202607 |
| `comp_ew_80_d12ff_20` | 80% | 20% | 200907〜202607 |

## `composite/comp_ew` × `−shareholdings/d12_invst`

`composite/comp_ew`（A）と `−shareholdings/d12_invst`（B）の複合スコア。各月ユニバース内で両者を Blom 正規スコアに変換し、
`w·z_A + (1−w)·z_B` を再 Blom 化したもの（片方しか無い銘柄は存在する方のみ）。`scripts/build_blend.py` で生成。

| スコア | A の重み | B の重み | 期間 |
| --- | --- | --- | --- |
| `comp_ew_90_d12invstneg_10` | 90% | 10% | 200907〜202607 |
| `comp_ew_80_d12invstneg_20` | 80% | 20% | 200907〜202607 |

## `two_axis_s`（二軸 + S）

`auto_research_india` の i011 の本命。`sleeve_a`・`sleeve_b`・構造の軸 S（i007）・`sleeve_d` を各月の構成銘柄内のパーセンタイルにして
`1 : 0.5 : 0.5 : 1` で加重平均し、Blom 正規スコアにしたもの。`auto_research_india/bax_export/run.py` で生成。
作り方・封印の扱い・部品の欠けは `auto_research_india/bax_export/README.md`。

| スコア | 部品の重み（a : b : S : d） | 期間 |
| --- | --- | --- |
| `two_axis_s` | 1 : 0.5 : 0.5 : 1 | 200801〜202607 |
| `two_axis_s_r3` | 1 : 0.5 : 0.5 : 1（S の `hier:peer_rev` を `core/rev3r` から作り直した版。2025-12 以降の欠けが無い） | 200801〜202607 |

### `two_axis_s_r3` の要素ごとのスコア

要素だけで最適化するための alpha 入力。`auto_research_india/bax_export/elements.py` で生成。尺度・期間・構成銘柄は `two_axis_s_r3` と同じ。
財務規律は `sleeve_d`、合成前のインド市場は `sleeve_b` をそのまま使う。

| スコア | 中身 | 期間 |
| --- | --- | --- |
| `sleeve_a_fill` | `sleeve_a`（予想改訂）の、値の無い構成銘柄を 0（中立）で埋めたもの | 200801〜202607 |
| `axis_s_r3` | 構造の軸 S（10 シグナルの平均、`rev3r` 版）だけ | 200801〜202607 |
| `axis_bs_r3` | `sleeve_b` : S = 0.5 : 0.5 | 200801〜202607 |

### `two_axis_s_r3` を 5 分位に離散化したスコア

各月の構成銘柄を 5 分位に分け、Q5〜Q1 に 0.5・0.25・0・−0.25・−0.5 を置いたもの。`auto_research_india/bax_export/discretize.py` で生成。
値の散らばり（標準偏差 0.35）が `two_axis_s_r3` の約 1/3 なので、bax では売買コストが相対的に重くなる。

| スコア | 期間 |
| --- | --- |
| `two_axis_s_r3_q5` | 200801〜202607 |
