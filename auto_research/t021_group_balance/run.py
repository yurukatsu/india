"""t021: リッジの特徴量を「テーマ」ごとに重みを揃えてから学習する（本数の偏りの補正）。

t016 で、全期間そろう未使用のデータ 51 本（日中 / 夜間のリターン分解、CGO、異常回転）を足すと、単独では強い
データなのに成績が下がった（リッジは 7.69 → 5.17）。リッジは、相関の高い特徴量の束に本数に比例した重みを
与えやすい（罰則が本数で薄まる）。特徴量の本数はテーマによって 1〜44 本とばらばらで、どのテーマを重く見るかが
「データが何本あるか」で決まってしまっている。t016 のスコアのモメンタムへの傾きは t014 とほぼ同じだった
（順位相関 0.28 と 0.30）ので、これが t016 の原因とは言い切れない。本数の偏りそのものを補正すると良くなるかを
確かめる。

ここでは、特徴量をテーマ（割安・収益性・成長・財務の質・還元・アナリスト・モメンタム・リスク・流動性・規模・
株主構成・株の年齢分布・ESG・補助、追加データの日中 / 夜間・CGO）に分け、各特徴量を ``1/√(テーマの本数)`` 倍してから
リッジに入れる。罰則はテーマの本数に比例して強くなり、どのテーマも事前には同じ重みになる。

- 本命: t014 の 195 本をテーマで揃えたリッジ × t014 の LightGBM（木は尺度に依らないので同じ）。
- 変種 ``more``: t016 の 246 本をテーマで揃えたリッジ × t016 の LightGBM。追加データが本当に役に立たないのか、
  本数の偏りのせいかを分ける。
- テーマの分け方は結果を見る前に決めた（:func:`theme`）。正則化の強さは t014 と同じく学習データ内の交差検証。

実行: ``uv run python -m auto_research.t021_group_balance.run``（5 分ほど）
"""

from __future__ import annotations

import hashlib
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from auto_research.common import config, ml, signals
from auto_research.common.evaluate import compare_table, evaluate_many, finish_trial
from auto_research.common.portfolio import combine, cs_pct, hysteresis_portfolio
from auto_research.t007_ml_walkforward.run import design_matrix, target
from auto_research.t010_rank_objective.run import COLS

TRIAL = "t021"
NAME = "group_balance"
PARENT = "t014"
SUMMARY = (
    "リッジの特徴量をテーマ（割安・収益性・モメンタムなど 13）ごとに 1/√本数 倍して、テーマの事前の重みを"
    "揃える（本数の多いテーマが勝手に重くならない）。LightGBM は t014 のまま合成。組み方は t014 と同じ"
)
OUT = Path(__file__).resolve().parent / "output"

#: 価格由来の自前の特徴量のテーマ
PX_THEME: dict[str, str] = {
    **{
        k: "momentum"
        for k in (
            "mom_12_1",
            "mom_6_1",
            "rev_1m",
            "mom_36_13",
            "mom_vs",
            "pos_months",
            "fip",
            "hi52",
            "id_12_1",
            "on_12_1",
            "resmom",
        )
    },
    **{
        k: "risk"
        for k in (
            "vol_3m",
            "vol_12m",
            "beta_1y",
            "ivol_3m",
            "max_1m",
            "skew_1y",
            "uc_12m",
            "lc_12m",
        )
    },
    **{
        k: "liquidity"
        for k in (
            "turn_3m",
            "turn_12m",
            "abn_turn",
            "amihud_3m",
            "lvalue_3m",
            "zero_3m",
        )
    },
    "lcap": "size",
}
#: core.yaml のスタイル → テーマ
STYLE_THEME: dict[str, str] = {
    "Stock Value": "value",
    "Flow Value": "value",
    "Profitability": "profitability",
    "Growth": "growth",
    "Shareholder Return": "payout",
    "Momentum": "momentum",
    "Volatility": "risk",
    "Financial Quality": "quality",
}
#: core のうち、スタイルの表と違うテーマに入れるもの
CORE_OVERRIDE: dict[str, str] = {
    **{k: "analyst" for k in ("rev1p", "rev1r", "rev3p", "rev3r")},
    "tover": "liquidity",
    "illiq": "liquidity",
    **{k: "size" for k in ("mv", "mv_usd", "tmv", "tmv_usd")},
    "tobin_q": "value",
    **{k: "payout" for k in ("buyback", "gpy", "npy")},
    **{k: "profitability" for k in ("gpa_act_fy", "prof_ball_bs_fy", "ocf_ta")},
    **{k: "growth" for k in ("ta_grw_fy", "noa_grw_fy")},
    **{k: "quality" for k in ("acc_cf2", "noa_fy", "sgi", "wk_ta")},
}
#: 接頭辞 → テーマ
PREFIX_THEME: dict[str, str] = {
    "sh": "ownership",
    "rev": "analyst",
    "rep": "esg",
    "ha": "holding_age",
    "hc": "quality",
    "dn": "daynight",
    "cgo": "cgo",
    "abn": "liquidity",
}


@lru_cache(maxsize=1)
def core_styles() -> dict[str, str]:
    """core ファクター名（小文字）→ スタイル（``data/factor/core.yaml``）。

    Returns:
        dict[str, str]: 名前 → スタイル。

    Examples:
        >>> core_styles()["bp_act"]
        'Stock Value'
    """
    raw = yaml.safe_load((config.DATA_DIR / "factor" / "core.yaml").read_text())
    return {f.lower(): style for style, names in raw.items() for f in names or []}


def theme(name: str) -> str:
    """特徴量名のテーマ。

    Args:
        name (str): ``{接頭辞}:{名前}``（例 ``core:bp_act``、``px:mom_12_1``）。

    Returns:
        str: テーマ名。どれにも当たらない core と価格の特徴量は ``misc``。

    Examples:
        >>> theme("core:bp_act"), theme("core:rev3p"), theme("px:vol_3m"), theme("sh:ff_pct")
        ('value', 'analyst', 'risk', 'ownership')
    """
    prefix, short = name.split(":", 1)
    if prefix == "core":
        if short in CORE_OVERRIDE:
            return CORE_OVERRIDE[short]
        return STYLE_THEME.get(core_styles().get(short, ""), "misc")
    if prefix == "px":
        return PX_THEME.get(short, "misc")
    return PREFIX_THEME.get(prefix, "misc")


def balance(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """パーセンタイルの特徴量を、中央 0.5 のまわりで ``1/√(テーマの本数)`` 倍する。

    リッジは ``x − 0.5`` を使うので、これでテーマごとの罰則が本数に比例する。

    Args:
        X (pd.DataFrame): (月, 銘柄) × 特徴量（0〜1、欠損は NaN）。

    Returns:
        tuple[pd.DataFrame, pd.Series]: 尺度を変えた行列と、テーマごとの本数。

    Examples:
        >>> Xb, counts = balance(X)  # doctest: +SKIP
    """
    themes = pd.Series({c: theme(c) for c in X.columns})
    counts = themes.value_counts()
    scale = 1.0 / np.sqrt(themes.map(counts).astype(float))
    Xb = 0.5 + (X - 0.5) * scale.to_numpy()[None, :]
    return Xb.astype("float32"), counts


def scheme_tag(columns: list[str]) -> str:
    """テーマの分け方のハッシュ（キャッシュの名前に入れ、分け方を変えたら作り直す）。

    Args:
        columns (list[str]): 特徴量名。

    Returns:
        str: 8 桁のハッシュ。

    Examples:
        >>> len(scheme_tag(["core:bp_act"]))
        8
    """
    text = ";".join(f"{c}={theme(c)}" for c in sorted(columns))
    return hashlib.md5(text.encode()).hexdigest()[:8]


def scores() -> dict:
    """本命（195 本）と変種（246 本）の、テーマで揃えたリッジと合成のスコア。

    Returns:
        dict: 版の名前 → 月末 × 銘柄のスコア。

    Examples:
        >>> sorted(scores())  # doctest: +SKIP
        ['main', 'more_main', 'more_ridge', 'ridge']
    """
    from auto_research.t014_linear_tree_blend.run import scores as t014_scores
    from auto_research.t016_more_data.run import scores as t016_scores

    out: dict = {}
    sets = {
        "": (signals.base, t014_scores),
        "more_": (lambda: {**signals.base(), **signals.new_full()}, t016_scores),
    }
    for tag, (sig, parent) in sets.items():
        cols = list(sig().keys())

        def build(sig=sig) -> pd.DataFrame:
            Xb, counts = balance(design_matrix(sig()))
            print(counts.to_string(), flush=True)
            return ml.walkforward(Xb, target(3), 3, objective="ridge")

        key = f"ridge_bal_{tag or 'base_'}h3_{scheme_tag(cols)}"
        ridge = ml.cached(key, build)
        lgbm = parent()["lgbm"]
        out[f"{tag}ridge"] = ridge
        out[f"{tag}main"] = combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)})
    return out


def main() -> None:
    """評価して記録する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    sig = {**signals.base(), **signals.new_full()}
    themes = pd.Series({c: theme(c) for c in sig})
    themes.rename("theme").to_csv(OUT / "themes.csv")
    print(themes.value_counts().to_string())
    sc = scores()
    weights = {
        k: hysteresis_portfolio(s, enter=0.9, exit=0.7, rebalance="drift")
        for k, s in sc.items()
    }
    evals = evaluate_many(weights)
    table = compare_table(evals, COLS, PARENT)
    print(table.round(2).to_string())
    table.round(4).to_csv(OUT / f"compare_{PARENT}.csv")
    finish_trial(
        TRIAL,
        NAME,
        PARENT,
        SUMMARY,
        weights["main"],
        OUT,
        variants=evals,
        score=sc["main"],
    )


if __name__ == "__main__":
    main()
