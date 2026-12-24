"""s06 の事後の確認（走査の結果を見た後に足したもの。シグナルの定義・判定は変えない）。

``run.py`` の走査で strong / pass になったシグナルについて、次を確かめる。

1. **値幅制限（``ev:uc_hit`` / ``ev:lc_hit``）の執行**: スコア月の最終営業日に張り付いたまま引けた銘柄（月末の終値では、
   下限なら売れない・上限なら買えない）と、月の途中だけ張り付いた銘柄に分けた ``q5_ew``（向き × (フラグ銘柄 − EW)）。
2. **外れ値への依存**: 月次の ``q5_ew`` の中央値、正の月の割合、最も良い 5 か月を除いた平均、フラグ銘柄の
   リターンの横断面の中央値と全構成銘柄の中央値の差の平均（:func:`relative_median`。検証で、等ウェイト平均と
   比べていた偏りを直した）。
3. **``ev:neg_any`` の分解**: 値幅制限の 3 本（``uc_hit``・``lc_hit``・``uc_12m``）を除いた和集合と、3 本だけの和集合。

出力は ``output/diag.csv``（%/年、t は Newey–West ラグ 6）。

実行: ``uv run python -m auto_research_india.analysis.s06_event_standalone.diag``（``run.py`` の後、1 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.event import newey_west_t
from auto_research.common import config, data
from auto_research_india.common import sig_events as se
from auto_research_india.common import standalone as sa

OUT = Path(__file__).resolve().parent / "output"
#: 外れ値の確認で除く最も良い月の数
N_BEST: int = 5


def circuit_split(side: int) -> dict[str, pd.DataFrame]:
    """スコア月の中の値幅制限のフラグを、最終営業日に張り付いて引けたか / 月の途中だけかで分ける。

    Args:
        side (int): +1（上限）/ −1（下限）。

    Returns:
        dict[str, pd.DataFrame]: ``"last"``（最終営業日に張り付いて引けた）・``"mid"``（月の途中だけ）→ 月末 × 銘柄の bool。

    Examples:
        >>> parts = circuit_split(-1)  # doctest: +SKIP
        >>> sorted(parts)  # doctest: +SKIP
        ['last', 'mid']
    """
    days = data.daily("ret").index
    _, mpos = se.month_end_positions(days)
    ch = se.load_events("circuit_hits", ["date"])
    ch = ch[ch["side"] == side]
    on_last = np.isin(se.event_positions(ch["date"], days), mpos)
    any_flag = se.event_flags(ch, "date", days, 1, "months")
    last = se.event_flags(ch[on_last], "date", days, 1, "months")
    last = last.reindex_like(any_flag).fillna(False).astype(bool)
    return {"last": last, "mid": any_flag & ~last}


def flag_summary(name: str, panel: pd.DataFrame, sign: int) -> dict[str, float]:
    """フラグの税控除前の指標（:func:`sa.evaluate_signal` をロングオンリー・参考の回帰なしで使う）。

    Args:
        name (str): 名前。
        panel (pd.DataFrame): 月末 × 銘柄の bool。
        sign (int): 向き。

    Returns:
        dict[str, float]: ``q5_ew``・``t``・``n_months``・``n_flag``。

    Examples:
        >>> flag_summary("x", panel, -1)  # doctest: +SKIP
    """
    spec = sa.Spec(name, "diag", panel, sign=sign, kind="flag", lo=False)
    m = sa.evaluate_signal(spec, refs=False).metrics
    return {
        "q5_ew": m.get("dev_q5_ew", np.nan),
        "t": m.get("dev_q5_ew_t", np.nan),
        "n_months": m.get("dev_n_months", np.nan),
        "n_flag": m.get("dev_n_flag", np.nan),
    }


def relative_median(
    r0: pd.DataFrame, mem: pd.DataFrame, flag: pd.DataFrame
) -> tuple[pd.Series, pd.Series]:
    """各月のフラグ銘柄のリターンの中央値を、全構成銘柄のリターンの中央値と比べる。

    リターンは右に歪んでいるので、中央値の銘柄は等ウェイト平均に負ける（開発期間で約 −8.5%/年）。
    フラグ銘柄の中央値を等ウェイト平均と比べると、向き −1 のフラグは良く、+1 のフラグは悪く見える
    （検証で直した点）。そこで、中央値どうしを比べる。

    Args:
        r0 (pd.DataFrame): スコア月 × 銘柄の翌月リターン（欠損は 0）。
        mem (pd.DataFrame): 同じ形の構成フラグ。
        flag (pd.DataFrame): 同じ形のフラグ（構成銘柄に絞ったもの）。

    Returns:
        tuple[pd.Series, pd.Series]: 各月の（フラグ銘柄の中央値 − 全構成銘柄の中央値）と、全構成銘柄の
        （中央値 − 等ウェイト平均）。どちらも向きを掛ける前。

    Examples:
        >>> r = pd.DataFrame([[0.0, 0.0, 0.0, 0.3, 0.05]])
        >>> m = pd.DataFrame([[True] * 5])
        >>> f = pd.DataFrame([[False, False, False, False, True]])
        >>> rel, base = relative_median(r, m, f)
        >>> round(float(rel.iloc[0]), 2), round(float(base.iloc[0]), 2)
        (0.05, -0.07)
    """
    med_all = r0.where(mem).median(axis=1)
    rel = r0.where(flag).median(axis=1) - med_all
    base = med_all - r0.where(mem).mean(axis=1)
    return rel, base


def outlier_summary(spec: sa.Spec, monthly: pd.DataFrame) -> dict[str, float]:
    """月次の ``q5_ew`` の外れ値への依存と、フラグ銘柄のリターンの横断面の中央値。

    Args:
        spec (sa.Spec): フラグのシグナル。
        monthly (pd.DataFrame): :func:`sa.scan` の月次系列（``q5_ew`` 列、向きをそろえたもの）。

    Returns:
        dict[str, float]: ``mean``・``median``・``pos_share``・``mean_ex_best``（%/年。最も良い
        :data:`N_BEST` か月を除く）・``xs_median``（各月の（フラグ銘柄の中央値 − 全構成銘柄の中央値）× 向き の平均、
        %/年。:func:`relative_median`）とその t・``xs_base``（全構成銘柄の中央値 − 等ウェイト平均、%/年）。

    Examples:
        >>> outlier_summary(spec, monthly["ev:lc_hit"])  # doctest: +SKIP
    """
    q = monthly["q5_ew"].loc[config.EVAL_START : config.DEV_END].dropna()
    mem, nxt = sa._base()
    flag = sa._signed_panel(spec)
    r0 = nxt.fillna(0.0)
    rel, base = relative_median(r0, mem, flag)
    med = (rel * spec.sign).reindex(q.index).dropna()
    return {
        "mean": float(q.mean() * 1200),
        "median": float(q.median() * 1200),
        "pos_share": float((q > 0).mean()),
        "mean_ex_best": float(q.sort_values().iloc[:-N_BEST].mean() * 1200),
        "xs_median": float(med.mean() * 1200),
        "xs_median_t": float(newey_west_t(med, config.NW_LAGS)),
        "xs_base": float(base.reindex(q.index).mean() * 1200),
    }


def main() -> None:
    """事後の確認を計算して ``output/diag.csv`` に書き、表示する。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    specs = {s.name: s for s in se.specs()}
    panels = se.event_panels()
    monthly = pd.read_pickle(OUT / "standalone_monthly.pkl")
    rows: dict[str, dict[str, float]] = {}
    # 1. 値幅制限の執行（月末に張り付いたまま引けたか）
    for name, side in (("ev:uc_hit", 1), ("ev:lc_hit", -1)):
        for part, p in circuit_split(side).items():
            rows[f"{name}|{part}"] = flag_summary(f"{name}|{part}", p, -1)
    # 2. 外れ値への依存（strong / pass のフラグ）
    table = pd.read_csv(OUT / "standalone.csv", index_col=0)
    keep = table.index[table["verdict"].isin(["strong", "pass"])]
    for name in keep:
        if specs[name].kind != "flag":
            continue
        rows[f"{name}|outliers"] = outlier_summary(specs[name], monthly[name])
    # 3. ev:neg_any の分解
    circ = ("ev:uc_hit", "ev:lc_hit", "ev:uc_12m")
    rest = [k for k in se.NEG_PARTS if k not in circ]
    for label, parts in (("ex_circuit", rest), ("circuit_only", list(circ))):
        p = se.union_flags([panels[k] for k in parts])
        rows[f"ev:neg_any|{label}"] = flag_summary(f"ev:neg_any|{label}", p, -1)
    # 参考: 本体の値（走査の表から）
    for name in ("ev:uc_hit", "ev:lc_hit", "ev:neg_any"):
        r = table.loc[name]
        rows[f"{name}|all"] = {
            "q5_ew": r["dev_q5_ew"],
            "t": r["dev_q5_ew_t"],
            "n_months": r["dev_n_months"],
            "n_flag": r["dev_n_flag"],
        }
    out = pd.DataFrame(rows).T.sort_index()
    out.round(4).to_csv(OUT / "diag.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.round(2))


if __name__ == "__main__":
    main()
