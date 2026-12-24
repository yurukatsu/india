"""auto_research_india の記録: 評価は ``auto_research`` と同じ部品を使い、結果だけをこのフォルダに書く。

``auto_research.common.evaluate`` の :func:`finish_trial` / :func:`record` は ``config.RESULTS_CSV`` と
``config.AR_DIR`` 配下のトライを参照する。このモジュールを読み込むと、

- ``config.RESULTS_CSV`` を ``auto_research_india/results.csv`` に向ける
- 親トライの月次系列（:func:`trial_monthly`）を、``auto_research_india`` → ``auto_research`` の順に探す

ように差し替える。評価の規約（期間・封印・税・コスト・制約）は ``auto_research`` と同じ。

Examples:
    >>> from auto_research_india.common import record  # doctest: +SKIP
    >>> record.finish("i001", "x", "t014", "説明", w, out_dir)  # doctest: +SKIP
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from auto_research.common import config
from auto_research.common import evaluate as ev_mod
from auto_research.common.evaluate import Evaluation

#: auto_research_india のルート
ARI_DIR: Path = Path(__file__).resolve().parents[1]
#: このフォルダの結果の一覧
RESULTS_CSV: Path = ARI_DIR / "results.csv"
#: このフォルダのキャッシュ（git 管理外）
CACHE_DIR: Path = ARI_DIR / "cache"


def trial_monthly(trial: str) -> pd.DataFrame:
    """保存済みのトライの月次系列を、auto_research_india → auto_research の順に探して読む。

    Args:
        trial (str): トライ ID（例 ``"t014"``、``"i001"``）。

    Returns:
        pd.DataFrame: スコア月 × 系列（``at_excess`` などの列）。

    Raises:
        FileNotFoundError: どちらにも ``{trial}_*/output/monthly.csv`` が無いとき。

    Examples:
        >>> trial_monthly("t014")["at_excess"].notna().any()  # doctest: +SKIP
        True
    """
    for root in (ARI_DIR, config.AR_DIR):
        hits = sorted(root.glob(f"{trial}_*/output/monthly.csv"))
        if hits:
            return pd.read_csv(hits[0], index_col=0, parse_dates=True)
    raise FileNotFoundError(trial)


def _install() -> None:
    """``auto_research`` の記録先と親の探し方を差し替える（読み込み時に 1 回）。

    Returns:
        None
    """
    config.RESULTS_CSV = RESULTS_CSV
    ev_mod.trial_monthly = trial_monthly


_install()


def finish(
    trial: str,
    name: str,
    parent: str,
    summary: str,
    weights: pd.DataFrame,
    out_dir: Path,
    variants: dict[str, Evaluation] | None = None,
    score: pd.DataFrame | None = None,
) -> Evaluation:
    """トライの定型処理（評価・保存・``auto_research_india/results.csv`` への記録）。

    中身は :func:`auto_research.common.evaluate.finish_trial` と同じ。記録先だけが違う。

    Args:
        trial (str): トライ ID（例 ``i001``）。
        name (str): 短い名前。
        parent (str): 比べる親のトライ ID（``auto_research`` の ``t014`` なども可）。
        summary (str): 戦略と改良点の 1 行説明。
        weights (pd.DataFrame): 採用する構成のウェイト。
        out_dir (Path): 出力先。
        variants (dict[str, Evaluation] | None): 比べた変種の評価。
        score (pd.DataFrame | None): 本命のスコア（ロング・ショートの参考指標用）。

    Returns:
        Evaluation: 採用した構成の評価。

    Examples:
        >>> finish("i001", "x", "t014", "説明", w, Path("auto_research_india/i001_x/output"))  # doctest: +SKIP
    """
    assert config.RESULTS_CSV == RESULTS_CSV
    return ev_mod.finish_trial(
        trial, name, parent, summary, weights, out_dir, variants=variants, score=score
    )


def compare_table(
    evals: dict[str, Evaluation], keys: list[str], parent: str
) -> pd.DataFrame:
    """変種の指標の表に、親トライとの月次の差の列を足す（親は両フォルダから探す）。

    Args:
        evals (dict[str, Evaluation]): 名前 → 評価。
        keys (list[str]): 表に出す指標。
        parent (str): 比べる相手のトライ ID。

    Returns:
        pd.DataFrame: 行 = 名前、列 = 指標と ``dev_diff_parent``・``dev_diff_parent_t``・``dev_sub_wins``。
            両方の月次系列に切り捨てた台帳の列（``at_excess_rs``）があれば、同じ差を ``_rs`` 付きの列にも出す
            （auto_research の第 4 ラウンドの主指標。2009-01 の前に税の台帳を切り捨て、2008 年の暴落の損の繰り越しを
            使わない）。

    Examples:
        >>> compare_table(evals, ["dev_at_excess"], "t014")  # doctest: +SKIP
    """
    base = trial_monthly(parent)
    diffs = {
        n: {
            **ev_mod.compare_monthly(e.monthly, base),
            **ev_mod.compare_monthly(e.monthly, base, col="at_excess_rs"),
        }
        for n, e in evals.items()
    }
    return ev_mod.metrics_frame(evals, keys).join(pd.DataFrame(diffs).T)


#: 変種の比較表に出す指標
COLS: list[str] = [
    "dev_at_excess",
    "dev_at_excess_t",
    "dev_at_excess_rs",
    "dev_pretax_excess",
    "dev_tax_drag",
    "dev_turnover",
    "dev_impact",
    "dev_te",
    "dev_ir_at",
    "dev_n_hold",
    "dev_at_excess_2009_13",
    "dev_at_excess_2014_17",
    "dev_at_excess_2018_21",
]
