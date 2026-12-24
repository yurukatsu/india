"""t025 の入出力の補助: ほかのトライの保存済みのウェイト・月次、t014 のスコア、表どうしの比較。

- ウェイトと月次は ``auto_research/{trial}_*/output/``（i003 だけ ``auto_research_india/i003_psu_substitute/output/``）
  から pandas で読む。``auto_research_india`` のモジュールは import しない（記録先が書き換わるため）。
- t014 のスコアは、学習のキャッシュがあるときだけ t014 の ``scores()`` で読む（無ければ学習せずに止める）。

Examples:
    >>> w = saved_weights("t014")  # doctest: +SKIP
    >>> column_diffs(ev.monthly, saved_monthly("t014"), relative=True).max() < 1e-5  # doctest: +SKIP
    True
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from auto_research.common import config, ml
from auto_research.common.evaluate import trial_monthly

#: i003（並行プロジェクトで採用された t014 + PSU の置き換え）の出力
I003_DIR: Path = config.ROOT / "auto_research_india" / "i003_psu_substitute" / "output"
#: 規則がスコアに依らないことを確かめる 9 スコア（各トライの本命）
PANEL: tuple[str, ...] = (
    "t002",
    "t004",
    "t009",
    "t016",
    "t017",
    "t018",
    "t019",
    "t021",
    "t022",
)
#: t030 のための積み重ねの情報（採否には使わない）
STACK: tuple[str, ...] = ("i003", "t020")
#: このトライのフォルダ
HERE: Path = Path(__file__).resolve().parent
#: 確認の結果
GUARDS_JSON: Path = HERE / "output" / "guards.json"


def saved_weights(trial: str) -> pd.DataFrame:
    """トライの本命の保存済みウェイト（``output/weights.pkl``）。

    Args:
        trial (str): トライ ID（例 ``"t014"``、``"i003"``）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Raises:
        FileNotFoundError: ``weights.pkl`` が無いとき。

    Examples:
        >>> saved_weights("t014").shape[0] > 100  # doctest: +SKIP
        True
    """
    if trial == "i003":
        path = I003_DIR / "weights.pkl"
        if not path.exists():
            raise FileNotFoundError(path)
        return pd.read_pickle(path)
    hits = sorted(config.AR_DIR.glob(f"{trial}_*/output/weights.pkl"))
    if not hits:
        raise FileNotFoundError(trial)
    return pd.read_pickle(hits[0])


def saved_monthly(trial: str) -> pd.DataFrame:
    """トライの保存済みの月次（``output/monthly.csv``、開発期間の終わりまで）。

    Args:
        trial (str): トライ ID。

    Returns:
        pd.DataFrame: スコア月 × 系列（``Evaluation.monthly`` と同じ列、``%.6g`` で保存された値）。

    Examples:
        >>> saved_monthly("t014").index.max() <= config.DEV_END  # doctest: +SKIP
        True
    """
    if trial == "i003":
        m = pd.read_csv(I003_DIR / "monthly.csv", index_col=0, parse_dates=True)
    else:
        m = trial_monthly(trial)
    return m.loc[m.index <= config.DEV_END]


def t014_score() -> pd.DataFrame:
    """t014 の本命のスコア（L/S の参考指標用）。学習のキャッシュが無ければ学習せずに止める。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア。

    Raises:
        FileNotFoundError: t014 の学習のキャッシュ（``ridge_h3`` / ``regression_h3``）が無いとき。

    Examples:
        >>> t014_score().index.max() <= config.DEV_END  # doctest: +SKIP
        True
    """
    tag = "unsealed" if config.unsealed() else "sealed"
    for key in ("ridge_h3", "regression_h3"):
        path = config.CACHE_DIR / "ml" / f"{key}_{tag}_{ml.code_hash()}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"t014 の学習のキャッシュがありません: {path}")
    mod = importlib.import_module("auto_research.t014_linear_tree_blend.run")
    return mod.scores()["main"]


def column_diffs(
    new: pd.DataFrame, old: pd.DataFrame, relative: bool = False
) -> pd.Series:
    """列ごとの最大の差（欠損の位置が違う列・無い列は ``inf``）。

    Args:
        new (pd.DataFrame): 比べる表（この表の列とインデックスで比べる）。
        old (pd.DataFrame): 相手の表。
        relative (bool): True なら、各値で ``min(絶対差, 相対差)`` の最大（保存の桁 ``%.6g`` との比較用）。

    Returns:
        pd.Series: 列 → 最大の差。インデックスが違えば全列 ``inf``。

    Examples:
        >>> a = pd.DataFrame({"x": [1.0, np.nan], "y": [100.0, 2.0]})
        >>> b = pd.DataFrame({"x": [1.0, np.nan], "y": [100.0001, 2.0]})
        >>> column_diffs(a, b).round(6).tolist()
        [0.0, 0.0001]
        >>> column_diffs(a, b, relative=True).round(8).tolist()
        [0.0, 1e-06]
    """
    if not new.index.equals(old.index):
        return pd.Series(np.inf, index=new.columns)
    out = {}
    for c in new.columns:
        if c not in old.columns:
            out[c] = np.inf
            continue
        x = new[c].to_numpy(dtype=float)
        y = old[c].to_numpy(dtype=float)
        nx, ny = np.isnan(x), np.isnan(y)
        if (nx != ny).any():
            out[c] = np.inf
            continue
        d = np.abs(x[~nx] - y[~nx])
        if relative:
            with np.errstate(all="ignore"):
                d = np.minimum(d, d / np.abs(y[~nx]))
        out[c] = float(d.max()) if d.size else 0.0
    return pd.Series(out, dtype=float)


def source_hash() -> str:
    """確認の対象のコード（``events.py``・``overlay.py``・``saved.py``）の MD5 の先頭 8 桁。

    Returns:
        str: 8 桁の 16 進数。

    Examples:
        >>> len(source_hash())
        8
    """
    src = b"".join(
        (HERE / f).read_bytes() for f in ("events.py", "overlay.py", "saved.py")
    )
    return hashlib.md5(src).hexdigest()[:8]
