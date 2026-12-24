"""t027: 6 つの学習スコア（第 3 ラウンドの本命）の特徴量・目的変数と、元の学習スコアのキャッシュ。

各スコアの ``X`` / ``y`` は、そのトライの ``run.py`` の ``scores()`` と同じ作り方をする（計画の implementation_notes の
とおり）。作った ``X`` / ``y`` はこのフォルダの ``cache/`` に保存し、確認（``guards.py``）と本番（``run.py``）で
同じものを使う。元の学習スコアは ``cache/ml`` から読むだけで、作り直さない（無ければ止める）。

| スコア | 特徴量 | 目的変数 | 元のリッジ / LightGBM |
| --- | --- | --- | --- |
| t014 | 195 本 | パーセンタイル | ``ridge_h3`` / ``regression_h3`` |
| t016 | 246 本 | 同上 | ``ridge_more_full_h3`` / ``lgbm_more_full_h3`` |
| t017 | 390 本 | 同上 | ``ridge_peer_all_h3`` / ``lgbm_peer_all_h3`` |
| t018 | 316 本 | 同上 | ``ridge_chg12_h3`` / ``lgbm_chg12_h3`` |
| t019 | 195 本 | z スコア | ``ridge_t014_z_h3`` / ``lgbm_t014_z_h3`` |
| t021 | 195 本（テーマで揃える） | パーセンタイル | ``ridge_bal_base_h3_{テーマの分け方}`` / t014 の ``regression_h3`` |

Examples:
    >>> SPEC_ORDER[:2]
    ('t014', 't021')
    >>> lgbm_spec("t021")
    't014'
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from auto_research.common import config, ml, signals
from auto_research.common.portfolio import combine, cs_pct

#: 回す順（計画の打ち切りの順）
SPEC_ORDER: tuple[str, ...] = ("t014", "t021", "t019", "t016", "t018", "t017")
#: 元のリッジのキャッシュの名前（t021 はテーマの分け方のハッシュが付く。:func:`original_keys`）
RIDGE_KEYS: dict[str, str] = {
    "t014": "ridge_h3",
    "t016": "ridge_more_full_h3",
    "t017": "ridge_peer_all_h3",
    "t018": "ridge_chg12_h3",
    "t019": "ridge_t014_z_h3",
}
#: 元の LightGBM のキャッシュの名前
LGBM_KEYS: dict[str, str] = {
    "t014": "regression_h3",
    "t016": "lgbm_more_full_h3",
    "t017": "lgbm_peer_all_h3",
    "t018": "lgbm_chg12_h3",
    "t019": "lgbm_t014_z_h3",
    "t021": "regression_h3",
}
#: X / y の作り方に関わる他のトライのコード（キャッシュの名前のハッシュに入れる）
XY_SOURCES: tuple[str, ...] = (
    "t007_ml_walkforward/run.py",
    "t014_linear_tree_blend/run.py",
    "t016_more_data/run.py",
    "t017_peer_relative/run.py",
    "t018_feature_changes/run.py",
    "t019_target_shape/run.py",
    "t021_group_balance/run.py",
)
#: このフォルダの X / y のキャッシュ（git 管理外）
CACHE: Path = Path(__file__).resolve().parent / "cache"


def lgbm_spec(spec: str) -> str:
    """そのスコアの LightGBM をどのスコアの学習で作るか（t021 は t014 の LightGBM を使う）。

    Args:
        spec (str): スコアのトライ ID。

    Returns:
        str: LightGBM を学習するトライ ID。

    Examples:
        >>> lgbm_spec("t019"), lgbm_spec("t021")
        ('t019', 't014')
    """
    return "t014" if spec == "t021" else spec


def seal_tag() -> str:
    """封印の状態（キャッシュの名前に入れる）。

    Returns:
        str: ``"sealed"`` か ``"unsealed"``。

    Examples:
        >>> seal_tag() in ("sealed", "unsealed")
        True
    """
    return "unsealed" if config.unsealed() else "sealed"


def xy_tag() -> str:
    """X / y のキャッシュの名前に入れるハッシュ（このファイルと :data:`XY_SOURCES` の MD5 の先頭 8 桁）。

    Returns:
        str: 8 桁の 16 進数。

    Examples:
        >>> len(xy_tag())
        8
    """
    files = [Path(__file__).resolve()]
    files += [config.AR_DIR / name for name in XY_SOURCES]
    src = b"".join(f.read_bytes() for f in files)
    return hashlib.md5(src).hexdigest()[:8]


def build_xy(spec: str) -> tuple[pd.DataFrame, pd.Series]:
    """スコアの特徴量の行列と目的変数を、そのトライの ``run.py`` と同じ手順で作る。

    Args:
        spec (str): ``t014``、``t016``、``t017``、``t018``、``t019``、``t021``。

    Returns:
        tuple[pd.DataFrame, pd.Series]: (月, 銘柄) × 特徴量（float32）と、(月, 銘柄) → 目的変数。

    Raises:
        KeyError: 知らないスコアのとき。

    Examples:
        >>> X, y = build_xy("t014")  # doctest: +SKIP
        >>> X.shape  # doctest: +SKIP
        (54578, 195)
    """
    from auto_research.t007_ml_walkforward.run import design_matrix, target

    if spec == "t014":
        from auto_research.analysis.a01_signal_scan.scan import load_signals
        from auto_research.t007_ml_walkforward.run import extra_signals

        return design_matrix({**load_signals(), **extra_signals()}), target(3)
    if spec == "t016":
        return design_matrix({**signals.base(), **signals.new_full()}), target(3)
    if spec == "t017":
        from auto_research.t017_peer_relative.run import parent_signals

        par = parent_signals()
        return design_matrix({**par, **signals.peer(par)}), target(3)
    if spec == "t018":
        from auto_research.t018_feature_changes.run import parent_signals

        par = parent_signals()
        chg = signals.changes(signals.fundamentals(par), 12)
        return design_matrix({**par, **chg}), target(3)
    if spec == "t019":
        from auto_research.t019_target_shape.run import parent_signals, target_shaped

        return design_matrix(parent_signals()), target_shaped(3, scale=True)
    if spec == "t021":
        from auto_research.t021_group_balance.run import balance

        return balance(design_matrix(signals.base()))[0], target(3)
    raise KeyError(spec)


def xy_path(spec: str) -> Path:
    """X / y のキャッシュの場所（封印の状態・共通コードのハッシュ・:func:`xy_tag` を名前に入れる）。

    Args:
        spec (str): スコアのトライ ID。

    Returns:
        Path: ``cache/xy_{spec}_{sealed}_{ml のハッシュ}_{xy_tag}.pkl``。

    Examples:
        >>> xy_path("t014").name.startswith("xy_t014_")
        True
    """
    return CACHE / f"xy_{spec}_{seal_tag()}_{ml.code_hash()}_{xy_tag()}.pkl"


def load_xy(spec: str) -> tuple[pd.DataFrame, pd.Series]:
    """X / y をキャッシュから読むか、作って保存する。

    Args:
        spec (str): スコアのトライ ID。

    Returns:
        tuple[pd.DataFrame, pd.Series]: :func:`build_xy` と同じ。

    Examples:
        >>> X, y = load_xy("t021")  # doctest: +SKIP
    """
    path = xy_path(spec)
    if path.exists():
        X, y = pd.read_pickle(path)
        return X, y
    X, y = build_xy(spec)
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((X, y), path)
    return X, y


def original_keys(spec: str, columns: list[str] | None = None) -> tuple[str, str]:
    """元のリッジと LightGBM のキャッシュの名前。

    Args:
        spec (str): スコアのトライ ID。
        columns (list[str] | None): t021 のときだけ必要な特徴量の名前（テーマの分け方のハッシュに使う）。

    Returns:
        tuple[str, str]: (リッジの名前, LightGBM の名前)。

    Raises:
        ValueError: t021 で ``columns`` が無いとき。

    Examples:
        >>> original_keys("t016")
        ('ridge_more_full_h3', 'lgbm_more_full_h3')
    """
    if spec == "t021":
        if columns is None:
            raise ValueError("t021 は特徴量の名前が必要")
        from auto_research.t021_group_balance.run import scheme_tag

        return f"ridge_bal_base_h3_{scheme_tag(list(columns))}", LGBM_KEYS[spec]
    return RIDGE_KEYS[spec], LGBM_KEYS[spec]


def original_path(key: str) -> Path:
    """元の学習スコアのキャッシュ（``ml.cached`` と同じ名前の付け方）。

    Args:
        key (str): キャッシュの名前（例 ``ridge_h3``）。

    Returns:
        Path: ``cache/ml/{key}_{sealed}_{ml のハッシュ}.pkl``。

    Examples:
        >>> original_path("ridge_h3").parent.name
        'ml'
    """
    return config.CACHE_DIR / "ml" / f"{key}_{seal_tag()}_{ml.code_hash()}.pkl"


def original_score(key: str) -> pd.DataFrame:
    """元の学習スコアを読む（作り直さない）。

    Args:
        key (str): キャッシュの名前。

    Returns:
        pd.DataFrame: 月末 × 銘柄のスコア。

    Raises:
        FileNotFoundError: キャッシュが無いとき。

    Examples:
        >>> original_score("ridge_h3").shape[0]  # doctest: +SKIP
        168
    """
    path = original_path(key)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_pickle(path)


def original_scores(
    spec: str, columns: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    """元のリッジ・LightGBM と、その合成（保存済みの本命のスコア）。

    Args:
        spec (str): スコアのトライ ID。
        columns (list[str] | None): t021 のときの特徴量の名前（:func:`original_keys`）。

    Returns:
        dict[str, pd.DataFrame]: ``ridge``、``lgbm``、``main``（2 つのパーセンタイルの等ウェイト平均）。

    Examples:
        >>> sorted(original_scores("t014"))  # doctest: +SKIP
        ['lgbm', 'main', 'ridge']
    """
    rk, lk = original_keys(spec, columns)
    ridge, lgbm = original_score(rk), original_score(lk)
    return {
        "ridge": ridge,
        "lgbm": lgbm,
        "main": combine({"ridge": cs_pct(ridge), "lgbm": cs_pct(lgbm)}),
    }


def trial_dir(spec: str) -> Path:
    """スコアのトライのフォルダ。

    Args:
        spec (str): スコアのトライ ID。

    Returns:
        Path: ``auto_research/{spec}_*``。

    Raises:
        FileNotFoundError: フォルダが 1 つに決まらないとき。

    Examples:
        >>> trial_dir("t014").name
        't014_linear_tree_blend'
    """
    hits = sorted(p for p in config.AR_DIR.glob(f"{spec}_*") if p.is_dir())
    if len(hits) != 1:
        raise FileNotFoundError(spec)
    return hits[0]
