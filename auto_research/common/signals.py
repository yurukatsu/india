"""学習の特徴量にするシグナルの集合（第 3 ラウンド、t016 以降）。

t007 / t014 の 195 本（:func:`base`）に加え、まだ使っていないデータと、同じデータの別の使い方を作る。

- :func:`new_full`: 全期間（2003〜）そろう未使用のデータ。日中 / 夜間のリターン分解（``daynight`` 32 本）、
  Capital Gain Overhang の遡及期間別（``cgo`` 16 本）、異常売買回転（``abn_to`` 3 本）。
- :func:`new_late`: 2011〜2018 に始まる未使用のデータ。事業セグメント、決算説明会の文章、従業員の口コミ、
  マクロ感応度、ESG・不祥事・ニュース。開発期間では学習できる年が短い。
- :func:`peer`: 業種（GICS 産業グループ、小さければセクター）の中での順位。業種をまたいだ比べ方では割安・高収益に見えるだけの
  銘柄（業種の性質）と、同業より優れた銘柄を分ける。
- :func:`changes`: 順位の 12 か月の変化（改善しているか）。

既存の合成スコア（``composite``、``comp_regime``、``ml_core``、``my_ai``、``ai``、``agnostic``、
``style_dtw``）は使わない。

Examples:
    >>> from auto_research.common import signals
    >>> len(signals.base())  # doctest: +SKIP
    195
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import config, data

#: 全期間そろう未使用のグループ（グループ名 → 接頭辞）
FULL_GROUPS: dict[str, str] = {"daynight": "dn", "cgo": "cgo", "abn_to": "abn"}
#: 途中から始まる未使用のグループ（グループ名 → 接頭辞）
LATE_GROUPS: dict[str, str] = {
    "segment": "seg",
    "transcripts": "tr",
    "sentiment": "emp",
    "macro_beta": "mb",
    "alt": "alt",
}
#: 変化を取らない core（価格・売買由来か、それ自体が変化の指標）
PRICE_CORE: frozenset[str] = frozenset(
    {
        "mom1",
        "mom12",
        "mom12_1",
        "mom60",
        "availm12",
        "availm60",
        "vola60",
        "skew60",
        "tover",
        "illiq",
        "rev1p",
        "rev1r",
        "rev3p",
        "rev3r",
    }
)


def base() -> dict[str, pd.DataFrame]:
    """t007 / t014 の 195 本（a01 の全シグナル + 株の年齢分布 + Healthy Compounder）。

    Returns:
        dict[str, pd.DataFrame]: ``{接頭辞}:{名前}`` → スコア月 × 銘柄（ユニバース外は NaN）。

    Examples:
        >>> sorted(base())[:2]  # doctest: +SKIP
        ['core:acc_bs', 'core:acc_cf']
    """
    from auto_research.analysis.a01_signal_scan.scan import load_signals
    from auto_research.t007_ml_walkforward.run import extra_signals

    return {**load_signals(), **extra_signals()}


def group(name: str, prefix: str) -> dict[str, pd.DataFrame]:
    """``alpha/{name}`` のすべてのスコアを読む（ユニバース外は NaN）。

    Args:
        name (str): グループ名（例 ``"daynight"``）。
        prefix (str): 特徴量名の接頭辞。

    Returns:
        dict[str, pd.DataFrame]: ``{prefix}:{スコア名}`` → スコア月 × 銘柄。

    Examples:
        >>> len(group("cgo", "cgo"))  # doctest: +SKIP
        16
    """
    root = config.INPUT_DIR / "alpha" / name
    names = sorted(p.name for p in root.iterdir() if p.is_dir())
    return {
        f"{prefix}:{n}": data.mask_universe(data.alpha(f"{name}/{n}")) for n in names
    }


def new_full() -> dict[str, pd.DataFrame]:
    """全期間そろう未使用のデータ（:data:`FULL_GROUPS`、51 本）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄。

    Examples:
        >>> len(new_full())  # doctest: +SKIP
        51
    """
    out: dict[str, pd.DataFrame] = {}
    for g, prefix in FULL_GROUPS.items():
        out.update(group(g, prefix))
    return out


def new_late() -> dict[str, pd.DataFrame]:
    """途中から始まる未使用のデータ（:data:`LATE_GROUPS`）。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄。

    Examples:
        >>> sorted({k.split(":")[0] for k in new_late()})  # doctest: +SKIP
        ['alt', 'emp', 'mb', 'seg', 'tr']
    """
    out: dict[str, pd.DataFrame] = {}
    for g, prefix in LATE_GROUPS.items():
        out.update(group(g, prefix))
    return out


@lru_cache(maxsize=1)
def gics() -> pd.DataFrame:
    """GICS 8 桁コード（月末 × 銘柄）。``data/universe/YYYYMM.pkl`` から最終スコア月まで読む（封印つき）。

    Returns:
        pd.DataFrame: 月末 × BID の整数コード（構成外は NaN）。

    Examples:
        >>> (gics().stack() // 1_000_000).isin([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]).all()  # doctest: +SKIP
        True
    """
    last = config.last_score_month()
    frames = {}
    for path in sorted((config.DATA_DIR / "universe").glob("*.pkl")):
        month = pd.Timestamp(
            f"{path.stem[:4]}-{path.stem[4:]}-01"
        ) + pd.offsets.MonthEnd(0)
        if month > last:
            continue
        u = pd.read_pickle(path)
        frames[month] = pd.to_numeric(u.set_index("bid")["gics"], errors="coerce")
    return pd.DataFrame(frames).T.sort_index()


def peer_scope(level: int = 4, min_n: int = 8) -> pd.DataFrame:
    """銘柄ごとに、同業として比べる範囲を決める。

    GICS ``level`` 桁のグループの構成銘柄が ``min_n`` 以上ならそのグループ、足りなければセクター（2 桁）全体、
    セクターでも足りなければユニバース全体と比べる。セクターに回した銘柄は、同じセクターの**すべての**構成銘柄
    （大きな産業グループに属する銘柄も含む）と比べる。

    Args:
        level (int): GICS の桁数（2 セクター、4 産業グループ、6 産業）。
        min_n (int): 比べる範囲に必要な構成銘柄数。

    Returns:
        pd.DataFrame: 月末 × 銘柄の範囲（``level`` = その桁のグループ、2 = セクター、0 = 全体。構成外は NaN）。

    Examples:
        >>> peer_scope().stack().value_counts(normalize=True).round(2)  # doctest: +SKIP
    """
    mem = data.members()
    code = gics().reindex(index=mem.index, columns=mem.columns).where(mem)
    fine = code // 10 ** (8 - level)
    sector = code // 1_000_000
    out = pd.DataFrame(0.0, index=code.index, columns=code.columns)
    out = out.mask(_group_size(sector) >= min_n, 2.0)
    out = out.mask(_group_size(fine) >= min_n, float(level))
    return out.where(code.notna())


def _group_size(g: pd.DataFrame) -> pd.DataFrame:
    """各月・各グループの構成銘柄数を、銘柄ごとに返す（グループが欠損なら NaN）。"""
    s = g.stack()
    n = s.groupby([s.index.get_level_values(0), s]).transform("size")
    return n.unstack().reindex(index=g.index, columns=g.columns)


def _group_pct(x: pd.Series, keys: pd.Series) -> pd.Series:
    """(月, 銘柄) の値を、(月, ``keys``) のグループの中の中央順位パーセンタイルにする。"""
    df = pd.DataFrame({"x": x, "g": keys.reindex(x.index)}).dropna()
    by = [df.index.get_level_values(0), df["g"]]
    r = df.groupby(by)["x"].rank(method="average")
    n = df.groupby(by)["x"].transform("count")
    return (r - 0.5) / n


def peer(
    signals: dict[str, pd.DataFrame], level: int = 4, min_n: int = 8
) -> dict[str, pd.DataFrame]:
    """各シグナルの、同業（:func:`peer_scope` の範囲）の中でのパーセンタイル。

    Args:
        signals (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄。
        level (int): GICS の桁数。
        min_n (int): 比べる範囲に必要な構成銘柄数。

    Returns:
        dict[str, pd.DataFrame]: ``peer:{名前}`` → 0〜1 のパーセンタイル。

    Examples:
        >>> p = peer({"core:roe_act": data.core("roe_act")})  # doctest: +SKIP
    """
    scope = peer_scope(level, min_n)
    mem = data.members()
    code = gics().reindex(index=mem.index, columns=mem.columns).where(mem)
    keys = {
        float(level): (code // 10 ** (8 - level)).stack(),
        2.0: (code // 1_000_000).stack(),
        0.0: code.notna().astype(float).where(code.notna()).stack(),
    }
    sc = scope.stack()
    out = {}
    for name, panel in signals.items():
        x = data.mask_universe(panel).stack()
        use = sc.reindex(x.index)
        pct = pd.Series(np.nan, index=x.index)
        for lv, k in keys.items():
            p = _group_pct(x, k)
            hit = use[use == lv].index.intersection(p.index)
            pct.loc[hit] = p.loc[hit]
        out[f"peer:{name}"] = pct.unstack().reindex(
            index=scope.index, columns=scope.columns
        )
    return out


def changes(signals: dict[str, pd.DataFrame], lag: int = 12) -> dict[str, pd.DataFrame]:
    """各シグナルのユニバース内パーセンタイルの ``lag`` か月の変化（改善しているか）。

    Args:
        signals (dict[str, pd.DataFrame]): 名前 → スコア月 × 銘柄。
        lag (int): 月数。

    Returns:
        dict[str, pd.DataFrame]: ``d{lag}:{名前}`` → 変化（−1〜1、どちらかの月が欠損なら NaN）。

    Examples:
        >>> d = changes({"core:roe_act": data.core("roe_act")})  # doctest: +SKIP
    """
    from .portfolio import cs_pct

    mem = data.members()
    out = {}
    for name, panel in signals.items():
        pct = cs_pct(panel.reindex(index=mem.index, columns=mem.columns))
        out[f"d{lag}:{name}"] = (pct - pct.shift(lag)).where(mem)
    return out


def fundamentals(signals: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """価格・売買由来でない企業データのシグナル（core の財務・予想系と Healthy Compounder）を選ぶ。

    Args:
        signals (dict[str, pd.DataFrame]): :func:`base` の出力。

    Returns:
        dict[str, pd.DataFrame]: 選んだシグナル。

    Examples:
        >>> len(fundamentals(base()))  # doctest: +SKIP
        121
    """
    out = {}
    for name, panel in signals.items():
        prefix, short = name.split(":", 1)
        if (prefix == "core" and short not in PRICE_CORE) or prefix == "hc":
            out[name] = panel
    return out
