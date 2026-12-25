"""インド市場の構造の歪みを表すシグナル（保有者構成 shareholdings と事業階層 hierarchy から作る）。

すべてスコア月 t までの情報だけで作り、ユニバース構成銘柄に絞る（構成外は NaN）。封印（開発期間の終わりより後の月を
読まない）は :mod:`auto_research.common.data` と同じ規約に従う。

保有者構成（``alpha/shareholdings``、Datastream の戦略保有の内訳。スコア月 t にファイル t−1 を使う 1 か月ラグ済み）:

| 名前 | 定義 | 仮説 |
| --- | --- | --- |
| ``own:mnc`` | 外国の戦略保有 ≥ 50%（多国籍企業の子会社） | 親会社の技術・統治、少数株主の扱い。インドの「MNC プレミアム」 |
| ``own:psu`` | 政府の戦略保有 ≥ 50%（国営企業） | 政策目的の経営・配当の吸い上げ・政府の売り出し（OFS）の供給 |
| ``own:group`` | 事業会社の戦略保有 ≥ 25% かつ外国 < 25%（国内の企業グループ・持株会社の傘下） | グループ内取引・資金の付け替え（トンネリング） |
| ``own:family`` | 従業員・個人の戦略保有 ≥ 25%（創業家の直接保有） | 創業家の利害の一致 |
| ``own:wide`` | 戦略保有 < 25%（支配株主なし） | 経営者への規律が弱い / 浮動株が多く海外資金が入りやすい |
| ``own:mps_over`` | max(戦略保有 − 75, 0)（最低浮動株規制 MPS の超過分） | 期限までに売り出す義務 → 供給の重し |
| ``own:ctrl`` | 支配株主の保有（政府・事業会社・個人・外国の最大値） | 支配の強さ |
| ``own:d12_govt`` / ``own:d12_cmpy`` / ``own:d12_emply`` | 各内訳の 12 か月変化（%pt） | 政府の売り出し・グループの持分の増減・創業家の売買 |
| ``own:prom_buy`` / ``own:prom_sell`` | プロモーターの 12 か月変化 ≥ +1 / ≤ −1（%pt） | 内部者の売買の情報 |
| ``own:churn24`` | 過去 24 か月で戦略保有が変わった月数 | 保有構成の不安定さ（供給イベントの多さ） |

事業階層（FactSet の hierarchy データ = 事業セグメント別売上、年次、月末スナップショット）:

| 名前 | 定義 | 仮説 |
| --- | --- | --- |
| ``hier:peer_mom12`` / ``hier:peer_mom6`` | 事業構成（L4 の売上構成比）のコサイン類似度で重み付けした、ユニバース内の他社の 12-1 / 6-1 か月モメンタム | 業種の勢いを、GICS より細かく正確な経済的なつながりで測る |
| ``hier:gics_mom12`` | 同じ GICS 産業（6 桁）の他社の 12-1 か月モメンタムの平均（比較用、全期間） | 通常の業種モメンタム |
| ``hier:class_gap12`` | ``peer_mom12 − gics_mom12`` | GICS 分類に沿った資金の流れ（業種 ETF・セクター配分）と実際の事業の勢いのずれ |
| ``hier:lag_gap12`` | ``peer_mom12 − 自社の 12-1 か月モメンタム`` | 経済的な同業に遅れている（追いつく） |
| ``hier:peer_rev`` / ``hier:gics_rev`` | 同じ重みでの他社の予想改訂（``revision_ntm``）の平均 | 業種の業績の勢いは個社に波及する |
| ``hier:rev_gap`` | ``peer_rev − gics_rev`` | 分類のずれ（業績版） |

Examples:
    >>> from auto_research_india.common import structure
    >>> sig = structure.ownership_signals()  # doctest: +SKIP
    >>> sorted(sig)[:2]  # doctest: +SKIP
    ['own:churn24', 'own:ctrl']
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from alphaeval.dates import to_int
from auto_research.common import config, data
from auto_research.common.features import price_features
from auto_research.common.signals import gics

from .record import CACHE_DIR

#: 保有者構成の素の列
SH_COLS: tuple[str, ...] = (
    "ff_pct",
    "govt_pct",
    "cmpy_pct",
    "emply_pct",
    "foreign_pct",
    "invst_pct",
    "promoter_pct",
)
#: 事業構成の階層（類似度に使う）
HIER_LEVEL: int = 4
#: 類似度の重みの合計がこれ未満の銘柄は欠損（同業がほぼいない）
MIN_SIM: float = 0.5
#: GICS の同業に要る他社の数
MIN_GICS_PEERS: int = 2
#: 事業構成のレポートの最大経過月数（会計期末から）
MAX_REPORT_AGE: int = 24


# --------------------------------------------------------------------------- 保有者構成
@lru_cache(maxsize=1)
def shareholdings() -> dict[str, pd.DataFrame]:
    """保有者構成の素の値（ユニバース構成銘柄のみ、1 か月ラグ済み）。

    Returns:
        dict[str, pd.DataFrame]: 列名（``ff_pct`` など）→ スコア月 × 銘柄（%）。

    Examples:
        >>> shareholdings()["ff_pct"].stack().between(0, 100).all()  # doctest: +SKIP
        True
    """
    return {c: data.mask_universe(data.alpha(f"shareholdings/{c}")) for c in SH_COLS}


def _flag(cond: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """真偽を 1.0 / 0.0 にし、``valid`` が偽の所を NaN にする。"""
    return cond.astype(float).where(valid)


def _change(x: pd.DataFrame, k: int) -> pd.DataFrame:
    """``k`` か月の変化（両端がそろうときだけ）。"""
    return x - x.shift(k)


@lru_cache(maxsize=1)
def ownership_signals() -> dict[str, pd.DataFrame]:
    """保有者構成から作る構造のシグナル（モジュールの docstring の表）。

    Returns:
        dict[str, pd.DataFrame]: ``own:{名前}`` → スコア月 × 銘柄（ユニバース外は NaN）。

    Examples:
        >>> sig = ownership_signals()  # doctest: +SKIP
        >>> float(sig["own:psu"].stack().mean()) < 0.2  # doctest: +SKIP
        True
    """
    sh = shareholdings()
    mem = data.members()
    g = {k: v.reindex(index=mem.index, columns=mem.columns) for k, v in sh.items()}
    ok = g["ff_pct"].notna()
    strat = 100.0 - g["ff_pct"]
    out: dict[str, pd.DataFrame] = {
        "own:mnc": _flag(g["foreign_pct"] >= 50, ok),
        "own:psu": _flag(g["govt_pct"] >= 50, ok),
        "own:group": _flag((g["cmpy_pct"] >= 25) & (g["foreign_pct"] < 25), ok),
        "own:family": _flag(g["emply_pct"] >= 25, ok),
        "own:wide": _flag(strat < 25, ok),
        "own:mps_over": (strat - 75.0).clip(lower=0).where(ok),
        "own:ctrl": pd.concat(
            [g["govt_pct"], g["cmpy_pct"], g["emply_pct"], g["foreign_pct"]],
            keys=range(4),
        )
        .groupby(level=1)
        .max()
        .reindex(index=mem.index)
        .where(ok),
        "own:d12_govt": _change(g["govt_pct"], 12),
        "own:d12_cmpy": _change(g["cmpy_pct"], 12),
        "own:d12_emply": _change(g["emply_pct"], 12),
    }
    d12p = _change(g["promoter_pct"], 12)
    out["own:prom_buy"] = _flag(d12p >= 1, d12p.notna())
    out["own:prom_sell"] = _flag(d12p <= -1, d12p.notna())
    moved = (
        (strat.diff().abs() > 0)
        .astype(float)
        .where(strat.notna() & strat.shift().notna())
    )
    out["own:churn24"] = moved.rolling(24, min_periods=18).sum()
    return {k: v.where(mem) for k, v in out.items()}


# --------------------------------------------------------------------------- 事業階層
def _segment_module():
    """``scripts/build_segment.py`` を読み込む（事業構成の集計の部品を使い回す）。"""
    path = str(config.ROOT / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)
    import build_segment

    return build_segment


def _build_composition(level: int) -> pd.DataFrame:
    """月末スナップショット × BID の事業構成（階層 ``level`` の売上構成比）を作る。

    手順は ``scripts/build_segment.py`` と同じ（末端の売上比率を ``level`` の祖先に集計、会計期末から
    :data:`MAX_REPORT_AGE` か月以内の最新レポート、BID は月ごとの対応表）。封印に合わせて最終スコア月まで。

    Args:
        level (int): hierarchy の階層。

    Returns:
        pd.DataFrame: 列 ``month``（月末）、``bid``、``node``、``w``（BID ごとに合計 1）。
    """
    bs = _segment_module()
    sec, rep, sd, idm = bs.load_raw(config.DATA_DIR / "factset_hier")
    last = to_int(config.last_score_month())
    sec = sec[sec["yyyymm"] <= last]
    rep = rep[rep["yyyymm"] <= last]
    idm = idm[idm["yyyymm"] <= last]
    anc = bs.ancestor_table(sd, range(1, 12))
    leaves = bs.leaf_rows(sec, anc)
    comp = bs.composition(leaves, anc, level)
    panel = bs.report_panel(rep)
    month = pd.to_datetime(
        panel["yyyymm"].astype(str), format="%Y%m"
    ) + pd.offsets.MonthEnd(0)
    age = (month - panel["period_end"]).dt.days / 30.4
    panel = panel[(age <= MAX_REPORT_AGE)]
    panel = panel.drop_duplicates(["yyyymm", "entity"], keep="last")
    cur = panel[["yyyymm", "entity", "report_id"]].merge(
        comp, on=["report_id", "yyyymm"], how="inner"
    )
    idm = idm.rename(columns={"fsym_id_e": "entity"}).drop_duplicates(["yyyymm", "bid"])
    out = cur.merge(idm, on=["yyyymm", "entity"], how="inner")
    out["month"] = pd.to_datetime(
        out["yyyymm"].astype(str), format="%Y%m"
    ) + pd.offsets.MonthEnd(0)
    # 1 つの BID に複数の entity が付いたら構成比を足して正規化し直す（まれ）
    out = out.groupby(["month", "bid", "node"], as_index=False)["w"].sum()
    out["w"] = out["w"] / out.groupby(["month", "bid"])["w"].transform("sum")
    return out[["month", "bid", "node", "w"]]


@lru_cache(maxsize=2)
def composition(level: int = HIER_LEVEL) -> pd.DataFrame:
    """事業構成（キャッシュつき）。

    Args:
        level (int): hierarchy の階層。

    Returns:
        pd.DataFrame: 列 ``month``、``bid``、``node``、``w``。

    Examples:
        >>> c = composition()  # doctest: +SKIP
        >>> c.groupby(["month", "bid"])["w"].sum().round(6).eq(1).all()  # doctest: +SKIP
        True
    """
    tag = "unsealed" if config.unsealed() else "sealed"
    path = CACHE_DIR / f"composition_L{level}_{tag}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    comp = _build_composition(level)
    path.parent.mkdir(parents=True, exist_ok=True)
    comp.to_pickle(path)
    return comp


def similarity(
    month: pd.Timestamp, members: pd.Index, level: int = HIER_LEVEL
) -> pd.DataFrame:
    """1 か月分の、ユニバース構成銘柄どうしの事業構成のコサイン類似度（対角は 0）。

    Args:
        month (pd.Timestamp): スコア月。
        members (pd.Index): その月のユニバース構成銘柄。
        level (int): hierarchy の階層。

    Returns:
        pd.DataFrame: 銘柄 × 銘柄の類似度（事業構成のある銘柄だけ）。

    Examples:
        >>> S = similarity(pd.Timestamp("2018-06-30"), data.members().loc["2018-06-30"].pipe(lambda s: s[s].index))  # doctest: +SKIP
        >>> (S.values.diagonal() == 0).all()  # doctest: +SKIP
        True
    """
    comp = composition(level)
    c = comp[(comp["month"] == month) & comp["bid"].isin(members)]
    if c.empty:
        return pd.DataFrame()
    W = c.pivot_table(
        index="bid", columns="node", values="w", aggfunc="sum", fill_value=0.0
    )
    V = W.to_numpy()
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = V @ V.T
    np.fill_diagonal(S, 0.0)
    return pd.DataFrame(S, index=W.index, columns=W.index)


def _peer_average(S: pd.DataFrame, x: pd.Series, min_sim: float = MIN_SIM) -> pd.Series:
    """類似度で重み付けした他社の平均 Σ_j S_ij x_j / Σ_j S_ij（x が欠損の他社は除く）。"""
    if S.empty:
        return pd.Series(dtype=float)
    xv = x.reindex(S.columns)
    ok = xv.notna().to_numpy().astype(float)
    Sv = S.to_numpy()
    num = Sv @ np.nan_to_num(xv.to_numpy())
    den = Sv @ ok
    out = pd.Series(num / np.where(den > 0, den, np.nan), index=S.index)
    return out.where(pd.Series(den, index=S.index) >= min_sim)


def _gics_average(
    code: pd.Series, x: pd.Series, min_n: int = MIN_GICS_PEERS
) -> pd.Series:
    """同じ GICS コードの他社の平均（自社を除く）。"""
    df = pd.DataFrame({"g": code, "x": x}).dropna(subset=["g"])
    s = df.groupby("g")["x"].transform("sum")
    n = df.groupby("g")["x"].transform("count")
    own = df["x"].notna()
    s_ex = s - df["x"].fillna(0.0)
    n_ex = n - own.astype(int)
    return (s_ex / n_ex).where(n_ex >= min_n)


@lru_cache(maxsize=1)
def hierarchy_signals() -> dict[str, pd.DataFrame]:
    """事業階層から作る構造のシグナル（モジュールの docstring の表）。

    Returns:
        dict[str, pd.DataFrame]: ``hier:{名前}`` → スコア月 × 銘柄（ユニバース外は NaN）。``gics_*`` は全期間、
        それ以外は事業構成のある月（実質 2013 年以降）だけ値がある。

    Examples:
        >>> sig = hierarchy_signals()  # doctest: +SKIP
    """
    tag = "unsealed" if config.unsealed() else "sealed"
    path = CACHE_DIR / f"hierarchy_signals_L{HIER_LEVEL}_{tag}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    mem = data.members()
    pf = price_features()
    mom12 = pf["mom_12_1"].reindex(index=mem.index, columns=mem.columns)
    mom6 = pf["mom_6_1"].reindex(index=mem.index, columns=mem.columns)
    rev = data.alpha("revision/revision_ntm").reindex(
        index=mem.index, columns=mem.columns
    )
    ind = (gics().reindex(index=mem.index, columns=mem.columns) // 100).where(mem)
    comp_months = set(composition()["month"].unique())
    res: dict[str, dict[pd.Timestamp, pd.Series]] = {
        k: {}
        for k in (
            "peer_mom12",
            "peer_mom6",
            "gics_mom12",
            "class_gap12",
            "lag_gap12",
            "peer_rev",
            "gics_rev",
            "rev_gap",
        )
    }
    for t in mem.index:
        members = mem.columns[mem.loc[t].to_numpy()]
        code = ind.loc[t, members]
        g12 = _gics_average(code, mom12.loc[t, members])
        grv = _gics_average(code, rev.loc[t, members])
        res["gics_mom12"][t] = g12
        res["gics_rev"][t] = grv
        if t not in comp_months:
            continue
        S = similarity(t, members)
        p12 = _peer_average(S, mom12.loc[t, members])
        p6 = _peer_average(S, mom6.loc[t, members])
        prv = _peer_average(S, rev.loc[t, members])
        res["peer_mom12"][t] = p12
        res["peer_mom6"][t] = p6
        res["peer_rev"][t] = prv
        res["class_gap12"][t] = p12 - g12.reindex(p12.index)
        res["lag_gap12"][t] = p12 - mom12.loc[t].reindex(p12.index)
        res["rev_gap"][t] = prv - grv.reindex(prv.index)
    out = {}
    for k, d in res.items():
        p = pd.DataFrame(d).T.reindex(index=mem.index, columns=mem.columns)
        out[f"hier:{k}"] = p.astype(float).where(mem)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    return out


@lru_cache(maxsize=1)
def cross_signals() -> dict[str, pd.DataFrame]:
    """保有者構成 × 事業階層: 国営企業と競合している民間企業か。

    仮説: PSU が多い事業（銀行、保険、石油の販売、電力、通信など）では、民間企業が効率と顧客の取り込みで PSU から
    シェアを奪い続け、その成長が過小評価される（国営の割引の裏側）。

    - ``x:psu_rival_rbics``: 非 PSU の銘柄について、事業構成の類似度で重み付けした他社のうち PSU の割合
      Σ_j S_ij·psu_j / Σ_j S_ij（事業構成のある 2013-07 以降。類似度の合計が :data:`MIN_SIM` 未満は欠損）。
    - ``x:psu_rival_gics``: 同じ GICS 産業（6 桁）の他社のうち PSU の割合（全期間、他社 2 社以上）。
    - PSU 自身と、保有者構成の欠損の銘柄は欠損。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄（0〜1）。

    Examples:
        >>> x = cross_signals()  # doctest: +SKIP
        >>> float(x["x:psu_rival_gics"].stack().max()) <= 1  # doctest: +SKIP
        True
    """
    tag = "unsealed" if config.unsealed() else "sealed"
    path = CACHE_DIR / f"cross_signals_{code_hash()}_{tag}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    mem = data.members()
    psu_raw = ownership_signals()["own:psu"].reindex(
        index=mem.index, columns=mem.columns
    )
    ind = (gics().reindex(index=mem.index, columns=mem.columns) // 100).where(mem)
    comp_months = set(composition()["month"].unique())
    rb: dict[pd.Timestamp, pd.Series] = {}
    gi: dict[pd.Timestamp, pd.Series] = {}
    for t in mem.index:
        members = mem.columns[mem.loc[t].to_numpy()]
        p = psu_raw.loc[t, members]
        gi[t] = _gics_average(ind.loc[t, members], p)
        if t in comp_months:
            rb[t] = _peer_average(similarity(t, members), p)
    out = {}
    for k, d in (("x:psu_rival_rbics", rb), ("x:psu_rival_gics", gi)):
        x = (
            pd.DataFrame(d)
            .T.reindex(index=mem.index, columns=mem.columns)
            .astype(float)
        )
        out[k] = x.where(mem & (psu_raw == 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, path)
    return out


def code_hash() -> str:
    """このモジュールのコードの MD5 の先頭 8 桁（学習スコアのキャッシュ名に入れ、コードを変えたら作り直す）。

    Returns:
        str: 8 桁の 16 進数。

    Examples:
        >>> len(code_hash())
        8
    """
    import hashlib
    from pathlib import Path

    return hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:8]


def structure_signals() -> dict[str, pd.DataFrame]:
    """保有者構成と事業階層のシグナルをまとめて返す。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄。

    Examples:
        >>> len(structure_signals()) > 20  # doctest: +SKIP
        True
    """
    return {**ownership_signals(), **hierarchy_signals(), **cross_signals()}
