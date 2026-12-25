"""s05 事業階層・セグメントのシグナル（第 2 ラウンド、単独の強さ。``PLAN_round2.md`` の s05）。

第 1 ラウンドの hierarchy シグナル（:func:`structure.hierarchy_signals` の ``hier:*``、:func:`structure.cross_signals`
の ``x:*``）と、ユーザーが作った事業セグメントのスコア（``input/msci_india_imi/alpha/segment``、
``scripts/build_segment.py``）を、:mod:`auto_research_india.common.standalone` の :class:`~standalone.Spec`
にする。名前・向きは計画書の表のとおり（結果を見た後で向きを変えない）。

種類は連続値（rank）が基本。ただし値の多くが同じ値にそろい、その同順位が有利な側の端（向きをそろえた後の最大値）に
固まるシグナルは、上位 20% を作れない（ハーネスの中央順位パーセンタイルでは、上端の同順位が 4 割を超えると Q5 が
空になり、4 割以下でも Q5 は「同順位の全員」になる）。計画書とハーネスの規則（同順位が多ければフラグにする）に従い、
次の 4 本は「有利な側の値を持つ」フラグにした（向きは事前のまま）。判断は値の分布だけで決め、リターンは見ていない。

- ``seg:core_share`` / ``seg:seg_hhi`` / ``seg:core_share_p``: 値 = 1（単一事業・利益が 1 事業に集中）。
  ``core_share = 1`` と ``seg_hhi = 1`` は同じ銘柄になる（同じフラグ）。
- ``seg:new_share``: 値 > 0（前 2 年度に無かった事業がある）。向き −1 なので「避ける」。

フラグは、素の値が有効な銘柄が :data:`standalone.MIN_VALID` 未満の月は立てない（rank と同じく、その月は
シグナルなし）。

| 名前 | 種類 | 向き | 定義 | 仮説（インドの構造） |
| --- | --- | --- | --- | --- |
| ``hier:peer_mom12`` | rank | +1 | 事業構成（hierarchy の L4 の売上構成比）のコサイン類似度で重み付けした他社の 12-1 か月モメンタム | 事業構成の似た同業の勢いが波及する |
| ``hier:peer_mom6`` | rank | +1 | 同じく 6-1 か月 | 同上（速い版） |
| ``hier:gics_mom12`` | rank | +1 | 同じ GICS 産業（6 桁）の他社の 12-1 か月モメンタムの平均 | 通常の業種モメンタム（比較用） |
| ``hier:class_gap12`` | rank | +1 | ``peer_mom12 − gics_mom12`` | GICS 分類と実際の事業の勢いのずれ |
| ``hier:lag_gap12`` | rank | +1 | ``peer_mom12 −`` 自社の 12-1 か月モメンタム | 経済的な同業に遅れた銘柄が追いつく |
| ``hier:peer_rev`` | rank | +1 | 類似度で重み付けした他社の予想改訂（``revision_ntm``）の平均 | 同業の予想改訂の波及 |
| ``hier:gics_rev`` | rank | +1 | 同じ GICS 産業の他社の予想改訂の平均 | 同上（GICS の同業） |
| ``hier:rev_gap`` | rank | +1 | ``peer_rev − gics_rev`` | 同上（分類のずれ） |
| ``x:psu_rival_rbics`` | rank | +1 | 非 PSU の銘柄の、類似度で重み付けした他社に占める PSU（政府 ≥ 50%）の割合 | PSU と競合する民間企業がシェアを奪う |
| ``x:psu_rival_gics`` | rank | +1 | 非 PSU の銘柄の、同じ GICS 産業の他社に占める PSU の割合 | 同上（GICS の同業） |
| ``seg:core_share`` | flag | +1 | 最大ノード（L3）の構成比 = 1（単一事業） | コングロマリットの割引。絞り込みは評価される |
| ``seg:seg_hhi`` | flag | +1 | 構成比のハーフィンダール指数（L3）= 1（``core_share`` = 1 と同じ銘柄） | 同上 |
| ``seg:focus_chg`` | rank | +1 | HHI の前年度差（正 = 絞り込み） | 同上（絞り込みの変化） |
| ``seg:new_share`` | flag | −1 | 前 2 年度に無かったノード（L3）の当年度の構成比 > 0 | 新しい事業への多角化（帝国建設） |
| ``seg:nc_contrib`` | rank | +1 | 主力以外の事業の売上成長寄与 (1 − w_c,f)(1 + G) − (1 − w_c,f−1) | 主力以外の事業の伸び |
| ``seg:nc_contrib_p`` | rank | +1 | 同じ式で、主力を前年度の推定利益が最大のノードにしたもの | 同上 |
| ``seg:mix_tailwind`` | rank | +1 | Σ w_k,f · g_k（g_k は全インド企業の業種の売上成長、L4） | 事業構成の追い風 |
| ``seg:mix_shift`` | rank | +1 | Σ (w_k,f − w_k,f−1) · g_k | 成長業種への構成の改善 |
| ``seg:excess_growth`` | rank | +1 | G − Σ w_k,f−1 · g_k | 業種を上回る成長 |
| ``seg:mix_profit`` | rank | +1 | Σ w_k · π_k（π_k は単一事業企業の営業利益率の中央値。金融除く） | 事業構成から見た収益性 |
| ``seg:excess_profit`` | rank | +1 | ``ois_act − mix_profit`` | 同上（業種構成比の超過） |
| ``seg:core_margin_rel`` | rank | +1 | ``excess_profit`` / w_c（主力の構成比 ≥ 0.4） | 主力事業の業種比の収益性 |
| ``seg:core_margin_rel_p`` | rank | +1 | 同じく、主力を当年度の推定利益が最大のノードに | 同上 |
| ``seg:core_share_p`` | flag | +1 | 推定利益の重み p_k ∝ w_k · max(π_k, 0) の最大値 = 1 | 利益が 1 事業に集中 |
| ``seg:pc_ret`` | rank | +1 | Σ w_k · r̄_k,t（単一事業企業の当月 EW リターン、自社除く。複数事業の企業のみ） | 純粋な同業の当月リターンの波及（Cohen & Lou 2012） |
| ``seg:pc_ret_v`` | rank | +1 | 同じく推定価値の重み v_k ∝ w_k · (P/S)_k | 同上 |
| ``seg:pc_gap`` | rank | +1 | ``pc_ret −`` 自社の当月リターン | 純粋な同業への追いつき |
| ``seg:pc_gap_v`` | rank | +1 | 同じく推定価値の重み | 同上 |
| ``seg:sotp_gap`` | rank | +1 | ln(Σ w_k · P/S 中央値_k / 自社の P/S)（金融除く） | 事業ごとの P/S で見た割安（SOTP との差） |
| ``hier:peer_ret1`` | rank | +1 | （探索的）類似度で重み付けした他社の当月リターン（全銘柄） | ``pc_ret`` を全銘柄に広げた版（情報の遅い波及） |

時点の扱い: どれもスコア月 ``t`` の月末までの情報だけで作る。事業構成は月末 ``t`` のスナップショット（公表日が月末
以前のレポートのうち、会計期末から 24 か月以内の最新のもの）、モメンタムは ``t−1`` までの価格、``pc_ret`` と
``hier:peer_ret1`` は月 ``t`` のリターン、PSU は保有者構成のファイル ``t−1``（1 か月ラグ）。hierarchy の親子関係
だけは最新の定義を使う（``scripts/build_segment.py`` と同じ。売上の値は時点どおり）。

Examples:
    >>> from auto_research_india.common import sig_hier
    >>> len(sig_hier.SIGNALS)
    30
    >>> specs = sig_hier.specs()  # doctest: +SKIP
    >>> [s.name for s in specs][:2]  # doctest: +SKIP
    ['hier:peer_mom12', 'hier:peer_mom6']
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from auto_research.common import config, data

from . import standalone as sa
from . import structure

#: 系統（:class:`standalone.Spec` の ``family``）
FAMILY: str = "hierarchy"
#: 同順位・フラグの判定の許容誤差
TOL: float = 1e-9


@dataclass(frozen=True)
class SignalDef:
    """1 本のシグナルの事前の定義（データは読まない）。

    Attributes:
        name (str): シグナル名（``PLAN_round2.md`` の名前）。
        source (str): 素の値の出どころ。``"hier"``（:func:`structure.hierarchy_signals`）、``"cross"``
            （:func:`structure.cross_signals`）、``"segment"``（``alpha/segment``）、``"peer_ret"``（:func:`peer_ret1`）。
        key (str): 出どころの中のキー（``"hier:peer_mom12"``、``"core_share"`` など）。
        sign (int): 事前の向き（+1 = 高いほど良い、−1 = 悪い）。
        kind (str): ``"rank"`` または ``"flag"``。
        flag_rule (str): フラグの作り方（:func:`tie_flag`）。``"max"`` = 値が 1（有利な側の端の同順位）、
            ``"pos"`` = 値 > 0。rank は ``""``。
        hypothesis (str): 仮説（インドの市場構造との関係）。探索的なものは ``"（探索的）"`` で始める。

    Examples:
        >>> d = SignalDef("seg:x", "segment", "x", 1, "rank", "", "仮説")
        >>> d.exploratory
        False
    """

    name: str
    source: str
    key: str
    sign: int
    kind: str
    flag_rule: str
    hypothesis: str

    @property
    def exploratory(self) -> bool:
        """計画書に無い、探索的に足したシグナルか。

        Returns:
            bool: 仮説が ``"（探索的）"`` で始まれば True。
        """
        return self.hypothesis.startswith("（探索的）")


def _h(name: str, hypothesis: str) -> SignalDef:
    """``hier:*`` の連続値（向き +1）の定義を作る補助。

    Args:
        name (str): ``hier:`` で始まる名前（:func:`structure.hierarchy_signals` のキーと同じ）。
        hypothesis (str): 仮説。

    Returns:
        SignalDef: 定義。
    """
    return SignalDef(name, "hier", name, 1, "rank", "", hypothesis)


def _x(name: str, hypothesis: str) -> SignalDef:
    """``x:*`` の連続値（向き +1）の定義を作る補助。

    Args:
        name (str): ``x:`` で始まる名前（:func:`structure.cross_signals` のキーと同じ）。
        hypothesis (str): 仮説。

    Returns:
        SignalDef: 定義。
    """
    return SignalDef(name, "cross", name, 1, "rank", "", hypothesis)


def _s(
    key: str, hypothesis: str, sign: int = 1, kind: str = "rank", rule: str = ""
) -> SignalDef:
    """``seg:*``（``alpha/segment/{key}``）の定義を作る補助。

    Args:
        key (str): ``alpha/segment`` のスコア名。
        hypothesis (str): 仮説。
        sign (int): 向き。
        kind (str): ``"rank"`` / ``"flag"``。
        rule (str): フラグの作り方（:func:`tie_flag`）。

    Returns:
        SignalDef: 定義（名前は ``seg:{key}``）。
    """
    return SignalDef(f"seg:{key}", "segment", key, sign, kind, rule, hypothesis)


_CONGLO = "コングロマリットの割引（インドの多角化した企業グループ）。事業の絞り込みは評価される"
_PROFIT = "事業構成から見た収益性（業種の利益率で測った事業の質）"
_PC = "純粋な同業（単一事業企業）の当月リターンが、複数事業の企業へ遅れて波及する（Cohen & Lou 2012）"
_PCGAP = "純粋な同業の当月リターンに対する遅れが、翌月に追いつく"

#: s05 のシグナル（計画書の表の順。最後の 1 本は探索的）
SIGNALS: tuple[SignalDef, ...] = (
    _h(
        "hier:peer_mom12",
        "事業構成の似た同業（hierarchy）の 12-1 か月の勢いが個社に波及する",
    ),
    _h(
        "hier:peer_mom6",
        "事業構成の似た同業（hierarchy）の 6-1 か月の勢いが個社に波及する",
    ),
    _h("hier:gics_mom12", "通常の業種モメンタム（GICS 産業、比較用）"),
    _h("hier:class_gap12", "GICS 分類に沿った資金の流れと、実際の事業の勢いのずれ"),
    _h(
        "hier:lag_gap12",
        "経済的な同業に遅れた銘柄が追いつく（第 1 ラウンドの IC は逆向き。事前の向きのまま評価）",
    ),
    _h("hier:peer_rev", "事業構成の似た同業の予想改訂が個社に波及する"),
    _h("hier:gics_rev", "GICS 産業の同業の予想改訂が個社に波及する"),
    _h("hier:rev_gap", "同業の予想改訂の、GICS 分類とのずれ（業績版の分類のずれ）"),
    _x(
        "x:psu_rival_rbics",
        "PSU と競合する民間企業が、効率と顧客の取り込みでシェアを奪う",
    ),
    _x("x:psu_rival_gics", "PSU と競合する民間企業がシェアを奪う（GICS の同業）"),
    _s("core_share", _CONGLO, kind="flag", rule="max"),
    _s("seg_hhi", _CONGLO, kind="flag", rule="max"),
    _s("focus_chg", _CONGLO + "（前年度からの絞り込み）"),
    _s(
        "new_share",
        "新しい事業への多角化（グループの帝国建設）は少数株主に不利",
        sign=-1,
        kind="flag",
        rule="pos",
    ),
    _s("nc_contrib", "主力以外の事業の伸び"),
    _s("nc_contrib_p", "主力以外の事業の伸び（主力を推定利益で決めた版）"),
    _s("mix_tailwind", "事業構成の追い風（伸びる業種にいる）"),
    _s("mix_shift", "事業構成の改善（伸びる業種へのシフト）"),
    _s("excess_growth", "事業構成で説明できない、業種を上回る成長"),
    _s("mix_profit", _PROFIT),
    _s("excess_profit", _PROFIT + "（業種構成比の超過）"),
    _s("core_margin_rel", _PROFIT + "（主力事業の業種比の利益率）"),
    _s("core_margin_rel_p", _PROFIT + "（利益の主力事業の業種比の利益率）"),
    _s("core_share_p", _PROFIT + "（利益が 1 事業に集中）", kind="flag", rule="max"),
    _s("pc_ret", _PC),
    _s("pc_ret_v", _PC + "（推定価値の重み）"),
    _s("pc_gap", _PCGAP),
    _s("pc_gap_v", _PCGAP + "（推定価値の重み）"),
    _s(
        "sotp_gap",
        "事業ごとの P/S で見た割安（SOTP との差）。コングロマリットの割引の裏側",
    ),
    SignalDef(
        "hier:peer_ret1",
        "peer_ret",
        "peer_ret1",
        1,
        "rank",
        "",
        "（探索的）seg:pc_ret を全銘柄に広げた版。事業構成の似た同業（hierarchy）の当月リターンが翌月に"
        "個社へ遅れて波及する（アナリストの少ない市場での情報の遅い伝わり）",
    ),
)


# --------------------------------------------------------------------------- 純粋な部品（テスト対象）
def to_score_panel(panel: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """パネルの日付を月末にそろえ、スコア月 × 銘柄に並べ直して構成銘柄に絞る。

    ``members`` に無い月（封印の後の月など）の行は落ちる。値は同じ月の行をそのまま使う（ずらさない）。

    Args:
        panel (pd.DataFrame): 日付 × 銘柄の値。
        members (pd.DataFrame): スコア月（月末）× 銘柄の構成フラグ（bool）。

    Returns:
        pd.DataFrame: ``members`` と同じ形の float（構成外は NaN）。

    Examples:
        >>> mem = pd.DataFrame({"a": [True, True], "b": [True, False]},
        ...                    index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
        >>> p = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]},
        ...                  index=pd.to_datetime(["2020-01-15", "2020-02-10", "2020-03-31"]))
        >>> to_score_panel(p, mem).to_numpy().tolist()
        [[1.0, 4.0], [2.0, nan]]
    """
    p = panel.copy()
    p.index = data.to_month_end(p.index)
    p = p[~p.index.duplicated(keep="last")]
    p = p.reindex(index=members.index, columns=members.columns).astype(float)
    return p.where(members.astype(bool))


def tie_flag(
    panel: pd.DataFrame,
    members: pd.DataFrame,
    rule: str,
    min_valid: int = sa.MIN_VALID,
) -> pd.DataFrame:
    """同順位の多い連続値をフラグにする（同じ月の値だけを使う）。

    Args:
        panel (pd.DataFrame): スコア月 × 銘柄の素の値。
        members (pd.DataFrame): スコア月 × 銘柄の構成フラグ（bool）。
        rule (str): ``"max"`` = 値 ≥ 1 − :data:`TOL`（構成比・集中度が 1）、``"pos"`` = 値 > :data:`TOL`。
        min_valid (int): 構成銘柄のうち値が有効な銘柄がこれ未満の月は、フラグを立てない（シグナルなし）。

    Returns:
        pd.DataFrame: ``members`` と同じ形の bool（値の欠損・構成外は False）。

    Raises:
        ValueError: ``rule`` が未知のとき。

    Examples:
        >>> mem = pd.DataFrame(True, index=pd.to_datetime(["2020-01-31"]), columns=list("abc"))
        >>> p = pd.DataFrame([[1.0, 0.6, np.nan]], index=mem.index, columns=mem.columns)
        >>> tie_flag(p, mem, "max", min_valid=2).iloc[0].tolist()
        [True, False, False]
    """
    x = to_score_panel(panel, members)
    if rule == "max":
        f = x >= 1.0 - TOL
    elif rule == "pos":
        f = x > TOL
    else:
        raise ValueError(f"未知の rule: {rule}")
    valid = x.notna()
    f = f & valid
    f.loc[valid.sum(axis=1) < min_valid] = False
    return f.astype(bool)


def favorable_tie_share(
    panel: pd.DataFrame,
    members: pd.DataFrame,
    sign: int,
    min_valid: int = sa.MIN_VALID,
) -> pd.Series:
    """向きをそろえた値の最大値に並ぶ（有利な側の端の同順位の）銘柄の割合を月ごとに返す。

    これが :data:`standalone.TOP_SHARE`（0.2）以上なら、中央順位パーセンタイルで上位 20% を作れない
    （Q5 が空か、同順位の全員になる）。リターンは使わない（シグナルの種類を決めるための診断）。

    Args:
        panel (pd.DataFrame): スコア月 × 銘柄の素の値。
        members (pd.DataFrame): スコア月 × 銘柄の構成フラグ（bool）。
        sign (int): 事前の向き。
        min_valid (int): 有効な銘柄がこれ未満の月は NaN。

    Returns:
        pd.Series: スコア月 → 割合（0〜1）。

    Examples:
        >>> mem = pd.DataFrame(True, index=pd.to_datetime(["2020-01-31"]), columns=list("abcd"))
        >>> p = pd.DataFrame([[0.0, 0.0, 0.0, 0.5]], index=mem.index, columns=mem.columns)
        >>> favorable_tie_share(p, mem, sign=-1, min_valid=2).tolist()
        [0.75]
    """
    x = to_score_panel(panel, members) * sign
    top = x.max(axis=1)
    at_top = x.ge(top - TOL, axis=0) & x.notna()
    n = x.notna().sum(axis=1)
    share = at_top.sum(axis=1) / n.replace(0, np.nan)
    return share.where(n >= min_valid)


def peer_return(
    ret: pd.DataFrame,
    members: pd.DataFrame,
    sim: Callable[[pd.Timestamp, pd.Index], pd.DataFrame],
    months: Iterable[pd.Timestamp],
    min_sim: float = structure.MIN_SIM,
) -> pd.DataFrame:
    """類似度で重み付けした他社の当月リターン Σ_j S_ij r_j,t / Σ_j S_ij（自社を除く）。

    スコア月 ``t`` の値は、月 ``t`` のリターン（``ret`` の行 ``t``）と月 ``t`` の類似度だけで作る。
    ``months`` に無い月（事業構成の無い月）は NaN。類似度の合計が ``min_sim`` 未満の銘柄も NaN。

    Args:
        ret (pd.DataFrame): 月末 × 銘柄の当月リターン（行 ``t`` = 月 ``t`` のリターン）。
        members (pd.DataFrame): スコア月 × 銘柄の構成フラグ（bool）。
        sim (Callable[[pd.Timestamp, pd.Index], pd.DataFrame]): ``(月, 構成銘柄) → 類似度`` の関数
            （:func:`structure.similarity` と同じ形。対角は 0）。
        months (Iterable[pd.Timestamp]): 計算する月。
        min_sim (float): 類似度の合計の下限。

    Returns:
        pd.DataFrame: ``members`` と同じ形（構成外は NaN）。

    Examples:
        >>> idx = pd.to_datetime(["2020-01-31"])
        >>> mem = pd.DataFrame(True, index=idx, columns=list("ab"))
        >>> S = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=list("ab"), columns=list("ab"))
        >>> r = pd.DataFrame([[0.1, -0.2]], index=idx, columns=list("ab"))
        >>> peer_return(r, mem, lambda t, m: S, idx).iloc[0].tolist()
        [-0.2, 0.1]
    """
    mem = members.astype(bool)
    out: dict[pd.Timestamp, pd.Series] = {}
    for t in months:
        if t not in mem.index:
            continue
        names = mem.columns[mem.loc[t].to_numpy()]
        S = sim(t, names)
        if S.empty:
            continue
        if t in ret.index:
            r = ret.loc[t].reindex(names)
        else:
            r = pd.Series(np.nan, index=names, dtype=float)
        out[t] = structure._peer_average(S, r, min_sim)
    if not out:
        return pd.DataFrame(np.nan, index=mem.index, columns=mem.columns)
    df = pd.DataFrame(out).T.reindex(index=mem.index, columns=mem.columns)
    return df.astype(float).where(mem)


# --------------------------------------------------------------------------- データを読む部分
def peer_ret1() -> pd.DataFrame:
    """``hier:peer_ret1``（探索的）: 事業構成の似た他社の当月リターン（全銘柄）。

    リターンは最終スコア月より後の行を落としてから使う（``data.returns`` は評価用に翌月まで返すため）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄（構成外・事業構成の無い月は NaN）。

    Examples:
        >>> p = peer_ret1()  # doctest: +SKIP
        >>> p.index.max() <= config.last_score_month()  # doctest: +SKIP
        True
    """
    mem = data.members()
    ret = data.returns("rtn")
    ret = ret.loc[ret.index <= config.last_score_month()]
    comp_months = set(structure.composition()["month"].unique())
    months = [t for t in mem.index if t in comp_months]
    return peer_return(ret, mem, structure.similarity, months)


def raw_panels() -> dict[str, pd.DataFrame]:
    """全シグナルの素の値（フラグにする前、向きを掛ける前）を読む。

    Returns:
        dict[str, pd.DataFrame]: 名前 → スコア月 × 銘柄の float（構成外は NaN）。

    Examples:
        >>> raw = raw_panels()  # doctest: +SKIP
        >>> sorted(raw)[:2]  # doctest: +SKIP
        ['hier:class_gap12', 'hier:gics_mom12']
    """
    mem = data.members()
    hier = structure.hierarchy_signals()
    cross = structure.cross_signals()
    out: dict[str, pd.DataFrame] = {}
    for d in SIGNALS:
        if d.source == "hier":
            p = hier[d.key]
        elif d.source == "cross":
            p = cross[d.key]
        elif d.source == "segment":
            p = data.alpha(f"segment/{d.key}")
        elif d.source == "peer_ret":
            p = peer_ret1()
        else:
            raise ValueError(f"未知の source: {d.source}")
        out[d.name] = to_score_panel(p, mem)
    return out


def specs(raw: dict[str, pd.DataFrame] | None = None) -> list[sa.Spec]:
    """s05 のシグナルを :class:`standalone.Spec` の一覧にする。

    Args:
        raw (dict[str, pd.DataFrame] | None): :func:`raw_panels` の結果（None なら読む）。

    Returns:
        list[sa.Spec]: :data:`SIGNALS` の順。フラグは :func:`tie_flag` で作った bool のパネル。

    Examples:
        >>> s = specs()  # doctest: +SKIP
        >>> {x.kind for x in s}  # doctest: +SKIP
        {'flag', 'rank'}
    """
    raw = raw_panels() if raw is None else raw
    mem = data.members()
    out = []
    for d in SIGNALS:
        p = raw[d.name]
        if d.kind == "flag":
            p = tie_flag(p, mem, d.flag_rule)
        out.append(
            sa.Spec(
                name=d.name,
                family=FAMILY,
                panel=p,
                sign=d.sign,
                kind=d.kind,
                hypothesis=d.hypothesis,
            )
        )
    return out


def diagnostics(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """開発期間の値の分布の診断（有効な月・銘柄数・有利な側の端の同順位・フラグの数）。リターンは使わない。

    Args:
        raw (dict[str, pd.DataFrame]): :func:`raw_panels` の結果。

    Returns:
        pd.DataFrame: 行 = シグナル、列 ``kind``・``sign``・``first_valid``（有効な銘柄が
        :data:`standalone.MIN_VALID` 以上の最初のスコア月）・``n_valid_months``・``mean_valid``・
        ``member_cover``（有効な月の構成銘柄に占める有効な銘柄の割合）・``tie_share``（:func:`favorable_tie_share`
        の平均）・``mean_flag``・``flag_share``（フラグのみ。有効な銘柄に占める割合）。

    Examples:
        >>> diag = diagnostics(raw_panels())  # doctest: +SKIP
        >>> diag.loc["seg:core_share", "tie_share"] > sa.TOP_SHARE  # doctest: +SKIP
        True
    """
    mem = data.members()
    dev = (mem.index >= config.EVAL_START) & (mem.index <= config.DEV_END)
    rows = {}
    for d in SIGNALS:
        x = raw[d.name].loc[dev]
        n = x.notna().sum(axis=1)
        act = n >= sa.MIN_VALID
        row: dict[str, object] = {
            "kind": d.kind,
            "sign": d.sign,
            "first_valid": n.index[act][0].strftime("%Y-%m") if act.any() else "",
            "n_valid_months": int(act.sum()),
            "mean_valid": float(n[act].mean()) if act.any() else np.nan,
            "member_cover": float(
                (n[act] / mem.loc[dev].sum(axis=1)[act]).mean() if act.any() else np.nan
            ),
            "tie_share": float(favorable_tie_share(x, mem.loc[dev], d.sign).mean()),
        }
        if d.kind == "flag":
            f = tie_flag(x, mem.loc[dev], d.flag_rule)
            nf = f.sum(axis=1)[act]
            row["mean_flag"] = float(nf.mean()) if len(nf) else np.nan
            row["flag_share"] = float((nf / n[act]).mean()) if len(nf) else np.nan
        rows[d.name] = row
    return pd.DataFrame(rows).T
