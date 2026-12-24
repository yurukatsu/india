"""FactSet の hierarchy データ（事業セグメント別売上）から事業別スコアを作り、``input`` の alpha 形式で書き出す。

入力は ``data/factset_hier/`` の 2 つ（どちらも pandas 3 の pickle なので、先に ``--dump-parquet`` で
``data/factset_hier/parquet/`` に変換しておく）。

- ``hier/``: hierarchy データの月末スナップショット（2013-04〜2026-12、実質 2015-01 から）。
  ``reports``（企業 × 年次レポート: 会計期間、当年・前年の売上 ``y0_total_rev`` / ``y1_total_rev``、公表日）と
  ``sectors``（レポート × セクター（ノード）: 階層 ``sector_level``、売上比率 ``segment_pct``、売上 ``segment_rev``）、
  ``sector_definition``（ノードの親子関係と名称）。金額は USD 建て。
- ``id_maps.pickle``: 月ごとの BID → FactSet entity（``fsym_id_e``）。

データの性質（2026-12 の調査）:

- 年次（会計年度）で、公表は期末から中央値 6.7 か月後（3 月決算なら 10 月ごろ）。スナップショットの
  ``start_date``（公表日）はすべて月末以前で、ポイント・イン・タイムとして使える。ただしレポートの 3.7% は
  スナップショットの間で中身が書き換わるので、構成比はスナップショットごとに取る。
- 階層は L1〜L11 で、枝によって深さが違う。末端（そのレポート内で子を持たないノード）の売上比率の合計は
  中央値 100%（5% は 90% 未満、負の行は連結消去）。そこで末端を集計の単位とし、基準の階層 L より深い末端は
  L の祖先に、浅い末端はそのまま（L のノードとみなす）集計する。
- 前年売上 ``y1`` は、前年度レポートの ``y0`` と一致しない（比の中央値 0.976）。年ごとに別の為替レートで
  USD 換算されているためで、成長率は同じレポート内の ``y0 / y1`` で測る（同じレートでの比 = INR の伸び）。
- 利益・資産はない。収益性は既存の ``core/ois_act``（営業利益率）から、単一事業の企業の業種中央値を使って推定する。

記号: 企業 i、セクター（ノード）k、当年度レポート f、前年度 f−1。w_ik は売上構成比、主力事業 c は前年度の最大ノード
（前年度が無ければ当年度）、G_i = y0 / y1 − 1 は同じレポート内の売上成長率。

| スコア | 定義 | 階層 |
| --- | --- | --- |
| ``core_share`` | 当年度の最大ノードの構成比 max_k w_ik,f | L3 |
| ``seg_hhi`` | 構成比のハーフィンダール指数 Σ_k w_ik,f² | L3 |
| ``nc_contrib`` | 主力以外の事業の成長寄与 (1 − w_ic,f)(1 + G_i) − (1 − w_ic,f−1) | L3 |
| ``new_share`` | 前 2 年度に無かったノードの当年度の構成比 | L3 |
| ``focus_chg`` | Σ w_f² − Σ w_f−1²（事業の絞り込み） | L3 |
| ``mix_tailwind`` | Σ_k w_ik,f · g_k。g_k は業種 k の売上成長率（全インド企業、自社除く） | L4 |
| ``mix_shift`` | Σ_k (w_ik,f − w_ik,f−1) · g_k（成長業種へのシフト） | L4 |
| ``excess_growth`` | G_i − Σ_k w_ik,f−1 · g_k（事業構成では説明できない成長） | L4 |
| ``mix_profit`` | Σ_k w_ik · π_k。π_k は業種 k の単一事業企業の ``ois_act`` 中央値 | L3（不足時 L2） |
| ``excess_profit`` | ``ois_act`` − ``mix_profit`` | L3（不足時 L2） |
| ``core_margin_rel`` | ``excess_profit`` / w_ic（超過分をすべて主力事業に帰属させた主力の業種比利益率） | L3（不足時 L2） |
| ``pc_ret`` | 疑似コングロマリット・リターン Σ_k w_ik · r̄_k,t（Cohen & Lou 2012）。複数事業の企業のみ | L3（不足時 L2） |
| ``pc_gap`` | ``pc_ret`` − 自社の当月リターン | L3（不足時 L2） |
| ``sotp_gap`` | ln(Σ_k w_ik · 業種 k の P/S 中央値 / 自社の P/S)。P/S = 1 / ``sp_act`` | L3（不足時 L2） |
| ``core_share_p`` | 推定利益の重み p_ik の最大値 | L3（不足時 L2） |
| ``nc_contrib_p`` | ``nc_contrib`` の主力 c を、前年度の推定利益が最大のノードにしたもの | L3（不足時 L2） |
| ``core_margin_rel_p`` | ``excess_profit`` / w_ic（c は当年度の推定利益が最大のノード、w_ic ≥ ``CORE_MIN_SHARE_P``） | L3（不足時 L2） |
| ``pc_ret_v`` | Σ_k v_ik · r̄_k,t（推定価値の重み）。複数事業の企業のみ | L3（不足時 L2） |
| ``pc_gap_v`` | ``pc_ret_v`` − 自社の当月リターン | L3（不足時 L2） |

重み: ``segment_pct`` は売上の比率なので、w_ik は売上構成比。利益率の低い大口事業（石油精製、卸売など）の比重が大きく
出るので、主力事業の決め方と疑似コングロマリットには、同業の単一事業企業の比率で換算した重みも用意する。

- 推定利益の重み p_ik ∝ w_ik · max(π_k, 0)（π_k は業種 k の ``ois_act`` 中央値）
- 推定価値の重み v_ik ∝ w_ik · (P/S)_k（(P/S)_k は業種 k の P/S 中央値）

どちらも換算比率のあるノードの売上構成比の合計が ``MIN_PEER_COVER`` 以上の企業だけ作り、無いノードは落として正規化する。
金融の業種には換算比率が無い（基準値の企業から金融を除くため）。

業種の基準値（π_k、r̄_k、P/S 中央値）は、その月のユニバースの単一事業企業（最大ノードの構成比 ≥ 0.8）から取る。
L3 で ``MIN_PEERS`` 社に満たない業種は L2 の祖先の値を使う。業種成長 g_k は ``hier`` の全企業から取り、
L4 で ``MIN_FIRMS_GROWTH`` 社に満たなければ L3、L2、L1 の順に祖先の値を使う。

データの扱い:

- 会計期末から ``MAX_AGE_MONTHS`` か月を超えたレポートは使わない（全スコア欠損）。
- 売上成長率 G が ``GROWTH_RANGE`` の外（前年売上がほぼ 0 など）は欠損にする。
- 末端の売上比率の合計が ``LEAF_SUM_RANGE`` の外のレポートは使わない。
- 分類の組み替えの疑い: 構成の変化 ½Σ|w_f − w_f−1| が ``RECLASS_TV`` を超え、かつ |G| が ``RECLASS_G`` 未満
  なら、前年度との比較を使うスコア（``nc_contrib``・``new_share``・``focus_chg``・``mix_shift``・
  ``excess_growth``）を欠損にし、業種成長 g_k の集計からも除く。
- 収益性と ``sotp_gap`` は金融（GICS 40）を除く（基準値の企業にも使わない）。
- ``sector_definition`` の親子関係は最新の定義を使う（セクター定義の改訂で親が変わったノードは、過去の月も最新の親で
  集計される。売上の値は時点どおり）。

タイミング: 月末 t のスナップショットから月末 t のスコアを作り、翌月 t+1 のリターンで評価する。
``pc_ret`` / ``pc_gap`` は月 t のリターン（``risk_models/GEMLT/return`` の ``rtn``）を使う。

Examples:
    pickle を parquet に変換（pandas 3 の一時環境で 1 回だけ）::

        uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \\
            python -I scripts/build_segment.py --dump-parquet

    全スコアを生成::

        uv run python scripts/build_segment.py
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from alphaeval.dates import to_int
from alphaeval.io import InputStore, write_score_file

logger = logging.getLogger("build_segment")

DEFAULT_RAW_DIR = Path("data") / "factset_hier"
DEFAULT_INPUT_ROOT = Path("input") / "msci_india_imi"
GROUP = "segment"

LEVEL_CORE = 3  # 主力・非主力・新規・HHI の階層
LEVEL_IND = 4  # 業種成長の階層
LEVEL_PEER = 3  # 収益性・P/S・リターンの業種基準値の階層
LEVEL_PEER_FALLBACK = 2
MIN_PEERS = 5  # 業種基準値に要る単一事業企業の数（ユニバース内）
MIN_FIRMS_GROWTH = 10  # 業種成長に要る企業数（自社を除く、全インド企業）
PURE_SHARE = 0.8  # 単一事業とみなす最大ノードの構成比
MULTI_MAX_CORE = 0.9  # pc_ret を作る複数事業企業の条件（最大ノードの構成比がこれ未満）
MIN_PEER_COVER = 0.7  # 基準値のあるノードの構成比の合計がこれ未満なら欠損
CORE_MIN_SHARE = 0.4  # core_margin_rel を作る主力の構成比の下限
CORE_MIN_SHARE_P = 0.2  # core_margin_rel_p を作る利益主力の売上構成比の下限
MAX_AGE_MONTHS = 24
LEAF_SUM_RANGE = (80.0, 120.0)
RECLASS_TV = 0.3
RECLASS_G = 0.15
G_CLIP = (-0.5, 1.0)  # 業種成長のクリップ
GROWTH_RANGE = (-0.9, 4.0)  # 企業の売上成長率 G がこの外ならデータ異常として欠損
FIN_SECTOR = 40

NAMES = [
    "core_share",
    "seg_hhi",
    "nc_contrib",
    "new_share",
    "focus_chg",
    "mix_tailwind",
    "mix_shift",
    "excess_growth",
    "mix_profit",
    "excess_profit",
    "core_margin_rel",
    "pc_ret",
    "pc_gap",
    "sotp_gap",
    "core_share_p",
    "nc_contrib_p",
    "core_margin_rel_p",
    "pc_ret_v",
    "pc_gap_v",
]

DESCRIPTIONS: dict[str, str] = {
    "core_share": "最大ノード（L3）の構成比",
    "seg_hhi": "構成比のハーフィンダール指数（L3）",
    "nc_contrib": "主力以外の事業の売上成長寄与 (1 − w_c,f)(1 + G) − (1 − w_c,f−1)（L3、主力は前年度の最大ノード）",
    "new_share": "前 2 年度に無かったノードの当年度の構成比（L3）",
    "focus_chg": "HHI の前年度差（L3、正 = 絞り込み）",
    "mix_tailwind": "Σ w_k,f · g_k（業種成長は全インド企業、自社除く。L4、不足時は祖先）",
    "mix_shift": "Σ (w_k,f − w_k,f−1) · g_k（L4）",
    "excess_growth": "G − Σ w_k,f−1 · g_k（L4）",
    "mix_profit": "Σ w_k · π_k（π は単一事業企業の ois_act 中央値。L3、不足時 L2。金融除く）",
    "excess_profit": "ois_act − mix_profit（金融除く）",
    "core_margin_rel": "excess_profit / w_c（主力の構成比 ≥ 0.4。金融除く）",
    "pc_ret": "Σ w_k · r̄_k,t（単一事業企業の当月 EW リターン、自社除く。最大ノード < 0.9 の企業のみ）",
    "pc_gap": "pc_ret − 自社の当月リターン",
    "sotp_gap": "ln(Σ w_k · P/S 中央値_k / 自社 P/S)（P/S = 1 / sp_act。金融除く）",
    "core_share_p": "推定利益の重み p_k ∝ w_k · max(π_k, 0) の最大値（利益の集中度）",
    "nc_contrib_p": "nc_contrib と同じ式で、主力を前年度の推定利益が最大のノードにしたもの",
    "core_margin_rel_p": "excess_profit / w_c（c は当年度の推定利益が最大のノード、その売上構成比 ≥ 0.2）",
    "pc_ret_v": "pc_ret を推定価値の重み v_k ∝ w_k · (P/S 中央値)_k で作ったもの",
    "pc_gap_v": "pc_ret_v − 自社の当月リターン",
}


# --------------------------------------------------------------------------- 変換
def dump_parquet(raw_dir: Path) -> None:
    """pandas 3 で保存された pickle を parquet にまとめ直す（pandas 3 の一時環境で 1 回だけ実行）。

    ``hier/sectors/YYYYMM.pickle`` と ``hier/reports/YYYYMM.pickle`` を月の列 ``yyyymm`` 付きで縦に
    つなぎ、``sector_definition.pickle`` と ``id_maps.pickle`` と合わせて ``{raw_dir}/parquet/`` に書く。
    文字列列は ``object`` に戻し、日付は ``datetime64[ns]`` にそろえる（pandas 2 で読めるように）。

    Args:
        raw_dir (Path): ``hier/`` と ``id_maps.pickle`` を置いたディレクトリ。

    Returns:
        None: ``{raw_dir}/parquet/{sectors,reports,sector_definition,id_map}.parquet`` を書く。

    Examples:
        >>> dump_parquet(Path("data/factset_hier"))  # doctest: +SKIP
    """
    out = raw_dir / "parquet"
    out.mkdir(parents=True, exist_ok=True)

    def _plain(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in df.columns:
            if str(df[c].dtype) in ("str", "string"):
                df[c] = df[c].astype(object)
            elif str(df[c].dtype).startswith("datetime64"):
                df[c] = df[c].astype("datetime64[ns]")
            elif df[c].dtype == object and c.endswith("date"):
                df[c] = pd.to_datetime(df[c], errors="coerce")
        return df

    for kind in ("sectors", "reports"):
        parts = []
        for f in sorted((raw_dir / "hier" / kind).glob("*.pickle")):
            df = pd.read_pickle(f)
            if len(df):
                parts.append(df.assign(yyyymm=int(f.stem)))
        all_ = _plain(pd.concat(parts, ignore_index=True))
        all_.to_parquet(out / f"{kind}.parquet", index=False)
        logger.info("%s: %d rows", kind, len(all_))
    sd = _plain(pd.read_pickle(raw_dir / "hier" / "sector_definition.pickle"))
    sd.to_parquet(out / "sector_definition.parquet", index=False)
    idm = _plain(pd.read_pickle(raw_dir / "id_maps.pickle"))
    idm["yyyymm"] = idm["yyyymm"].astype(int)
    idm.to_parquet(out / "id_map.parquet", index=False)
    logger.info("sector_definition: %d rows, id_map: %d rows", len(sd), len(idm))


# --------------------------------------------------------------------------- 読み込み
def load_raw(
    raw_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``{raw_dir}/parquet/`` の 4 表を読む。

    Args:
        raw_dir (Path): ``data/factset_hier``。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]: ``sectors``、``reports``、
        ``sector_definition``、``id_map``。

    Examples:
        >>> sec, rep, sd, idm = load_raw(Path("data/factset_hier"))  # doctest: +SKIP
    """
    p = raw_dir / "parquet"
    sec = pd.read_parquet(
        p / "sectors.parquet",
        columns=["report_id", "sector_id", "sector_level", "segment_pct", "yyyymm"],
    )
    rep = pd.read_parquet(
        p / "reports.parquet",
        columns=[
            "factset_entity_id",
            "report_id",
            "period_end_date",
            "y0_total_rev",
            "y1_total_rev",
            "yyyymm",
        ],
    )
    sd = pd.read_parquet(p / "sector_definition.parquet")
    idm = pd.read_parquet(p / "id_map.parquet", columns=["bid", "fsym_id_e", "yyyymm"])
    return sec, rep, sd, idm


def ancestor_table(sd: pd.DataFrame, levels: Iterable[int]) -> pd.DataFrame:
    """各ノードの階層 L の祖先を引く表を作る（L より浅いノードは自分自身）。

    親子関係と深さは ``sector_definition`` の最新の定義（``start_date`` が最後の行）を使う。

    Args:
        sd (pd.DataFrame): ``sector_definition``（``sector_id``、``parent_sector_id``、``depth``、``start_date``）。
        levels (Iterable[int]): 欲しい階層。

    Returns:
        pd.DataFrame: index = ``sector_id``、列 ``depth`` と ``L{n}``（階層 n の祖先、浅ければ自分）。

    Examples:
        >>> sd = pd.DataFrame({"sector_id": ["a", "b", "c"], "parent_sector_id": [None, "a", "b"],
        ...                    "depth": [1, 2, 3], "start_date": pd.Timestamp("2020-01-01")})
        >>> ancestor_table(sd, [1, 2, 3]).loc["c"].tolist()
        [3, 'a', 'b', 'c']
        >>> ancestor_table(sd, [3]).loc["a", "L3"]
        'a'
    """
    # groupby().last() は列ごとに最後の非欠損値を返し、最上位になったノードに古い親が残るので行単位で取る
    latest = sd.sort_values("start_date").drop_duplicates("sector_id", keep="last")
    latest = latest.set_index("sector_id")
    parent = latest["parent_sector_id"].to_dict()
    depth = latest["depth"].to_dict()
    levels = sorted(set(levels))
    rows = {}
    for sid in latest.index:
        chain = {}
        cur, guard = sid, 0
        while cur is not None and cur in depth and guard < 20:
            chain[depth[cur]] = cur
            nxt = parent.get(cur)
            cur = nxt if isinstance(nxt, str) and nxt else None
            guard += 1
        rows[sid] = [depth[sid]] + [
            chain.get(L, sid) if depth[sid] >= L else sid for L in levels
        ]
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=["depth"] + [f"L{L}" for L in levels]
    )


def leaf_rows(sec: pd.DataFrame, anc: pd.DataFrame) -> pd.DataFrame:
    """スナップショット × レポートごとに末端（同じレポート内で子を持たないノード）の行だけを残す。

    Args:
        sec (pd.DataFrame): ``sectors``（``report_id``、``sector_id``、``segment_pct``、``yyyymm``）。
        anc (pd.DataFrame): :func:`ancestor_table` の出力（親を引くため ``L{d-1}`` ではなく深さで判定）。

    Returns:
        pd.DataFrame: 末端の行（列は ``sec`` と同じ）。

    Examples:
        >>> sd = pd.DataFrame({"sector_id": ["a", "b", "c"], "parent_sector_id": [None, "a", "a"],
        ...                    "depth": [1, 2, 2], "start_date": pd.Timestamp("2020-01-01")})
        >>> anc = ancestor_table(sd, [1, 2])
        >>> sec = pd.DataFrame({"report_id": 1, "sector_id": ["a", "b", "c"], "segment_pct": [100, 60, 40],
        ...                     "yyyymm": 202001})
        >>> leaf_rows(sec, anc).sector_id.tolist()
        ['b', 'c']
    """
    depth = sec["sector_id"].map(anc["depth"])
    # 親 = 1 つ浅い階層の祖先（anc の L 列から深さ − 1 の列を引く）
    parent = pd.Series(None, index=sec.index, dtype=object)
    for col in [c for c in anc.columns if c.startswith("L")]:
        L = int(col[1:])
        m = depth == L + 1
        if m.any():
            parent[m] = sec.loc[m, "sector_id"].map(anc[col])
    keys = pd.DataFrame(
        {"report_id": sec["report_id"], "yyyymm": sec["yyyymm"], "sector_id": parent}
    ).dropna()
    keys = keys.drop_duplicates().assign(_has_child=True)
    out = sec.merge(keys, on=["report_id", "yyyymm", "sector_id"], how="left")
    return out[out["_has_child"].isna()].drop(columns="_has_child")


def composition(leaves: pd.DataFrame, anc: pd.DataFrame, level: int) -> pd.DataFrame:
    """末端の売上比率を階層 ``level`` のノードに集計し、構成比 w（合計 1）にする。

    負の末端（連結消去）は除き、正の末端の合計で割る。末端の合計が :data:`LEAF_SUM_RANGE` の外の
    レポートは落とす。

    Args:
        leaves (pd.DataFrame): :func:`leaf_rows` の出力。
        anc (pd.DataFrame): :func:`ancestor_table` の出力（``L{level}`` 列が要る）。
        level (int): 集計する階層。

    Returns:
        pd.DataFrame: 列 ``report_id``、``yyyymm``、``node``、``w``。

    Examples:
        >>> sd = pd.DataFrame({"sector_id": ["a", "b", "c"], "parent_sector_id": [None, "a", "a"],
        ...                    "depth": [1, 2, 2], "start_date": pd.Timestamp("2020-01-01")})
        >>> anc = ancestor_table(sd, [1, 2])
        >>> lv = pd.DataFrame({"report_id": 1, "sector_id": ["b", "c"], "segment_pct": [60.0, 40.0],
        ...                    "yyyymm": 202001})
        >>> composition(lv, anc, 1).w.tolist(), composition(lv, anc, 2).w.tolist()
        ([1.0], [0.6, 0.4])
    """
    total = leaves.groupby(["report_id", "yyyymm"])["segment_pct"].sum()
    ok = total[(total >= LEAF_SUM_RANGE[0]) & (total <= LEAF_SUM_RANGE[1])].index
    lv = leaves[leaves["segment_pct"] > 0]
    lv = (
        lv.set_index(["report_id", "yyyymm"])
        .loc[lambda d: d.index.isin(ok)]
        .reset_index()
    )
    node = lv["sector_id"].map(anc[f"L{level}"]).fillna(lv["sector_id"])
    g = (
        lv.assign(node=node)
        .groupby(["report_id", "yyyymm", "node"])["segment_pct"]
        .sum()
    )
    w = g / g.groupby(level=[0, 1]).transform("sum")
    return w.rename("w").reset_index()


def report_panel(rep: pd.DataFrame) -> pd.DataFrame:
    """スナップショット × 企業ごとに、当年度レポートと前年度・前々年度レポート（その時点で最後に見えた版）を引く。

    前年度レポートは、同じ企業で会計期末がちょうど 1 年前のレポートのうち、スナップショット以前で最後に
    現れたもの（レポート ID と、その現れた月 ``yyyymm``）。

    Args:
        rep (pd.DataFrame): ``reports``。

    Returns:
        pd.DataFrame: 列 ``yyyymm``、``entity``、``report_id``、``period_end``、``y0``、``y1``、
        ``prev_id``、``prev_ym``、``prev2_id``、``prev2_ym``。

    Examples:
        >>> rep = pd.DataFrame({"factset_entity_id": "E", "report_id": [1, 2],
        ...     "period_end_date": pd.to_datetime(["2019-03-31", "2020-03-31"]),
        ...     "y0_total_rev": [100.0, 110.0], "y1_total_rev": [90.0, 100.0], "yyyymm": [201910, 202010]})
        >>> p = report_panel(rep)
        >>> row = p[p.yyyymm == 202010].iloc[0]
        >>> int(row.report_id), int(row.prev_id), int(row.prev_ym)
        (2, 1, 201910)
    """
    p = rep.rename(
        columns={
            "factset_entity_id": "entity",
            "period_end_date": "period_end",
            "y0_total_rev": "y0",
            "y1_total_rev": "y1",
        }
    )[["yyyymm", "entity", "report_id", "period_end", "y0", "y1"]].copy()
    p["period_end"] = pd.to_datetime(p["period_end"])
    seen = p[["entity", "period_end", "report_id", "yyyymm"]]
    out = p.sort_values("yyyymm")
    for lag, tag in ((1, "prev"), (2, "prev2")):
        key = out["period_end"] - pd.DateOffset(years=lag)
        q = out.assign(_pe=key)[["yyyymm", "entity", "_pe"]].reset_index()
        cand = seen.rename(
            columns={
                "period_end": "_pe",
                "report_id": f"{tag}_id",
                "yyyymm": f"{tag}_ym",
            }
        )
        m = q.merge(cand, on=["entity", "_pe"], how="inner")
        m = (
            m[m[f"{tag}_ym"] <= m["yyyymm"]]
            .sort_values(f"{tag}_ym")
            .groupby("index")
            .last()
        )
        out[f"{tag}_id"] = m[f"{tag}_id"].reindex(out.index)
        out[f"{tag}_ym"] = m[f"{tag}_ym"].reindex(out.index)
    return out.sort_values(["yyyymm", "entity"]).reset_index(drop=True)


# --------------------------------------------------------------------------- 企業レベル（全インド企業）
def _wide(
    comp: pd.DataFrame, keys: pd.DataFrame, id_col: str, ym_col: str
) -> pd.DataFrame:
    """``keys`` の各行（スナップショット × 企業）に、指定レポート版の構成比を長い形で付ける。"""
    k = keys[["yyyymm", "entity", id_col, ym_col]].dropna()
    k = k.rename(columns={"yyyymm": "t"}).astype({id_col: "int64", ym_col: "int64"})
    m = k.merge(
        comp, left_on=[id_col, ym_col], right_on=["report_id", "yyyymm"], how="inner"
    )
    return m[["t", "entity", "node", "w"]].rename(columns={"t": "yyyymm"})


def entity_scores(
    panel: pd.DataFrame,
    comp_core: pd.DataFrame,
    comp_ind: pd.DataFrame,
    anc: pd.DataFrame,
) -> pd.DataFrame:
    """全インド企業について、構成・成長系のスコアを計算する（スナップショット × 企業）。

    Args:
        panel (pd.DataFrame): :func:`report_panel` の出力。
        comp_core (pd.DataFrame): :func:`composition` の出力（階層 :data:`LEVEL_CORE`）。
        comp_ind (pd.DataFrame): :func:`composition` の出力（階層 :data:`LEVEL_IND`）。
        anc (pd.DataFrame): :func:`ancestor_table` の出力（業種成長の祖先への遡りに使う）。

    Returns:
        pd.DataFrame: index = (``yyyymm``, ``entity``)、列は ``core_share``、``seg_hhi``、``nc_contrib``、
        ``new_share``、``focus_chg``、``mix_tailwind``、``mix_shift``、``excess_growth``、``core_node``、
        ``growth``、``reclass``。

    Examples:
        >>> # 小さな例は tests/test_build_segment.py を参照
    """
    base = panel.copy()
    age = (
        (
            pd.to_datetime(base["yyyymm"].astype(str), format="%Y%m")
            + pd.offsets.MonthEnd(0)
        )
        - base["period_end"]
    ).dt.days / 30.4
    base = base[age <= MAX_AGE_MONTHS]
    valid = (base["y0"] > 0) & (base["y1"] > 0)
    g_raw = np.where(valid, base["y0"] / base["y1"] - 1, np.nan)
    in_range = (g_raw >= GROWTH_RANGE[0]) & (g_raw <= GROWTH_RANGE[1])
    base["growth"] = np.where(in_range, g_raw, np.nan)
    base = base.set_index(["yyyymm", "entity"])
    base = base[~base.index.duplicated(keep="last")]
    b = base.reset_index()
    b["cur_ym"] = b["yyyymm"]

    cur = _wide(comp_core, b, "report_id", "cur_ym").set_index(
        ["yyyymm", "entity", "node"]
    )["w"]
    prev = _wide(comp_core, b, "prev_id", "prev_ym").set_index(
        ["yyyymm", "entity", "node"]
    )["w"]
    prev2 = _wide(comp_core, b, "prev2_id", "prev2_ym").set_index(
        ["yyyymm", "entity", "node"]
    )["w"]
    ek = ["yyyymm", "entity"]

    out = pd.DataFrame(index=base.index)
    out["growth"] = base["growth"]
    out["core_share"] = cur.groupby(level=ek).max()
    out["seg_hhi"] = (cur**2).groupby(level=ek).sum()
    hhi_prev = (prev**2).groupby(level=ek).sum()
    has_prev = hhi_prev.reindex(out.index).notna()

    # 主力: 前年度の最大ノード（無ければ当年度）
    core_prev = prev.groupby(level=ek).idxmax().map(lambda x: x[2])
    core_cur = cur.groupby(level=ek).idxmax().map(lambda x: x[2])
    out["core_node"] = core_prev.reindex(out.index).fillna(core_cur.reindex(out.index))

    both = pd.concat({"cur": cur, "prev": prev}, axis=1).fillna(0.0)
    both = both[both.index.droplevel("node").isin(out.index[has_prev.to_numpy()])]
    tv = 0.5 * (both["cur"] - both["prev"]).abs().groupby(level=ek).sum()
    out["reclass"] = (tv.reindex(out.index) > RECLASS_TV) & (
        out["growth"].abs() < RECLASS_G
    )

    cn = both.reset_index().merge(
        out["core_node"].rename("node").reset_index(), on=ek + ["node"], how="inner"
    )
    wc = (
        cn.set_index(ek)[["cur", "prev"]]
        .reindex(out.index[has_prev.to_numpy()])
        .fillna(0.0)
    )
    out["nc_contrib"] = (1 - wc["cur"]) * (1 + out["growth"]) - (1 - wc["prev"])

    nodes_prev = pd.concat([prev, prev2]).groupby(level=[0, 1, 2]).max()
    new = cur[~cur.index.isin(nodes_prev.index)]
    out["new_share"] = (
        new.groupby(level=ek).sum().reindex(out.index).fillna(0.0).where(has_prev)
    )
    out["focus_chg"] = out["seg_hhi"] - hhi_prev.reindex(out.index)

    # 業種成長（L4、不足時は祖先）。R_cur = w_f · y0、R_prev = w_f−1 · y1（同じレポートの換算）
    ci = _wide(comp_ind, b, "report_id", "cur_ym").set_index(
        ["yyyymm", "entity", "node"]
    )["w"]
    pi = _wide(comp_ind, b, "prev_id", "prev_ym").set_index(
        ["yyyymm", "entity", "node"]
    )["w"]
    ind = pd.concat({"wc": ci, "wp": pi}, axis=1).fillna(0.0).reset_index()
    ind = ind.merge(base[["y0", "y1", "growth"]].reset_index(), on=ek, how="left")
    ind = ind.merge(
        out[["reclass"]].reset_index().assign(has_prev=has_prev.to_numpy()),
        on=ek,
        how="left",
    )
    usable = ind["growth"].notna() & ind["has_prev"] & ~ind["reclass"].astype(bool)
    ind["rc"] = np.where(usable, ind["wc"] * ind["y0"], 0.0)
    ind["rp"] = np.where(usable, ind["wp"] * ind["y1"], 0.0)
    ind["n"] = (usable & ((ind["wc"] > 0) | (ind["wp"] > 0))).astype(int)

    g = pd.Series(np.nan, index=ind.index)
    for L in [LEVEL_IND] + list(range(LEVEL_IND - 1, 0, -1)):
        anc_node = ind["node"].map(anc[f"L{L}"]).fillna(ind["node"])
        tmp = ind.assign(a=anc_node)
        # 自社分 = 同じ祖先に属する自社の L4 ノードの合計、全体 = その月・その祖先の全企業の合計
        own = tmp.groupby(ek + ["a"])[["rc", "rp", "n"]].transform("sum")
        tot = tmp.groupby(["yyyymm", "a"])[["rc", "rp"]].transform("sum")
        # 企業数は (企業, 祖先) 単位で数え、自社を除く
        firms = (
            tmp[tmp["n"] > 0]
            .drop_duplicates(["yyyymm", "entity", "a"])
            .groupby(["yyyymm", "a"])
            .size()
            .rename("nf")
        )
        n_firms = (
            tmp[["yyyymm", "a"]]
            .merge(firms.reset_index(), on=["yyyymm", "a"], how="left")["nf"]
            .fillna(0)
            .to_numpy()
        )
        n_other = n_firms - (own["n"] > 0).to_numpy()
        den = tot["rp"] - own["rp"]
        val = (tot["rc"] - own["rc"]) / den.where(den > 0) - 1
        ok = (n_other >= MIN_FIRMS_GROWTH) & val.notna()
        g = g.where(g.notna(), val.where(ok))
    ind["g"] = g.clip(*G_CLIP)

    gi = ind.set_index(ek)
    tail = (gi["wc"] * gi["g"]).groupby(level=ek).sum(min_count=1)
    cover = (gi["wc"] * gi["g"].notna()).groupby(level=ek).sum()
    out["mix_tailwind"] = (tail / cover.where(cover >= MIN_PEER_COVER)).reindex(
        out.index
    )
    shift = ((gi["wc"] - gi["wp"]) * gi["g"]).groupby(level=ek).sum(min_count=1)
    out["mix_shift"] = shift.reindex(out.index).where(has_prev)
    expg = (gi["wp"] * gi["g"]).groupby(level=ek).sum(min_count=1)
    cover_p = (gi["wp"] * gi["g"].notna()).groupby(level=ek).sum()
    expg = expg / cover_p.where(cover_p >= MIN_PEER_COVER)
    out["excess_growth"] = (out["growth"] - expg.reindex(out.index)).where(has_prev)

    for c in ("nc_contrib", "new_share", "focus_chg", "mix_shift", "excess_growth"):
        out[c] = out[c].where(~out["reclass"].astype(bool))
    return out


# --------------------------------------------------------------------------- ユニバース内（業種基準値）
def _peer_values(
    w: pd.DataFrame,
    pure_node: pd.Series,
    value: pd.Series,
    anc: pd.DataFrame,
    how: str = "median",
    exclude_self: bool = False,
) -> pd.DataFrame:
    """1 か月分: 各銘柄の各ノードに、単一事業企業から取った業種基準値を付ける（L3、不足時 L2）。

    Args:
        w (pd.DataFrame): 列 ``bid``、``node``（L3）、``w``。
        pure_node (pd.Series): bid → 単一事業企業の L3 ノード（単一事業でない銘柄は含めない）。
        value (pd.Series): bid → 値（基準値の元。欠損は除く）。
        anc (pd.DataFrame): :func:`ancestor_table` の出力。
        how (str): ``"median"`` か ``"mean"``。
        exclude_self (bool): 自社を除いた値にするか（``mean`` のときだけ対応）。

    Returns:
        pd.DataFrame: ``w`` に列 ``ref``（基準値、無ければ NaN）を足したもの。
    """
    peers = (
        pd.DataFrame({"node": pure_node}).join(value.rename("v"), how="inner").dropna()
    )
    peers["node2"] = (
        peers["node"].map(anc[f"L{LEVEL_PEER_FALLBACK}"]).fillna(peers["node"])
    )
    out = w.copy()
    out["node2"] = out["node"].map(anc[f"L{LEVEL_PEER_FALLBACK}"]).fillna(out["node"])
    ref = pd.Series(np.nan, index=out.index)
    for col in ("node", "node2"):
        grp = peers.groupby(col)["v"]
        n = grp.size()
        if how == "median":
            stat = grp.median()
            r = out[col].map(stat).where(out[col].map(n).fillna(0) >= MIN_PEERS)
        else:
            s, n_ = grp.sum(), n
            tot_s = out[col].map(s)
            tot_n = out[col].map(n_).fillna(0)
            if exclude_self:
                own = (
                    out["bid"]
                    .map(peers["v"])
                    .where(out["bid"].map(peers[col]) == out[col])
                )
                tot_s = tot_s - own.fillna(0)
                tot_n = tot_n - own.notna().astype(int)
            r = (tot_s / tot_n).where(tot_n >= MIN_PEERS)
        ref = ref.where(ref.notna(), r)
    out["ref"] = ref
    return out


def _weighted(df: pd.DataFrame) -> pd.Series:
    """bid ごとに Σ w · ref を、基準値のあるノードの構成比で割って返す（構成比の合計が下限未満は NaN）。"""
    num = (df["w"] * df["ref"]).groupby(df["bid"]).sum(min_count=1)
    cov = (df["w"] * df["ref"].notna()).groupby(df["bid"]).sum()
    return num / cov.where(cov >= MIN_PEER_COVER)


def reweight(w: pd.DataFrame, factor: pd.Series) -> pd.DataFrame:
    """売上構成比 w に換算比率を掛けて、企業ごとに合計 1 の重みに直す。

    換算比率の無いノードは落とす。換算比率のあるノードの売上構成比の合計が :data:`MIN_PEER_COVER` 未満の企業と、
    掛けた値の合計が 0 以下の企業は除く。

    Args:
        w (pd.DataFrame): 列 ``bid``、``node``、``w``（売上構成比）。
        factor (pd.Series): ``w`` の各行の換算比率（``w`` と同じ順序・長さ。欠損可）。

    Returns:
        pd.DataFrame: 列 ``bid``、``node``、``w``（新しい重み）。

    Examples:
        >>> w = pd.DataFrame({"bid": ["X", "X"], "node": ["a", "b"], "w": [0.8, 0.2]})
        >>> reweight(w, pd.Series([0.05, 0.40])).w.round(3).tolist()
        [0.333, 0.667]
        >>> reweight(w, pd.Series([np.nan, 0.40])).empty
        True
    """
    df = w.assign(f=np.asarray(factor, dtype=float))
    cover = (df["w"] * df["f"].notna()).groupby(df["bid"]).sum()
    df = df[df["f"].notna()].copy()
    df["x"] = df["w"] * df["f"]
    tot = df.groupby("bid")["x"].transform("sum")
    df["w"] = df["x"] / tot.where(tot > 0)
    ok = cover.index[cover >= MIN_PEER_COVER]
    return df.loc[
        df["bid"].isin(ok) & df["w"].notna(), ["bid", "node", "w"]
    ].reset_index(drop=True)


def _argmax_node(w: pd.DataFrame) -> pd.Series:
    """bid ごとに重みが最大のノード。"""
    return w.sort_values("w").groupby("bid")["node"].last()


def _share_of(w: pd.DataFrame, node: pd.Series) -> pd.Series:
    """bid ごとに、指定ノードの重み（無ければ 0）。"""
    key = w.set_index(["bid", "node"])["w"]
    idx = pd.MultiIndex.from_arrays([node.index, node.to_numpy()])
    return pd.Series(key.reindex(idx).fillna(0.0).to_numpy(), index=node.index)


def universe_scores(
    ent: pd.DataFrame,
    comp_core: pd.DataFrame,
    panel: pd.DataFrame,
    idm: pd.DataFrame,
    universe: pd.DataFrame,
    ois: pd.DataFrame,
    sp: pd.DataFrame,
    gics: pd.DataFrame,
    rtn: pd.DataFrame,
    anc: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """ユニバース内の単一事業企業を基準にしたスコアと、企業レベルのスコアを BID に載せる。

    Args:
        ent (pd.DataFrame): :func:`entity_scores` の出力。
        comp_core (pd.DataFrame): :func:`composition` の出力（階層 :data:`LEVEL_CORE`）。
        panel (pd.DataFrame): :func:`report_panel` の出力。
        idm (pd.DataFrame): ``id_map``（``bid``、``fsym_id_e``、``yyyymm``）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト。
        ois (pd.DataFrame): 月末 × 銘柄の ``core/ois_act``。
        sp (pd.DataFrame): 月末 × 銘柄の ``core/sp_act``。
        gics (pd.DataFrame): 月末 × 銘柄の GICS コード（8 桁）。
        rtn (pd.DataFrame): 月末 × 銘柄の当月リターン（小数）。
        anc (pd.DataFrame): :func:`ancestor_table` の出力。

    Returns:
        dict[str, pd.DataFrame]: スコア名 → 月末 × 銘柄（ユニバース外は NaN）。
    """
    res: dict[str, dict[pd.Timestamp, pd.Series]] = {n: {} for n in NAMES}
    cur_ids = panel.set_index(["yyyymm", "entity"])[["report_id", "prev_id", "prev_ym"]]
    cur_ids = cur_ids[~cur_ids.index.duplicated(keep="last")]
    diff_core: list[float] = []
    comp_idx = comp_core.set_index(["report_id", "yyyymm"])
    ent_cols = [c for c in NAMES if c in ent.columns]
    for date in universe.index:
        ym = to_int(date)
        members = universe.loc[date].dropna().index
        m = idm[(idm["yyyymm"] == ym) & idm["bid"].isin(members)].set_index("bid")[
            "fsym_id_e"
        ]
        if m.empty or ym not in ent.index.get_level_values(0):
            continue
        e = ent.loc[ym]
        e_bid = e.reindex(m.to_numpy()).set_axis(m.index)
        for c in ent_cols:
            res[c][date] = e_bid[c]
        # 当月の構成比（L3）を BID に
        rid = (
            cur_ids.loc[ym]
            .reindex(m.to_numpy())["report_id"]
            .set_axis(m.index)
            .dropna()
        )
        has_comp = e_bid.index[e_bid["core_share"].notna()]
        rid = rid[rid.index.isin(has_comp)]
        if rid.empty:
            continue
        keys = pd.MultiIndex.from_arrays(
            [rid.astype("int64").to_numpy(), np.full(len(rid), ym)]
        )
        sub = comp_idx[comp_idx.index.isin(keys)].reset_index()
        w = sub.merge(
            rid.astype("int64").rename("report_id").reset_index(), on="report_id"
        )[["bid", "node", "w"]]
        top = w.sort_values("w").groupby("bid").last()
        pure = top.loc[top["w"] >= PURE_SHARE, "node"]
        multi = top.index[top["w"] < MULTI_MAX_CORE]
        sec = gics.loc[date].reindex(top.index) // 1_000_000
        nonfin = sec.index[sec != FIN_SECTOR]

        o = ois.loc[date].reindex(top.index)
        wp = _peer_values(
            w[w["bid"].isin(nonfin)], pure[pure.index.isin(nonfin)], o[nonfin], anc
        )
        mix = _weighted(wp)
        res["mix_profit"][date] = mix
        exc = o.reindex(mix.index) - mix
        res["excess_profit"][date] = exc
        wc = top["w"].reindex(exc.index)
        res["core_margin_rel"][date] = (exc / wc).where(wc >= CORE_MIN_SHARE)

        r = (
            rtn.loc[date].reindex(top.index)
            if date in rtn.index
            else pd.Series(dtype=float)
        )
        if len(r) and r.notna().any():
            wr = _peer_values(w, pure, r, anc, how="mean", exclude_self=True)
            pc = _weighted(wr).reindex(multi)
            res["pc_ret"][date] = pc
            res["pc_gap"][date] = pc - r.reindex(pc.index)

        s = sp.loc[date].reindex(top.index)
        ps = (1 / s.where(s > 0))[nonfin]
        wv = _peer_values(
            w[w["bid"].isin(nonfin)], pure[pure.index.isin(nonfin)], ps, anc
        )
        imp = _weighted(wv)
        res["sotp_gap"][date] = np.log(imp / ps.reindex(imp.index))

        # 推定利益・推定価値の重み（換算比率は非金融の単一事業企業から。対象は全銘柄）
        pure_nf = pure[pure.index.isin(nonfin)]
        pi_rows = _peer_values(w, pure_nf, o[nonfin], anc)["ref"]
        ps_rows = _peer_values(w, pure_nf, ps, anc)["ref"]
        pw = reweight(w, pi_rows.clip(lower=0))
        vw = reweight(w, ps_rows)

        res["core_share_p"][date] = pw.groupby("bid")["w"].max()
        core_p = _argmax_node(pw)
        core_r = _argmax_node(w)
        both_ = core_p.index.intersection(multi)
        if len(both_):
            diff_core.append(float((core_p[both_] != core_r[both_]).mean()))
        wc_p = _share_of(w, core_p)
        exc_p = exc.reindex(wc_p.index)
        res["core_margin_rel_p"][date] = (exc_p / wc_p).where(wc_p >= CORE_MIN_SHARE_P)

        # nc_contrib_p: 主力 = 前年度の推定利益が最大のノード（前年度の構成比 × 当月の換算比率）
        prev = (
            cur_ids.loc[ym]
            .reindex(m.to_numpy())[["prev_id", "prev_ym"]]
            .set_axis(m.index)
        )
        prev = prev.reindex(rid.index).dropna()
        if len(prev):
            pk = pd.MultiIndex.from_arrays(
                [
                    prev["prev_id"].astype("int64").to_numpy(),
                    prev["prev_ym"].astype("int64").to_numpy(),
                ]
            )
            psub = comp_idx[comp_idx.index.isin(pk)].reset_index()
            pmap = prev.assign(bid=prev.index).astype(
                {"prev_id": "int64", "prev_ym": "int64"}
            )
            w_prev = psub.merge(
                pmap, left_on=["report_id", "yyyymm"], right_on=["prev_id", "prev_ym"]
            )[["bid", "node", "w"]]
            pi_prev = _peer_values(w_prev, pure_nf, o[nonfin], anc)["ref"]
            core_pp = _argmax_node(reweight(w_prev, pi_prev.clip(lower=0)))
            ok = e_bid["nc_contrib"].reindex(core_pp.index).notna()
            core_pp = core_pp[ok.to_numpy()]
            g = e_bid["growth"].reindex(core_pp.index)
            res["nc_contrib_p"][date] = (1 - _share_of(w, core_pp)) * (1 + g) - (
                1 - _share_of(w_prev, core_pp)
            )

        if len(r) and r.notna().any():
            r_rows = _peer_values(w, pure, r, anc, how="mean", exclude_self=True)
            rv = vw.merge(
                r_rows[["bid", "node", "ref"]], on=["bid", "node"], how="left"
            )
            num = (rv["w"] * rv["ref"]).groupby(rv["bid"]).sum(min_count=1)
            cov = (rv["w"] * rv["ref"].notna()).groupby(rv["bid"]).sum()
            pc_v = (num / cov.where(cov >= MIN_PEER_COVER)).reindex(multi)
            res["pc_ret_v"][date] = pc_v
            res["pc_gap_v"][date] = pc_v - r.reindex(pc_v.index)
    if diff_core:
        logger.info(
            "複数事業の企業のうち、推定利益の主力が売上の主力と違う割合（月平均）: %.3f",
            float(np.mean(diff_core)),
        )
    out = {}
    for n, d in res.items():
        p = pd.DataFrame(d).T.reindex(index=universe.index, columns=universe.columns)
        out[n] = p.astype(float).where(universe.notna())
    return out


# --------------------------------------------------------------------------- 書き出し
def write_scores(
    scores: Mapping[str, pd.DataFrame], universe: pd.DataFrame, dest_root: Path
) -> None:
    """``{dest_root}/{name}/YYYYMM.dat`` に書き出し、README を作る。

    Args:
        scores (Mapping[str, pd.DataFrame]): スコア名 → 月末 × 銘柄（ユニバース外は NaN）。
        universe (pd.DataFrame): 月末 × 銘柄のユニバースウェイト。
        dest_root (Path): ``alpha/segment`` ディレクトリ。

    Returns:
        None

    Examples:
        >>> write_scores(scores, univ, Path("input/msci_india_imi/alpha/segment"))  # doctest: +SKIP
    """
    lines = []
    for name in NAMES:
        p = scores[name]
        n, first, last, cov = 0, None, None, []
        for date, row in p.iterrows():
            v = row.dropna()
            if v.empty:
                continue
            write_score_file(dest_root / name / f"{to_int(date)}.dat", name, v)
            n += 1
            first = first or to_int(date)
            last = to_int(date)
            cov.append(len(v) / universe.loc[date].notna().sum())
        logger.info(
            "%s: %d ファイル（%s〜%s）、カバレッジ平均 %.3f",
            name,
            n,
            first,
            last,
            np.mean(cov),
        )
        lines.append(
            f"| `{name}` | {DESCRIPTIONS[name]} | {first}〜{last} | {np.mean(cov):.3f} |"
        )
    (dest_root / "README.md").write_text(
        "# 事業セグメント（segment）\n\n"
        "`scripts/build_segment.py` で FactSet の hierarchy データ（`data/factset_hier/`、年次の事業セグメント別売上、"
        "月末スナップショット）から生成。BID との対応は同梱の `id_maps.pickle`（月ごとの BID → FactSet entity）。"
        "定義の詳細とデータの性質はスクリプトの docstring を参照。\n\n"
        f"- 構成比は末端の売上比率を L{LEVEL_CORE}（業種成長は L{LEVEL_IND}）に集計。主力 c は前年度の最大ノード、"
        "G は同じレポート内の y0 / y1 − 1（為替の換算差を避ける）。\n"
        f"- 業種の基準値はユニバース内の単一事業企業（最大ノード ≥ {PURE_SHARE}）の中央値（リターンは自社除く平均）。"
        f"L{LEVEL_PEER} で {MIN_PEERS} 社未満なら L{LEVEL_PEER_FALLBACK}。業種成長は全インド企業から取り、"
        f"L{LEVEL_IND} で {MIN_FIRMS_GROWTH} 社未満なら祖先。\n"
        f"- 期末から {MAX_AGE_MONTHS} か月を超えたレポートは使わない。分類の組み替えの疑い（½Σ|Δw| > {RECLASS_TV} かつ "
        f"|G| < {RECLASS_G}）は前年度比較のスコアを欠損に。\n"
        "- z 化しない素の値。各月ユニバースの構成銘柄に絞る。\n\n"
        "| スコア | 定義 | 期間 | カバレッジ |\n| --- | --- | --- | --- |\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )


def build_all(
    raw_dir: Path, input_root: Path
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """生データから全スコアを作る。

    Args:
        raw_dir (Path): ``data/factset_hier``。
        input_root (Path): ``input/msci_india_imi``。

    Returns:
        tuple[dict[str, pd.DataFrame], pd.DataFrame]: スコア名 → 月末 × 銘柄、とユニバース。

    Examples:
        >>> scores, univ = build_all(Path("data/factset_hier"), Path("input/msci_india_imi"))  # doctest: +SKIP
    """
    sec, rep, sd, idm = load_raw(raw_dir)
    first_ym = int(rep["yyyymm"].min())
    anc = ancestor_table(sd, range(1, 12))
    leaves = leaf_rows(sec, anc)
    comp_core = composition(leaves, anc, LEVEL_CORE)
    comp_ind = composition(leaves, anc, LEVEL_IND)
    panel = report_panel(rep)
    logger.info(
        "leaves %d, comp L%d %d, comp L%d %d",
        len(leaves),
        LEVEL_CORE,
        len(comp_core),
        LEVEL_IND,
        len(comp_ind),
    )
    ent = entity_scores(panel, comp_core, comp_ind, anc)
    logger.info("entity scores %d", len(ent))
    store = InputStore(input_root)
    end = int(rep["yyyymm"].max())
    universe = store.universe(first_ym, end)
    ois = store.alpha("core/ois_act", first_ym, end)
    sp = store.alpha("core/sp_act", first_ym, end)
    gics = store.alpha("attributes/gics", first_ym, end)
    rtn = store.returns("GEMLT", "rtn", first_ym, end)
    scores = universe_scores(
        ent, comp_core, panel, idm, universe, ois, sp, gics, rtn, anc
    )
    return scores, universe


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を読む。

    Args:
        argv (Sequence[str] | None): 引数。``None`` なら ``sys.argv``。

    Returns:
        argparse.Namespace: 解析結果。
    """
    p = argparse.ArgumentParser(
        description="FactSet の hierarchy データ から事業別スコアを作る"
    )
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    p.add_argument(
        "--dump-parquet",
        action="store_true",
        help="pickle を parquet に変換する（pandas 3 の環境で）",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args(argv)
    if args.dump_parquet:
        dump_parquet(args.raw_dir)
        return
    scores, universe = build_all(args.raw_dir, args.input_root)
    write_scores(scores, universe, args.input_root / "alpha" / GROUP)


if __name__ == "__main__":
    main()
