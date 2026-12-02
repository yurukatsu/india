"""従業員口コミセンチメントの企業（rcid / FactSet entity）と BID の対応候補を社名から作る。

``data/sentiment/sentiment_score_all.csv`` は世界 8,712 社の月次センチメントで、国コードも SEDOL も無い。
リポジトリには FactSet entity → SEDOL / BID の対応表も無いため、社名の類似度で候補を挙げる。
この段階は **候補生成だけ** で、最終的な対応は後段の判定（LLM による目視判定）で決める。
したがって適合率より再現率を優先し、BID ごとに上位 ``TOP_K`` 件まで候補を残す。

社名のソースは 2 つ。

- ``data/universe/*.pkl`` の ``name``: Barra 形式の略記（例: ``MULTI_CMDTY_EXCH_INDIA``）。BID で結合。
- ``data/sentiment/ds_names.csv``: Datastream の ``DSQTNAME``（例: ``CONTAINER CORP.OF INDIA``）。
  SEDOL で結合し、``sedol_map`` の月の範囲で BID に対応づける。元の ``data/shareholdings_raw/*.pkl``
  は pandas 3 で保存されていてこの環境では読めないため、:func:`dump_ds_names` を別環境で 1 回だけ実行して作る。

類似度（0〜1）は次の 3 つの加重平均に、インドの会社らしさのボーナスを足したもの。

| 要素 | 重み | 内容 |
| --- | --- | --- |
| トークン F1 | 0.5 | IDF 重み付きのトークン一致（完全一致 1、略語展開後の一致 1、前方一致 0.85）の F1 |
| difflib | 0.25 | 空白を除いた正規化名の ``SequenceMatcher.ratio`` |
| 文字 n-gram | 0.25 | 文字 3〜4-gram の TF-IDF コサイン類似度 |
| インド | +0.05 | センチメント側の社名に ``India`` / ``Indian`` / ``Bharat`` / ``Hindustan`` を含む |

略称（頭字語）の一致（例: ``REC`` と ``Rural Electrification Corp.``）はトークン F1 の代わりに 0.9 として扱う。

出力:

- ``data/sentiment/match_candidates.csv``: 全 BID × 候補（候補が無い BID も 1 行、候補列は空）。
- ``{batch_dir}/batch_XX.csv``: 判定用のバッチ。最高スコアが ``--min-score`` 以上の BID だけを
  ``--batch-size`` BID ずつに分ける。

Examples:
    Datastream 名のダンプ（pandas 3 の一時環境で 1 回だけ）::

        uv run --no-project --with numpy==2.3.4 --with pandas==3.0.0 --with pyarrow==21.0.0 \\
            python -I scripts/sentiment_match_candidates.py --dump-ds-names

    候補を作る::

        uv run python scripts/sentiment_match_candidates.py --batch-dir /path/to/sentiment_batches
"""

from __future__ import annotations

import argparse
import difflib
import logging
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger("sentiment_match_candidates")

DEFAULT_DATA_ROOT = Path("data")
TOP_K = 5
MIN_SCORE = 0.3  # バッチに入れる BID の最高スコアの下限
BATCH_SIZE = 150
N_CHAR_TOP = 40  # 文字 n-gram で取る下見候補の数

W_TOKEN, W_DIFF, W_CHAR, INDIA_BONUS = 0.5, 0.25, 0.25, 0.05
PREFIX_CREDIT = 0.85
ACRONYM_CREDIT = 0.9

#: 法人格などの汎用語（比較から除く）。
STOPWORDS: frozenset[str] = frozenset(
    {
        "ltd",
        "limited",
        "pvt",
        "private",
        "public",
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "cos",
        "plc",
        "llc",
        "llp",
        "the",
        "and",
        "of",
        "nse",
        "new",
        "is",
        "i",
        "sa",
        "ag",
        "nv",
        "bv",
        "gmbh",
        "pte",
        "bhd",
        "tbk",
        "pt",
    }
)

#: Barra / Datastream の略語 → 正式な語。
ABBREVIATIONS: dict[str, str] = {
    "cmdty": "commodity",
    "exch": "exchange",
    "inds": "industries",
    "indl": "industrial",
    "ind": "industries",
    "fin": "finance",
    "finl": "financial",
    "bk": "bank",
    "mfg": "manufacturing",
    "intl": "international",
    "int`l": "international",
    "pharm": "pharmaceuticals",
    "pharms": "pharmaceuticals",
    "pharma": "pharmaceuticals",
    "pptys": "properties",
    "ppty": "property",
    "const": "construction",
    "constr": "construction",
    "engr": "engineering",
    "engg": "engineering",
    "svc": "services",
    "svcs": "services",
    "servs": "services",
    "bldg": "building",
    "hldgs": "holdings",
    "hldg": "holding",
    "sys": "systems",
    "soln": "solutions",
    "solns": "solutions",
    "dev": "development",
    "dvpr": "developers",
    "fert": "fertilizers",
    "ferts": "fertilizers",
    "chems": "chemicals",
    "chem": "chemicals",
    "pwr": "power",
    "commu": "communications",
    "comm": "communications",
    "commn": "communications",
    "tel": "telephone",
    "inv": "investment",
    "invs": "investments",
    "infr": "infrastructure",
    "natl": "national",
    "med": "medical",
    "ener": "energy",
    "entmt": "entertainment",
    "ents": "enterprises",
    "ent": "enterprises",
    "rsch": "research",
    "techn": "technologies",
    "tech": "technologies",
    "proj": "projects",
    "offshr": "offshore",
    "mngrs": "managers",
    "hlthcr": "healthcare",
    "hsg": "housing",
    "guj": "gujarat",
    "vly": "valley",
    "elec": "electric",
    "elecs": "electricals",
    "mkt": "market",
    "mktg": "marketing",
    "mgmt": "management",
    "prods": "products",
    "pdts": "products",
    "labs": "laboratories",
    "lab": "laboratories",
    "hosp": "hospitals",
    "htls": "hotels",
    "auto": "automotive",
    "sec": "securities",
    "secs": "securities",
    "cap": "capital",
    "intern": "international",
    "tex": "textiles",
    "stl": "steel",
    "mtrs": "motors",
    "cem": "cement",
    "eqp": "equipment",
    "equip": "equipment",
    "trans": "transport",
    "transm": "transmission",
    "expl": "exploration",
    "cnvsn": "conversion",
    "leas": "leasing",
    "telesvcs": "teleservices",
    "genl": "general",
    "ins": "insurance",
    "cntrls": "controls",
    "ctrls": "controls",
    "cntls": "controls",
    "cldrns": "childrens",
    "medicr": "medicare",
    "ast": "asset",
    "engy": "energy",
    "mgt": "management",
    "lfy": "lifestyle",
}

#: インドの会社らしさを示す語（センチメント側の社名）。
INDIA_WORDS: frozenset[str] = frozenset({"india", "indian", "bharat", "hindustan"})

#: Datastream 名の末尾の状態注記（``DEAD - DELIST.27/04/23`` など）。
_DS_STATUS = re.compile(r"\s+(DEAD|SUSP|SUSPENDED|DELIST)\b.*$", re.IGNORECASE)


def normalize_tokens(name: str, stopwords: frozenset[str] | None = None) -> list[str]:
    """社名を比較用のトークン列にする（小文字化・記号除去・略語展開・汎用語除去）。

    ``&`` は除き、``L&T`` / ``M&M`` のような短い語は記号を取って 1 語にする。
    Datastream の状態注記（``DEAD - ...``）、Barra 名の ``_``、括弧は区切りとして扱う。

    Args:
        name (str): 元の社名。
        stopwords (frozenset[str] | None): 除く語。``None`` なら :data:`STOPWORDS`。

    Returns:
        list[str]: 正規化したトークン（順序は元のまま、重複あり）。

    Examples:
        >>> normalize_tokens("MULTI_CMDTY_EXCH_INDIA")
        ['multi', 'commodity', 'exchange', 'india']
        >>> normalize_tokens("Multi Commodity Exchange of India Ltd.")
        ['multi', 'commodity', 'exchange', 'india']
        >>> normalize_tokens("CONTAINER CORP.OF INDIA")
        ['container', 'india']
        >>> normalize_tokens("EMCO DEAD - DELIST.27/04/23")
        ['emco']
        >>> normalize_tokens("IL&FS_ENGR_AND_CONSTR_CO")
        ['ilfs', 'engineering', 'construction']
    """
    if not isinstance(name, str):
        return []
    s = _DS_STATUS.sub("", name)
    s = s.lower().replace("int`l", "intl").replace("`", "")
    s = re.sub(r"(?<=\w)&(?=\w)", "", s)  # IL&FS → ilfs, T&D → td
    s = re.sub(r"\b(\w)\.(?=\w\.)", r"\1", s)  # E.I.D. → eid.
    s = re.sub(r"\b(\w)\.(?=\w\b)", r"\1", s)
    raw = re.findall(r"[a-z0-9]+", s)
    stop = STOPWORDS if stopwords is None else stopwords
    out = []
    for t in raw:
        t = ABBREVIATIONS.get(t, t)
        if t in stop:
            continue
        out.append(t)
    return out


#: 頭字語を作るときに除く語（``Corp`` / ``Co`` は残す: ``HDFC``, ``NTPC``）。
ACRONYM_STOPWORDS: frozenset[str] = STOPWORDS - {"corp", "corporation", "co", "company"}


def acronym(name: str) -> str:
    """社名の頭字語を返す（``Corp`` / ``Co`` は残し、``Ltd`` / ``of`` などは除く）。

    Args:
        name (str): 元の社名。

    Returns:
        str: 各トークンの先頭 1 文字をつないだ文字列（2 語未満なら空文字）。

    Examples:
        >>> acronym("Housing Development Finance Corp. Ltd.")
        'hdfc'
        >>> acronym("State Bank of India")
        'sbi'
        >>> acronym("Infosys Ltd.")
        ''
    """
    toks = normalize_tokens(name, ACRONYM_STOPWORDS)
    return "".join(t[0] for t in toks) if len(toks) >= 2 else ""


def acronym_match(a: Sequence[str], b_acronym: str) -> bool:
    """``a`` が 1 語（2〜6 文字）で、もう片側の頭字語 ``b_acronym`` と一致するか。

    Args:
        a (Sequence[str]): 片側のトークン（:func:`normalize_tokens`）。
        b_acronym (str): もう片側の頭字語（:func:`acronym`）。

    Returns:
        bool: 一致すれば ``True``。

    Examples:
        >>> acronym_match(["rec"], acronym("Rural Electrification Corp. Ltd."))
        True
        >>> acronym_match(["rec", "power"], "rec")
        False
    """
    return len(a) == 1 and 2 <= len(a[0]) <= 6 and a[0] == b_acronym


def token_match(a: str, b: str) -> float:
    """2 つのトークンの一致度（完全一致 1、前方一致 :data:`PREFIX_CREDIT`、それ以外 0）。

    前方一致は短い方が 3 文字以上のときだけ認める（Barra 名の切り詰め ``INFRASTRUC`` など）。

    Args:
        a (str): トークン。
        b (str): トークン。

    Returns:
        float: 一致度。

    Examples:
        >>> token_match("infrastruc", "infrastructure")
        0.85
        >>> token_match("in", "india")
        0.0
    """
    if a == b:
        return 1.0
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) >= 3 and long_.startswith(short):
        return PREFIX_CREDIT
    return 0.0


def token_f1(a: Sequence[str], b: Sequence[str], idf: Mapping[str, float]) -> float:
    """IDF 重み付きのトークン一致の F1。

    ``a`` の各トークンについて ``b`` の中で最もよく一致するトークンを探し（貪欲、1 対 1）、
    一致度 × IDF を合計して、両側の IDF 合計に対する比の調和平均を取る。

    Args:
        a (Sequence[str]): 片側のトークン。
        b (Sequence[str]): もう片側のトークン。
        idf (Mapping[str, float]): トークン → IDF（未知のトークンは最大の IDF を使う）。

    Returns:
        float: 0〜1 の F1。

    Examples:
        >>> idf = {"tata": 1.0, "consultancy": 3.0, "services": 1.0}
        >>> round(token_f1(["tata", "consultancy"], ["tata", "consultancy", "services"], idf), 3)
        0.889
    """
    if not a or not b:
        return 0.0
    default = max(idf.values()) if idf else 1.0
    used: set[int] = set()
    matched = 0.0
    for t in dict.fromkeys(a):
        best, best_j = 0.0, -1
        for j, u in enumerate(b):
            if j in used:
                continue
            m = token_match(t, u)
            if m > best:
                best, best_j = m, j
        if best_j >= 0:
            used.add(best_j)
            matched += best * max(idf.get(t, default), idf.get(b[best_j], default))
    wa = sum(idf.get(t, default) for t in dict.fromkeys(a))
    wb = sum(idf.get(t, default) for t in dict.fromkeys(b))
    p, r = min(matched / wb, 1.0), min(matched / wa, 1.0)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def pair_score(
    a: Sequence[str],
    b: Sequence[str],
    idf: Mapping[str, float],
    char_cos: float,
    a_acronym: str = "",
    b_acronym: str = "",
) -> float:
    """BID 側の名前とセンチメント側の名前の類似度（:data:`INDIA_BONUS` は含まない）。

    Args:
        a (Sequence[str]): BID 側のトークン。
        b (Sequence[str]): センチメント側のトークン。
        idf (Mapping[str, float]): トークンの IDF。
        char_cos (float): 文字 n-gram の TF-IDF コサイン類似度。
        a_acronym (str): BID 側の名前の頭字語（:func:`acronym`）。
        b_acronym (str): センチメント側の名前の頭字語。

    Returns:
        float: 0〜1 の類似度。

    Examples:
        >>> idf = {"infosys": 5.0}
        >>> pair_score(["infosys"], ["infosys"], idf, 1.0)
        1.0
    """
    tf = token_f1(a, b, idf)
    if acronym_match(a, b_acronym) or acronym_match(b, a_acronym):
        tf = max(tf, ACRONYM_CREDIT)
    sa, sb = "".join(a), "".join(b)
    dl = difflib.SequenceMatcher(None, sa, sb).ratio() if sa and sb else 0.0
    return W_TOKEN * tf + W_DIFF * dl + W_CHAR * char_cos


def compute_idf(docs: Iterable[Sequence[str]]) -> dict[str, float]:
    """トークンの IDF（:math:`\\log((N + 1) / (df + 1)) + 1`）を計算する。

    Args:
        docs (Iterable[Sequence[str]]): 文書（社名）ごとのトークン列。

    Returns:
        dict[str, float]: トークン → IDF。

    Examples:
        >>> idf = compute_idf([["a", "b"], ["a"]])
        >>> idf["a"] < idf["b"]
        True
    """
    df: Counter[str] = Counter()
    n = 0
    for d in docs:
        n += 1
        df.update(set(d))
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def load_sentiment_entities(path: Path) -> pd.DataFrame:
    """センチメントの CSV を企業（rcid）単位に集約する。

    Args:
        path (Path): ``sentiment_score_all.csv``。

    Returns:
        pd.DataFrame: ``rcid, company, factset_entity_id, ultimate_parent_rcid,
        ultimate_parent_factset_entity_id, parent_company, n_reviews, n_months, sent_first, sent_last``。
        ``parent_company`` は親 rcid の社名（自身が最終親なら ``(self)``、親がデータに無ければ ``(not in data)``）。

    Examples:
        >>> ents = load_sentiment_entities(Path("data/sentiment/sentiment_score_all.csv"))  # doctest: +SKIP
    """
    cols = [
        "rcid",
        "company",
        "month",
        "num_reviews",
        "factset_entity_id",
        "ultimate_parent_rcid",
        "ultimate_parent_factset_entity_id",
    ]
    s = pd.read_csv(path, usecols=cols, dtype={"month": str})
    g = s.groupby("rcid")
    ent = g.agg(
        company=("company", "first"),
        factset_entity_id=("factset_entity_id", "first"),
        ultimate_parent_rcid=("ultimate_parent_rcid", "first"),
        ultimate_parent_factset_entity_id=(
            "ultimate_parent_factset_entity_id",
            "first",
        ),
        n_reviews=("num_reviews", "sum"),
        n_months=("month", "nunique"),
        sent_first=("month", "min"),
        sent_last=("month", "max"),
    ).reset_index()
    names = ent.set_index("rcid")["company"]
    parent = ent["ultimate_parent_rcid"].map(names)
    ent["parent_company"] = parent.where(
        ent["ultimate_parent_rcid"] != ent["rcid"], "(self)"
    )
    ent["parent_company"] = ent["parent_company"].fillna("(not in data)")
    return ent


def load_bid_names(data_root: Path, ds_names_path: Path | None) -> pd.DataFrame:
    """BID ごとの社名（Barra 名と Datastream 名）とユニバース情報を集める。

    Args:
        data_root (Path): ``data`` ディレクトリ。
        ds_names_path (Path | None): :func:`dump_ds_names` の出力（``sedol, dsqtname, first, last``）。
            ``None`` または存在しなければ Datastream 名は使わない。

    Returns:
        pd.DataFrame: ``bid, univ_names, ds_names, gics_sector, univ_first, univ_last``。
        ``univ_names`` / ``ds_names`` は ``'|'`` 区切りの文字列（出現順）。

    Examples:
        >>> b = load_bid_names(Path("data"), Path("data/sentiment/ds_names.csv"))  # doctest: +SKIP
    """
    frames = [
        pd.read_pickle(p)[["yyyymm", "bid", "sedol", "name", "gics"]]
        for p in sorted((data_root / "universe").glob("*.pkl"))
    ]
    u = pd.concat(frames, ignore_index=True).sort_values(["bid", "yyyymm"])
    u["gics_sector"] = u["gics"].astype(str).str[:2].where(u["gics"].notna())
    out = u.groupby("bid").agg(
        univ_names=("name", lambda x: "|".join(dict.fromkeys(x.dropna()))),
        gics_sector=("gics_sector", "last"),
        univ_first=("yyyymm", "min"),
        univ_last=("yyyymm", "max"),
    )
    out["ds_names"] = ""
    if ds_names_path is not None and ds_names_path.exists():
        ds = pd.read_csv(ds_names_path, dtype={"sedol": str})
        sm = (
            u.groupby(["sedol", "bid"])["yyyymm"]
            .agg(sfirst="min", slast="max")
            .reset_index()
        )
        m = sm.merge(ds, on="sedol")
        m = m.loc[(m["first"] <= m["slast"]) & (m["last"] >= m["sfirst"])]
        dsn = m.groupby("bid")["dsqtname"].agg(lambda x: "|".join(dict.fromkeys(x)))
        out.loc[dsn.index, "ds_names"] = dsn
    else:
        logger.warning("Datastream 名なし: %s", ds_names_path)
    return out.reset_index()


def generate_candidates(
    bids: pd.DataFrame,
    ents: pd.DataFrame,
    top_k: int = TOP_K,
    n_char_top: int = N_CHAR_TOP,
) -> pd.DataFrame:
    """BID ごとに類似度上位 ``top_k`` のセンチメント企業を挙げる。

    下見候補は (1) 文字 n-gram TF-IDF コサインの上位 ``n_char_top``、(2) 4 文字前方一致の
    トークンを共有する企業、(3) 頭字語が一致する企業の和集合。各候補について BID のすべての名前（Barra 名・Datastream 名）
    との :func:`pair_score` の最大値に :data:`INDIA_BONUS` を足したものをスコアとする。

    Args:
        bids (pd.DataFrame): :func:`load_bid_names` の出力。
        ents (pd.DataFrame): :func:`load_sentiment_entities` の出力。
        top_k (int): BID ごとに残す候補数。
        n_char_top (int): 文字 n-gram で取る下見候補の数。

    Returns:
        pd.DataFrame: ``bid, rank, rcid, score, matched_name`` （``matched_name`` は最高スコアの BID 側の名前）。

    Examples:
        >>> bids = pd.DataFrame({"bid": ["INDAAA1"], "univ_names": ["INFOSYS"], "ds_names": [""]})
        >>> ents = pd.DataFrame({"rcid": [1, 2], "company": ["Infosys Ltd.", "Infineon AG"]})
        >>> generate_candidates(bids, ents, top_k=1)[["bid", "rcid"]].to_dict("records")
        [{'bid': 'INDAAA1', 'rcid': 1}]
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    ent_tokens = [normalize_tokens(c) for c in ents["company"]]
    ent_strs = [" ".join(t) for t in ent_tokens]
    ent_acr = [acronym(c) for c in ents["company"]]
    india = [
        bool(INDIA_WORDS & set(re.findall(r"[a-z]+", c.lower())))
        for c in ents["company"]
    ]

    bid_names: list[tuple[int, str, list[str], str]] = []
    for i, row in enumerate(bids.itertuples(index=False)):
        names = [n for n in f"{row.univ_names}|{row.ds_names}".split("|") if n]
        seen: set[tuple[str, ...]] = set()
        for n in names:
            toks = normalize_tokens(n)
            if toks and tuple(toks) not in seen:
                seen.add(tuple(toks))
                bid_names.append((i, n, toks, acronym(n)))

    idf = compute_idf(ent_tokens + [t for _, _, t, _ in bid_names])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
    xe = vec.fit_transform(ent_strs)
    xb = vec.transform([" ".join(t) for _, _, t, _ in bid_names])
    sim = (xb @ xe.T).tocsr()

    index: dict[str, set[int]] = defaultdict(set)
    acr_index: dict[str, set[int]] = defaultdict(set)
    for j, toks in enumerate(ent_tokens):
        for t in toks:
            if len(t) >= 3:
                index[t[:4]].add(j)
        if ent_acr[j]:
            acr_index[ent_acr[j]].add(j)
        if len(toks) == 1:
            acr_index["=" + toks[0]].add(j)

    best: dict[int, dict[int, tuple[float, str]]] = defaultdict(dict)
    for k, (i, name, toks, acr) in enumerate(bid_names):
        row = sim.getrow(k)
        pool = set(row.indices[row.data.argsort()[::-1][:n_char_top]].tolist())
        for t in toks:
            if len(t) >= 3:
                pool |= index.get(t[:4], set())
        if len(toks) == 1:
            pool |= acr_index.get(toks[0], set())
        if acr:
            pool |= acr_index.get("=" + acr, set())
        dense = dict(zip(row.indices.tolist(), row.data.tolist()))
        for j in pool:
            sc = pair_score(
                toks, ent_tokens[j], idf, dense.get(j, 0.0), acr, ent_acr[j]
            )
            sc += INDIA_BONUS if india[j] else 0.0
            if sc > best[i].get(j, (-1.0, ""))[0]:
                best[i][j] = (sc, name)

    rows = []
    for i, cands in best.items():
        top = sorted(cands.items(), key=lambda kv: -kv[1][0])[:top_k]
        for r, (j, (sc, name)) in enumerate(top, start=1):
            rows.append(
                (bids["bid"].iat[i], r, ents["rcid"].iat[j], round(sc, 4), name)
            )
    return pd.DataFrame(rows, columns=["bid", "rank", "rcid", "score", "matched_name"])


def assemble(
    cands: pd.DataFrame, bids: pd.DataFrame, ents: pd.DataFrame
) -> pd.DataFrame:
    """候補に BID 側・センチメント側の情報を付けて判定用の表にする。

    候補の無い BID も 1 行（候補列は空）残す。

    Args:
        cands (pd.DataFrame): :func:`generate_candidates` の出力。
        bids (pd.DataFrame): :func:`load_bid_names` の出力。
        ents (pd.DataFrame): :func:`load_sentiment_entities` の出力。

    Returns:
        pd.DataFrame: ``bid, univ_names, ds_names, gics_sector, univ_first, univ_last, rank, rcid,
        factset_entity_id, company, parent_company, ultimate_parent_rcid,
        ultimate_parent_factset_entity_id, n_reviews, n_months, sent_first, sent_last, score, matched_name``。

    Examples:
        >>> df = assemble(cands, bids, ents)  # doctest: +SKIP
    """
    ent_cols = [
        "rcid",
        "factset_entity_id",
        "company",
        "parent_company",
        "ultimate_parent_rcid",
        "ultimate_parent_factset_entity_id",
        "n_reviews",
        "n_months",
        "sent_first",
        "sent_last",
    ]
    df = bids.merge(cands, on="bid", how="left").merge(
        ents[ent_cols], on="rcid", how="left"
    )
    order = [
        "bid",
        "univ_names",
        "ds_names",
        "gics_sector",
        "univ_first",
        "univ_last",
        "rank",
        *ent_cols[:1],
        *ent_cols[1:],
        "score",
        "matched_name",
    ]
    df = (
        df[order]
        .sort_values(["bid", "rank"], na_position="last")
        .reset_index(drop=True)
    )
    for c in ["rank", "rcid", "ultimate_parent_rcid", "n_reviews", "n_months"]:
        df[c] = df[c].astype("Int64")
    return df


def write_batches(
    table: pd.DataFrame,
    batch_dir: Path,
    min_score: float = MIN_SCORE,
    batch_size: int = BATCH_SIZE,
) -> list[Path]:
    """最高スコアが ``min_score`` 以上の BID を ``batch_size`` BID ずつのファイルに分ける。

    BID の中の候補は全件（上位 ``TOP_K``）残す。BID は最高スコアの降順ではなく BID 順に並べる。

    Args:
        table (pd.DataFrame): :func:`assemble` の出力。
        batch_dir (Path): 出力ディレクトリ（既存の ``batch_*.csv`` は消す）。
        min_score (float): バッチに入れる BID の最高スコアの下限。
        batch_size (int): 1 ファイルあたりの BID 数。

    Returns:
        list[Path]: 書き出したファイル。

    Examples:
        >>> write_batches(table, Path("/tmp/batches"))  # doctest: +SKIP
    """
    batch_dir.mkdir(parents=True, exist_ok=True)
    for p in batch_dir.glob("batch_*.csv"):
        p.unlink()
    top = table.groupby("bid")["score"].max()
    keep = sorted(top.index[top >= min_score])
    cols = [
        "bid",
        "univ_names",
        "ds_names",
        "gics_sector",
        "univ_first",
        "univ_last",
        "rank",
        "rcid",
        "factset_entity_id",
        "company",
        "parent_company",
        "n_reviews",
        "sent_first",
        "sent_last",
        "score",
    ]
    sub = table.loc[table["bid"].isin(keep) & table["rcid"].notna(), cols]
    paths = []
    for b, start in enumerate(range(0, len(keep), batch_size), start=1):
        chunk = set(keep[start : start + batch_size])
        p = batch_dir / f"batch_{b:02d}.csv"
        sub.loc[sub["bid"].isin(chunk)].to_csv(p, index=False)
        paths.append(p)
    return paths


def dump_ds_names(src: Path, out: Path) -> None:
    """``data/shareholdings_raw/*.pkl`` から ``SEDOL, DSQTNAME`` と出現月の範囲を CSV に書き出す。

    元の pickle は pandas 3 / numpy 2 で保存されているため、プロジェクト外の一時環境で実行する
    （モジュール冒頭の Examples 参照）。pandas 以外のプロジェクトのモジュールには依存しない。

    Args:
        src (Path): ``data/shareholdings_raw``。
        out (Path): 出力 CSV（``sedol, dsqtname, first, last``）。

    Examples:
        >>> dump_ds_names(Path("data/shareholdings_raw"), Path("data/sentiment/ds_names.csv"))  # doctest: +SKIP
    """
    frames = []
    for p in sorted(src.glob("*.pkl")):
        d = pd.read_pickle(p)[["SEDOL", "DSQTNAME"]].dropna()
        d.columns = ["sedol", "dsqtname"]
        d["yyyymm"] = int(p.stem)
        frames.append(d)
    g = pd.concat(frames, ignore_index=True).groupby(["sedol", "dsqtname"])["yyyymm"]
    g.agg(first="min", last="max").reset_index().to_csv(out, index=False)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数を解釈する。

    Args:
        argv (Sequence[str] | None): 引数（``None`` なら ``sys.argv``）。

    Returns:
        argparse.Namespace: 解釈結果。

    Examples:
        >>> parse_args(["--min-score", "0.4"]).min_score
        0.4
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument(
        "--ds-names", type=Path, default=None, help="既定: data/sentiment/ds_names.csv"
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="既定: data/sentiment/match_candidates.csv",
    )
    p.add_argument(
        "--batch-dir",
        type=Path,
        default=None,
        help="判定用バッチの出力先（省略で出さない）",
    )
    p.add_argument("--min-score", type=float, default=MIN_SCORE)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument(
        "--dump-ds-names", action="store_true", help="Datastream 名のダンプだけ行う"
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """エントリポイント。

    Args:
        argv (Sequence[str] | None): 引数。

    Examples:
        >>> main([])  # doctest: +SKIP
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args(argv)
    sent_dir = args.data_root / "sentiment"
    ds_path = args.ds_names or sent_dir / "ds_names.csv"
    if args.dump_ds_names:
        dump_ds_names(args.data_root / "shareholdings_raw", ds_path)
        logger.info("wrote %s", ds_path)
        return
    ents = load_sentiment_entities(sent_dir / "sentiment_score_all.csv")
    bids = load_bid_names(args.data_root, ds_path)
    logger.info("entities=%d bids=%d", len(ents), len(bids))
    cands = generate_candidates(bids, ents, top_k=args.top_k)
    table = assemble(cands, bids, ents)
    out = args.out or sent_dir / "match_candidates.csv"
    table.to_csv(out, index=False)
    logger.info("wrote %s (%d rows)", out, len(table))
    if args.batch_dir is not None:
        paths = write_batches(table, args.batch_dir, args.min_score, args.batch_size)
        logger.info("wrote %d batches to %s", len(paths), args.batch_dir)


if __name__ == "__main__":
    main()
