"""a15 の追加の確認（``run.py`` の結果を見た後に足した。README §3）。

- 期待リターンに足せる候補を同時に入れても、傾きが残るか（:func:`joint_table`）。
- 印の傾きと BM の中の比率を、規模別に見る（:func:`flag_by_size`）。
- t014 の傾きは、上側（買う側）と下側（避ける側）で違うか（:func:`kink_table`）。
- 外れ値に頼っていないか（:func:`winsor_table`）。
- 過去だけで決めた合成の式が、実現と合うか（:func:`composite_calibration`）。

実行: ``uv run python -m auto_research.analysis.a15_expected_return.diag``（1 分ほど）
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from auto_research.common import data
from auto_research.common.features import size_bucket
from auto_research.common.portfolio import cs_pct
from auto_research.common.round5 import forbid_training

from .run import (
    FIRST_KNOWN,
    FIRST_RETURN,
    OUT,
    WINDOWS,
    _expanding,
    _returns,
    calibrate,
    candidates,
    model_scores,
    slopes,
    sub_means,
    summarize,
    window,
    zscore,
)


def _size() -> pd.DataFrame:
    """ユニバース内の規模の区分（1 大型 / 2 中型 / 3 小型）。"""
    return data.mask_universe(size_bucket())


def design(
    cand: dict[str, tuple[str, pd.DataFrame]], names: Sequence[str]
) -> dict[str, pd.DataFrame]:
    """規模別の t014 と、足す候補を並べた説明変数を作る（欠けた値は 0 = 情報なし）。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): :func:`run.candidates` の結果。
        names (Sequence[str]): 足す候補。

    Returns:
        dict[str, pd.DataFrame]: ``t014_big``・``t014_small``・``small``（小型の切片）と、足す候補。

    Examples:
        >>> list(design(cand, ["psu"]))  # doctest: +SKIP
        ['t014_big', 't014_small', 'small', 'psu']
    """
    z, size, mem = cand["t014"][1], _size(), data.members()
    big = (size <= 2).astype(float).where(size.notna())
    out = {"t014_big": z * big, "t014_small": z * (1 - big), "small": 1 - big}
    for k in names:
        out[k] = cand[k][1].reindex_like(mem).fillna(0.0).where(mem)
    return out


def joint_table(
    cand: dict[str, tuple[str, pd.DataFrame]], names: Sequence[str]
) -> pd.DataFrame:
    """候補を同時に入れた横断面の回帰の傾き。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。
        names (Sequence[str]): 足す候補。

    Returns:
        pd.DataFrame: 行 = 説明変数、列 = :func:`run.summarize` とサブ期間（``m1_12``）。

    Examples:
        >>> joint_table(cand, ["psu", "revision"]).loc["psu", "m1_12"]  # doctest: +SKIP
    """
    xs = design(cand, names)
    out = {}
    for name, b in zip(xs, slopes(list(xs.values())), strict=True):
        subs = sub_means(window(b, WINDOWS["m1_12"]))
        out[name] = {
            **summarize(b),
            **dict(zip(("sub1", "sub2", "sub3"), subs, strict=True)),
        }
    return pd.DataFrame(out).T


def flag_by_size(cand: dict[str, tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """印の傾き（t014 を除く）を規模別に、BM の中の比率と一緒に並べる。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。

    Returns:
        pd.DataFrame: 行 = 印 × 規模。``n`` は月の平均の銘柄数、``bm_share`` は BM ウェイトの合計（%）。

    Examples:
        >>> flag_by_size(cand).loc[("psu", "大型・中型"), "bm_share"]  # doctest: +SKIP
    """
    base, size = cand["t014"][1], _size()
    months = data.score_months(pd.Timestamp("2009-01-31"))
    bm = data.benchmark().reindex(index=months)
    rows = {}
    for name in ("psu", "lc12", "uc12"):
        x = cand[name][1]
        for label, mask in (("大型・中型", size <= 2), ("小型", size == 3)):
            hit = ((x == 1) & mask).reindex(months)
            b = slopes([x, base], mask=mask)[0]
            rows[(name, label)] = {
                "n": float(hit.sum(axis=1).mean()),
                "bm_share": float(
                    bm.where(hit.reindex(columns=bm.columns).fillna(False).astype(bool))
                    .sum(axis=1)
                    .mean()
                    * 100
                ),
                **summarize(b, ("m1", "m1_12")),
                **dict(
                    zip(
                        ("sub1", "sub2", "sub3"),
                        sub_means(window(b, WINDOWS["m1_12"])),
                        strict=True,
                    )
                ),
            }
    return pd.DataFrame(rows).T


def score_by_size(cand: dict[str, tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """スコアの候補の傾き（t014 と一緒に回帰）を規模別に並べる。

    BM の MSCI India は大型・中型だけなので、最適化では大型・中型で効くかが大事になる。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。

    Returns:
        pd.DataFrame: 行 = 候補 × 規模。``n`` は値のある銘柄数の月平均、``wins`` は ``m1_12`` のサブ期間の値。

    Examples:
        >>> score_by_size(cand).loc[("tone", "大型・中型"), "m1_3"]  # doctest: +SKIP
    """
    base, size = cand["t014"][1], _size()
    months = data.score_months(pd.Timestamp("2009-01-31"))
    rows = {}
    for name, (kind, x) in cand.items():
        if kind == "flag" or name in ("ridge", "lgbm"):
            continue
        for label, mask in (("大型・中型", size <= 2), ("小型", size == 3)):
            xs = [x] if name == "t014" else [x, base]
            b = slopes(xs, mask=mask)[0]
            cnt = x.where(mask).reindex(months).notna().sum(axis=1)
            rows[(name, label)] = {
                "n": float(cnt[cnt > 0].mean()),
                **summarize(b, ("m1", "m1_3", "m1_12")),
                **dict(
                    zip(
                        ("sub1", "sub2", "sub3"),
                        sub_means(window(b, WINDOWS["m1_12"])),
                        strict=True,
                    )
                ),
            }
    return pd.DataFrame(rows).T


def zone_counts(cand: dict[str, tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """印の銘柄が、t014 の上位 30%・上位 10% に月に何銘柄あるか。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。

    Returns:
        pd.DataFrame: 行 = 印、列 = ``all``・``top30``・``top10``。

    Examples:
        >>> zone_counts(cand).loc["psu", "top30"]  # doctest: +SKIP
    """
    pct = cs_pct(model_scores()["t014"])
    months = data.score_months(pd.Timestamp("2009-01-31"))
    out = {}
    for name in ("psu", "lc12", "uc12"):
        hit = (cand[name][1] == 1).reindex(months)
        p = pct.reindex(index=months, columns=hit.columns)
        out[name] = {
            "all": float(hit.sum(axis=1).mean()),
            "top30": float((hit & (p >= 0.7)).sum(axis=1).mean()),
            "top10": float((hit & (p >= 0.9)).sum(axis=1).mean()),
        }
    return pd.DataFrame(out).T


def kink_table() -> pd.DataFrame:
    """t014 の傾きを、z > 0（買う側）と z < 0（避ける側）に分ける。

    Returns:
        pd.DataFrame: 行 = 規模 × 側、列 = 傾きの要約。

    Examples:
        >>> kink_table()  # doctest: +SKIP
    """
    z, size = zscore(model_scores()["t014"]), _size()
    up, down = z.clip(lower=0.0), z.clip(upper=0.0)
    out = {}
    for label, mask in (
        ("全体", None),
        ("大型・中型", size <= 2),
        ("小型", size == 3),
    ):
        b = slopes([up, down], mask=mask)
        for side, x in zip(("上側 z > 0", "下側 z < 0"), b, strict=True):
            out[(label, side)] = summarize(x, ("m1", "m1_12"))
    return pd.DataFrame(out).T


def level_table() -> pd.DataFrame:
    """規模 × t014 の順位の帯ごとの、同じ規模の平均に対する超過（年率 %）。

    Returns:
        pd.DataFrame: 行 = 規模 × 帯（下位 20%・中間・上位 20%・上位 10%。順位はユニバース全体）。
        ``n`` は月の平均の銘柄数。

    Examples:
        >>> level_table().loc[("小型", "上位 20%"), "m1_12"]  # doctest: +SKIP
    """
    pct, size = cs_pct(model_scores()["t014"]), _size()
    bands = {
        "下位 20%": pct <= 0.2,
        "中間 60%": (pct > 0.2) & (pct <= 0.8),
        "上位 20%": pct > 0.8,
        "上位 10%": pct > 0.9,
    }
    r = _returns()
    out = {}
    for label, mask in (("大型・中型", size <= 2), ("小型", size == 3)):
        m = mask.reindex(index=r.index, columns=r.columns).fillna(False).astype(bool)
        for band, hit in bands.items():
            h = hit.reindex_like(m).fillna(False).astype(bool) & m
            ex = {}
            for k in WINDOWS["m1_12"]:
                inside, group = (
                    h.shift(k, fill_value=False),
                    m.shift(k, fill_value=False),
                )
                ex[k] = r.where(inside).mean(axis=1) - r.where(group).mean(axis=1)
            b = pd.DataFrame(ex).loc[FIRST_RETURN:]
            out[(label, band)] = {
                "n": float(h.loc["2009-01-31":"2021-12-31"].sum(axis=1).mean()),
                **summarize(b, ("m1", "m1_12")),
                **dict(
                    zip(
                        ("sub1", "sub2", "sub3"),
                        sub_means(window(b, WINDOWS["m1_12"])),
                        strict=True,
                    )
                ),
            }
    return pd.DataFrame(out).T


def winsor_table(
    cand: dict[str, tuple[str, pd.DataFrame]], names: Sequence[str]
) -> pd.DataFrame:
    """月ごとにリターンの上下 1% を丸めたときの傾き（``m1_12``）。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。
        names (Sequence[str]): 足す候補。

    Returns:
        pd.DataFrame: 行 = 説明変数。``raw`` は丸めない傾き、``wins`` は丸めた傾き。

    Examples:
        >>> winsor_table(cand, ["psu"])  # doctest: +SKIP
    """
    r = _returns()
    inside = r.where(data.members().shift(1).reindex_like(r).fillna(False).astype(bool))
    lo, hi = inside.quantile(0.01, axis=1), inside.quantile(0.99, axis=1)
    rw = r.clip(lower=lo, upper=hi, axis=0)
    xs = design(cand, names)
    raw, win = slopes(list(xs.values())), slopes(list(xs.values()), ret=rw)
    return pd.DataFrame(
        {
            k: {
                "raw": summarize(a)["m1_12"],
                "raw_t": summarize(a)["m1_12_t"],
                "wins": summarize(b)["m1_12"],
                "wins_t": summarize(b)["m1_12_t"],
            }
            for k, a, b in zip(xs, raw, win, strict=True)
        }
    ).T


def composite(
    cand: dict[str, tuple[str, pd.DataFrame]],
    names: Sequence[str],
    ks: Sequence[int],
) -> pd.DataFrame:
    """過去の傾きだけで作った合成の期待リターン（年率、小数）。小型の切片は入れない。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。
        names (Sequence[str]): 足す候補（空なら規模別の t014 だけ）。
        ks (Sequence[int]): 傾きを測る先の月数。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> composite(cand, ["psu"], (1,))  # doctest: +SKIP
    """
    xs = design(cand, names)
    bs = slopes(list(xs.values()), ks=ks, first=FIRST_KNOWN)
    mu = None
    for (name, x), b in zip(xs.items(), bs, strict=True):
        if name == "small":
            continue
        # 傾きがまだ 24 か月分たまっていない候補は 0 とみなす
        coef = _expanding(b.mean(axis=1) * 12.0).fillna(0.0)
        part = x.mul(coef.reindex(x.index), axis=0)
        mu = part if mu is None else mu + part
    return mu


def kinked(ks: Sequence[int]) -> pd.DataFrame:
    """過去の傾きだけで作った、規模別・上下別（折れ線）の t014 の期待リターン（年率、小数）。

    Args:
        ks (Sequence[int]): 傾きを測る先の月数。

    Returns:
        pd.DataFrame: スコア月 × 銘柄。

    Examples:
        >>> kinked((1,))  # doctest: +SKIP
    """
    z, size = zscore(model_scores()["t014"]), _size()
    parts = []
    for mask in (size <= 2, size == 3):
        up, down = z.clip(lower=0.0), z.clip(upper=0.0)
        bs = slopes([up, down], mask=mask, ks=ks, first=FIRST_KNOWN)
        for x, b in zip((up, down), bs, strict=True):
            coef = _expanding(b.mean(axis=1) * 12.0).fillna(0.0)
            parts.append(x.where(mask, 0.0).mul(coef.reindex(x.index), axis=0))
    return sum(parts).where(size.notna())


def composite_calibration(cand: dict[str, tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """候補を順に足した合成が、将来を使わない推定で実現と合うか。

    Args:
        cand (dict[str, tuple[str, pd.DataFrame]]): 候補。

    Returns:
        pd.DataFrame: 行 = 先の月数 × 合成の中身、列 = :func:`run.calibrate`。

    Examples:
        >>> composite_calibration(cand)["slope"]  # doctest: +SKIP
    """
    steps = {
        "規模別 t014": [],
        "+ 国有企業": ["psu"],
        "+ 予想改訂": ["psu", "revision"],
        "+ 下限の張り付き": ["psu", "revision", "lc12"],
    }
    rows = {}
    for label, ks in (("1 か月先", (1,)), ("1〜12 か月先", WINDOWS["m1_12"])):
        for step, names in steps.items():
            rows[(label, step)] = calibrate(composite(cand, names, ks), ks)
        rows[(label, "規模別・折れ線 t014")] = calibrate(kinked(ks), ks)
    return pd.DataFrame(rows).T


def main() -> None:
    """確かめて ``output/`` に書く。

    Returns:
        None
    """
    warnings.simplefilter("ignore")
    forbid_training()
    cand = candidates()
    tables = {
        "joint_core": joint_table(cand, ["psu", "lc12"]),
        "joint_all": joint_table(cand, ["psu", "lc12", "revision"]),
        "joint_wide": joint_table(cand, ["psu", "lc12", "revision", "coffee", "cgo60"]),
        "flag_by_size": flag_by_size(cand),
        "zone_counts": zone_counts(cand),
        "score_by_size": score_by_size(cand),
        "kink": kink_table(),
        "levels": level_table(),
        "winsor": winsor_table(cand, ["psu", "lc12", "revision"]),
        "composite_calibration": composite_calibration(cand),
    }
    for name, t in tables.items():
        t.to_csv(OUT / f"diag_{name}.csv", float_format="%.4f")
        print(f"\n== {name}\n{t.astype(float).round(2).to_string()}")
    size, bm = _size(), data.benchmark()
    months = data.score_months(pd.Timestamp("2009-01-31"))
    pct = cs_pct(model_scores()["t014"]).reindex(months)
    share = {
        q: float(
            bm.reindex(months)
            .where(
                (np.ceil(pct * 5) == q).reindex(columns=bm.columns, fill_value=False)
            )
            .sum(axis=1)
            .mean()
            * 100
        )
        for q in range(1, 6)
    }
    print(
        "\nBM ウェイトの t014 五分位ごとの合計（%）",
        {k: round(v, 1) for k, v in share.items()},
    )
    big = bm.reindex(months).where(
        (size <= 2).reindex(index=months, columns=bm.columns)
    )
    print("BM のうち大型・中型（%）", round(float(big.sum(axis=1).mean() * 100), 1))


if __name__ == "__main__":
    main()
