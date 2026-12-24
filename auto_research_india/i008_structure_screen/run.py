"""i008: インド市場の構造の「赤信号」を避けるだけのポートフォリオ（単独）。

第 2 ラウンドの走査で pass / strong になった構造のシグナルの多くは、向き −1 のフラグ（避ける銘柄の印）だった。
その印の立った銘柄を除いたユニバース等ウェイトを、それだけで組む。スコアの順位付けを一切使わない、
いちばん素朴な「構造の歪みを避ける」ポートフォリオ。

- 印（事前に登録して pass / strong になった向き −1 のフラグ。i007 の本命の部品から取る）:
  ``ev:lc_hit``・``ev:uc_hit``（先月に値幅制限の下限 / 上限で引けた）、``ret:lc_12m``・``ret:uc_12m``
  （過去 12 か月に下限 / 上限の張り付き）、``ev:prom_cut``（プロモーター持分の減少の公表から 3 か月）、
  ``own:mps``（戦略保有 > 75%）、``own:prom_sell3``（プロモーター持分の 3 か月の減少）。
- 本命（``main``）: 印のどれかが立った銘柄を除いた等ウェイト。ただし、**スコア月の最終営業日に値幅制限の下限で
  引けた保有銘柄は、その月は売れないとして残す**（下限で引けた銘柄には買い手がいない。s06・s07 の検証で、
  値幅制限の印の効果の多くがこの売れない銘柄から来ていると分かったため、執行できる形にした）。
- 変種: ``ideal``（売れない銘柄も売れたとする）、``circuit_only``（値幅制限の 4 本だけ）、``holder_only``
  （プロモーター・MPS の 3 本だけ）。
- 親は i000（ユニバース等ウェイト）。t014 との差は参考。

実行: ``uv run python -m auto_research_india.i008_structure_screen.run``（5 分ほど）
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from auto_research.common import config, data
from auto_research.common.evaluate import evaluate_many
from auto_research.common.portfolio import BuildState, run_builder
from auto_research_india.common import axis
from auto_research_india.common import standalone as sa
from auto_research_india.common.record import COLS, compare_table, finish
from auto_research_india.common.sig_events import load_events

TRIAL = "i008"
NAME = "structure_screen"
PARENT = "i000"
SUMMARY = (
    "構造の赤信号（第 2 ラウンドで pass / strong の向き −1 のフラグ 7 本: 値幅制限の張り付き・プロモーターの売り・"
    "MPS 超過）の立った銘柄を除いたユニバース等ウェイト。月末に下限で引けた保有銘柄は売れないとして残す"
)
OUT = Path(__file__).resolve().parent / "output"
#: 値幅制限の印
CIRCUIT: tuple[str, ...] = ("ev:lc_hit", "ev:uc_hit", "ret:lc_12m", "ret:uc_12m")
#: 保有者構成の印
HOLDER: tuple[str, ...] = ("ev:prom_cut", "own:mps", "own:prom_sell3")


def red_flags(names: tuple[str, ...], table: pd.DataFrame) -> pd.DataFrame:
    """印のどれかが立っているか（スコア月 × 銘柄、構成銘柄のみ）。

    Args:
        names (tuple[str, ...]): 印（向き −1 のフラグ）の名前。
        table (pd.DataFrame): 走査の表（:func:`auto_research_india.common.axis.load_scans`）。

    Returns:
        pd.DataFrame: 真偽。

    Examples:
        >>> f = red_flags(CIRCUIT, axis.load_scans())  # doctest: +SKIP
    """
    out = None
    for n in names:
        spec = axis.spec_of(n, table)
        assert spec.kind == "flag" and spec.sign == -1, n
        p = sa._signed_panel(spec)
        out = p if out is None else (out | p)
    return out


def locked_low_at_close() -> pd.DataFrame:
    """スコア月の最終営業日に値幅制限の下限で引けた銘柄（その日の終値では売れない）。

    Returns:
        pd.DataFrame: スコア月 × 銘柄の真偽（``circuit_hits`` の下限の行のうち、日付が月の最終営業日のもの）。

    Examples:
        >>> lk = locked_low_at_close()  # doctest: +SKIP
        >>> int(lk.loc["2009":"2021"].sum(axis=1).mean())  # doctest: +SKIP
        1
    """
    mem, _ = sa._base()
    days = data.daily("ret").index
    last_day = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    ch = load_events("circuit_hits", ["date"])
    ch = ch[ch["side"] == -1]
    ch["month"] = ch["date"].dt.to_period("M")
    ch = ch[ch["date"].to_numpy() == last_day.reindex(ch["month"]).to_numpy()]
    out = pd.DataFrame(False, index=mem.index, columns=mem.columns)
    for _, r in ch.iterrows():
        t = r["month"].to_timestamp(how="end").normalize()
        if t in out.index and r["bid"] in out.columns:
            out.loc[t, r["bid"]] = True
    return out & mem


def screen_weights(
    flags: pd.DataFrame,
    locked: pd.DataFrame | None = None,
    log: dict[pd.Timestamp, int] | None = None,
) -> pd.DataFrame:
    """印の立った銘柄を除いた等ウェイト（``locked`` が真の保有銘柄は売れないとして残す）。

    売れない銘柄（``locked`` が真の保有銘柄。印が立っているかによらない）は、前月からの値動きで変わった今の
    ウェイト（``s.pre``）のまま持ち続け、買い増しも一部売りもしない。残りのウェイトを、印の無い銘柄に等分する。

    Args:
        flags (pd.DataFrame): 印（スコア月 × 銘柄の真偽）。
        locked (pd.DataFrame | None): 売れない銘柄（スコア月 × 銘柄の真偽）。None なら全部売れるとする。
        log (dict[pd.Timestamp, int] | None): 与えると、スコア月 → 売れずに残した銘柄の数を書き込む。

    Returns:
        pd.DataFrame: スコア月 × 銘柄のウェイト。

    Examples:
        >>> w = screen_weights(red_flags(HOLDER, axis.load_scans()))  # doctest: +SKIP
    """
    mem, _ = sa._base()
    f = flags.reindex_like(mem).fillna(False).astype(bool)
    lk = None if locked is None else locked.reindex_like(mem).fillna(False).astype(bool)

    def decide(s: BuildState) -> pd.Series:
        """1 か月分の目標ウェイト。

        Args:
            s (BuildState): その月の状態（前月からの値動きを反映した保有 ``pre``・構成銘柄 ``members``）。

        Returns:
            pd.Series: 銘柄 → ウェイト（合計 1）。
        """
        row = f.loc[s.t] if s.t in f.index else pd.Series(False, index=mem.columns)
        bad = row[row].index.intersection(s.members)
        stuck = pd.Index([])
        if lk is not None and s.t in lk.index:
            lrow = lk.loc[s.t]
            # 印の有無によらず、下限で引けた保有銘柄は売れない（印の無い変種でも同じ扱いにする）
            stuck = lrow[lrow].index.intersection(s.members).intersection(s.pre.index)
            bad = bad.difference(stuck)
        keep = s.members.difference(bad).difference(stuck)
        if len(keep) + len(stuck) < config.MIN_HOLDINGS:
            if log is not None:
                log[s.t] = 0
            return pd.Series(1.0, index=s.members)
        if log is not None:
            log[s.t] = len(stuck)
        held = s.pre.reindex(stuck).fillna(0.0)
        rest = max(1.0 - float(held.sum()), 0.0)
        out = pd.Series(rest / max(len(keep), 1), index=keep)
        return pd.concat([out, held])

    return run_builder(decide)


def main() -> None:
    """評価・保存・記録。

    Returns:
        None
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    table = axis.load_scans()
    allf = red_flags(CIRCUIT + HOLDER, table)
    locked = locked_low_at_close()
    mem, _ = sa._base()
    dev = slice(config.EVAL_START, config.DEV_END)
    stuck_log: dict[pd.Timestamp, int] = {}
    w = {
        "main": screen_weights(allf, locked, log=stuck_log),
        "ideal": screen_weights(allf),
        "circuit_only": screen_weights(red_flags(CIRCUIT, table), locked),
        "holder_only": screen_weights(red_flags(HOLDER, table), locked),
    }
    stuck = pd.Series(stuck_log, dtype=float).loc[dev]
    # 印の立った銘柄の等ウェイト − ユニバース等ウェイト（翌月、税・コスト控除前。欠損のリターンは 0）
    _, nxt = sa._base()
    r = nxt.fillna(0.0)
    flagged = allf.reindex_like(mem).fillna(False).astype(bool) & mem
    gap = r.where(flagged).mean(axis=1) - r.where(mem).mean(axis=1)
    stats = pd.Series(
        {
            "flagged_per_month": float(allf.loc[dev].sum(axis=1).mean()),
            "flagged_share": float(
                (allf.loc[dev].sum(axis=1) / mem.loc[dev].sum(axis=1)).mean()
            ),
            # 印が立ち、月末に値幅制限の下限で引けた銘柄（保有の有無を問わない）
            "locked_low_flagged_per_month": float(
                (locked & allf).loc[dev].sum(axis=1).mean()
            ),
            # そのうち前月から保有していて、売れずに残した銘柄（本命）
            "stuck_held_per_month": float(stuck.mean()),
            "stuck_held_total": float(stuck.sum()),
            "flagged_vs_ew_pretax": float(gap.loc[dev].mean() * 1200),
        }
    )
    stats.round(3).to_csv(OUT / "flag_stats.csv")
    print(stats.round(3).to_string())
    evals = evaluate_many({k: v for k, v in w.items() if k != "main"}, n_jobs=3)
    ev = finish(TRIAL, NAME, PARENT, SUMMARY, w["main"], OUT, variants=evals)
    allv = {**evals, "main": ev}
    vs_ew = compare_table(allv, COLS, PARENT)
    vs_ew.round(4).to_csv(OUT / "variants_vs_ew.csv")
    vs_t014 = compare_table(allv, ["dev_at_excess", "dev_at_excess_t"], "t014")
    vs_t014.round(4).to_csv(OUT / "compare_t014.csv")
    print(vs_ew.round(2).to_string())
    print(vs_t014.round(2).to_string())
    # 印ごとの「その印だけで避けた」効果（ユニバース等ウェイトとの差、税後）
    single = {
        n: screen_weights(red_flags((n,), table), locked) for n in CIRCUIT + HOLDER
    }
    ev_single = evaluate_many(single, n_jobs=3)
    tab = compare_table(
        ev_single, ["dev_at_excess", "dev_turnover", "dev_tax_drag"], PARENT
    )
    tab.round(4).to_csv(OUT / "single_flags.csv")
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()
