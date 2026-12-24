"""a13 の続き: 入力データの訂正の前と後で、全トライの主な数字と採否がどう変わったかを 1 枚の表にする。

訂正の前の記録は ``output/results_before_fix.csv``（``results.csv`` の写し）と、``cache/before_fix`` に退避した
各トライの ``output/``。訂正の後は今の ``results.csv`` と各トライの ``output/``。

実行: ``uv run python -m auto_research.analysis.a13_holding_age_fix.compare``
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pandas as pd

from auto_research.common import config

OUT = Path(__file__).resolve().parent / "output"
ARCHIVE = config.CACHE_DIR / "before_fix" / "outputs_before_fix.tar.gz"
#: 比べる列（results.csv の名前 → 表の名前）
COLUMNS: dict[str, str] = {
    "dev_at_excess_rs": "excess",
    "dev_at_excess_rs_t": "t",
    "dev_diff_parent_rs": "diff",
    "dev_diff_parent_rs_t": "diff_t",
    "dev_sub_wins_rs": "wins",
    "dev_turnover": "turnover",
    "dev_impact": "impact",
}


def table() -> pd.DataFrame:
    """トライごとに、訂正の前と後の主な列を並べる。

    Returns:
        pd.DataFrame: 行 = トライ、列 = ``{名前}_before``・``{名前}_after`` と、入力の指紋 ``input_tag``。

    Examples:
        >>> table().loc["t014", "excess_before"]  # doctest: +SKIP
        6.4378
    """
    before = pd.read_csv(OUT / "results_before_fix.csv").set_index("trial")
    after = pd.read_csv(config.RESULTS_CSV).set_index("trial")
    out = pd.DataFrame({"parent": after["parent"]})
    for col, name in COLUMNS.items():
        out[f"{name}_before"] = before[col].reindex(after.index)
        out[f"{name}_after"] = after[col]
    out["input_tag"] = after.get("input_tag")
    return out


def decisions() -> dict[str, tuple[str, str]]:
    """トライごとの ``decision.txt`` を、訂正の前（退避した分）と後（今）で読む。

    Returns:
        dict[str, tuple[str, str]]: トライ ID → (前の文面, 後の文面)。どちらかが無ければ空文字。

    Examples:
        >>> decisions()["t031"][0][:4]  # doctest: +SKIP
        '採用の条'
    """
    old: dict[str, str] = {}
    with tarfile.open(ARCHIVE) as tar:
        for m in tar.getmembers():
            if m.name.endswith("/output/decision.txt"):
                fh = tar.extractfile(m)
                assert fh is not None
                name = Path(m.name).parts[-3][:4]
                old[name] = io.TextIOWrapper(fh, encoding="utf-8").read()
    new = {
        p.parts[-3][:4]: p.read_text(encoding="utf-8")
        for p in config.AR_DIR.glob("t*/output/decision.txt")
    }
    return {
        k: (old.get(k, ""), new.get(k, "")) for k in sorted(old.keys() | new.keys())
    }


def parse(text: str) -> dict[str, str]:
    """``キー: 値`` を 1 行ずつ並べた ``decision.txt``（第 5 ラウンド以降の形）を辞書にする。

    Args:
        text (str): 文面。

    Returns:
        dict[str, str]: キー → 値（この形でない行は飛ばす）。

    Examples:
        >>> parse("diff: 0.5\\nadopted: True")
        {'diff': '0.5', 'adopted': 'True'}
    """
    pairs = (x.split(": ", 1) for x in text.splitlines() if ": " in x)
    return {k: v for k, v in pairs if " " not in k}


def verdicts(texts: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """採否と、判定に使った主な値（親との差、ほかのスコアでの勝ち数）の前と後を並べる。

    Args:
        texts (dict[str, tuple[str, str]]): :func:`decisions` の結果。

    Returns:
        pd.DataFrame: 行 = トライ（``キー: 値`` の形で書いたものだけ）。

    Examples:
        >>> verdicts(decisions()).loc["t031", "adopted_before"]  # doctest: +SKIP
        'True'
    """
    keys = {
        "adopted": ("adopted",),
        "diff": ("diff", "diff_vs_t031"),
        "diff_t": ("diff_t",),
        "wins": ("wins",),
        "panel_wins": ("panel_wins", "robust_wins"),
        "panel_mean": ("panel_mean", "robust_mean"),
        "blend_diff": ("blend_diff",),
        "diff_net50": ("diff_net50",),
        "diff_half": ("diff_half",),
    }
    rows = {}
    for t, pair in texts.items():
        parsed = [parse(x) for x in pair]
        if "adopted" not in parsed[1]:
            continue
        rows[t] = {
            f"{name}_{when}": next((d[k] for k in alts if k in d), None)
            for name, alts in keys.items()
            for when, d in zip(("before", "after"), parsed, strict=True)
        }
    return pd.DataFrame(rows).T


def main() -> None:
    """表を ``output/before_after.csv`` に、採否の文面を ``output/decisions_before_after.txt`` に書く。

    Returns:
        None
    """
    t = table()
    t.to_csv(OUT / "before_after.csv", float_format="%.4f")
    show = [c for c in t.columns if not c.startswith(("turnover", "impact"))]
    print(t[show].round(2).to_string())
    texts = decisions()
    v = verdicts(texts)
    v.to_csv(OUT / "verdicts_before_after.csv")
    print(v.to_string())
    lines = []
    for k, (a, b) in texts.items():
        mark = "（変化なし）" if a == b else ""
        lines += [f"===== {k}{mark}", "--- 前", a.rstrip(), "--- 後", b.rstrip(), ""]
    (OUT / "decisions_before_after.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
