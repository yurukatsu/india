"""トライと分析を、依存の順にまとめて流し直す（入力データや共通コードを直したとき用）。

段階（:data:`PHASES`）を順に進める。同じ段階のジョブは互いに依存しないので、学習しないものは 2 本ずつ同時に、
学習するもの（``ml``）は 1 本ずつ走らせる。ジョブの出力は ``cache/logs/{名前}.log`` に残す。失敗しても
残りは続け、最後にまとめて報告する。

使い方::

    uv run python -m auto_research.tools.rerun --list
    uv run python -m auto_research.tools.rerun --phase base
    uv run python -m auto_research.tools.rerun --only t031 t032
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from auto_research.common import config

#: 段階の名前 → (学習するか, ジョブの名前)。名前はフォルダの先頭（``t014``）か分析の名前（``a05``）
PHASES: dict[str, tuple[bool, tuple[str, ...]]] = {
    # 学習スコアを使わないトライ（入力の訂正の影響を受けない。数字が動かないことの確認に使う）
    "early": (False, ("t001", "t002", "t003", "t004", "t005", "t006")),
    # ほかのトライが使う学習スコア（順番どおりに 1 本ずつ）
    "base": (
        True,
        ("t014", "t007", "t009", "t016", "t017", "t018", "t019", "t021", "t022"),
    ),
    "learn_early": (True, ("t010", "t011", "t012", "t013")),
    # 組み方だけのトライ（t014 など保存済みのスコアを使う）
    "build_1": (
        False,
        ("t008", "t015", "t020", "t023", "t024", "t025", "t026", "t031", "t032"),
    ),
    "build_2": (
        False,
        (
            "t029",
            "t033",
            "t034",
            "t035",
            "t036",
            "t037",
            "t041",
            "t042",
            "t043",
            "t044",
            "t047",
            "t051",
            "t052",
            "t054",
        ),
    ),
    "build_3": (False, ("t048", "t055", "t056", "t057", "t058", "t059")),
    "build_4": (False, ("t062",)),
    "learn_late": (
        True,
        (
            "t038",
            "t039",
            "t040",
            "t045",
            "t046",
            "t049",
            "t050",
            "t053",
            "t060",
            "t061",
        ),
    ),
    "learn_heavy": (True, ("t027", "t028")),
    # a01・a02・a06 は学習スコアに頼らないか、台帳の仕組みの検証なので入れない。a13 は直す前のデータを git から
    # 取り出す専用の分析。a05 は results.csv に親との差を書くので最後に置く
    "analysis": (
        False,
        ("a12", "a03", "a04", "a07", "a08", "a09", "a10", "a11", "a14", "a05"),
    ),
}
#: 本体の前に別のモジュールが要るジョブ（名前 → フォルダの中のモジュールを、走らせる順に）
STEPS: dict[str, tuple[str, ...]] = {
    "t025": ("guards", "run"),
    "t026": ("guards", "run"),
    "t027": ("guards", "run"),
    "t028": ("guards", "run"),
    "t029": ("guards", "run"),
}
LOG_DIR: Path = config.CACHE_DIR / "logs"


def module_of(name: str, step: str = "run") -> str:
    """ジョブの名前から、実行するモジュールの名前を探す。

    Args:
        name (str): ``t014`` や ``a05``。
        step (str): フォルダの中のモジュール。

    Returns:
        str: ``auto_research.t014_linear_tree_blend.run`` など。

    Raises:
        FileNotFoundError: フォルダが 1 つに決まらないとき。

    Examples:
        >>> module_of("a05")
        'auto_research.analysis.a05_overfit.run'
    """
    base = config.AR_DIR if name.startswith("t") else config.AR_DIR / "analysis"
    hits = [p for p in base.glob(f"{name}_*") if (p / "run.py").exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: {hits}")
    rel = hits[0].relative_to(config.AR_DIR.parent)
    return ".".join((*rel.parts, step))


def run_job(name: str, train: bool) -> tuple[str, int, float]:
    """1 本を実行する（同時実行数は :mod:`auto_research.tools.slot` が絞る）。

    Args:
        name (str): ジョブの名前。
        train (bool): 学習するジョブか（``--lock ml`` を付ける）。

    Returns:
        tuple[str, int, float]: (名前、終了コード、秒)。

    Examples:
        >>> run_job("a05", False)  # doctest: +SKIP
        ('a05', 0, 35.2)
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock = ["--lock", "ml"] if train else []
    head = [sys.executable, "-m", "auto_research.tools.slot", *lock, "--"]
    t = time.time()
    code = 0
    with open(LOG_DIR / f"{name}.log", "w") as fh:
        for step in STEPS.get(name, ("run",)):
            code = subprocess.run(
                [*head, "python", "-m", module_of(name, step)],
                cwd=config.ROOT,
                stdout=fh,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
            if code != 0:
                break
    sec = time.time() - t
    print(f"{name}: rc={code} {sec:.0f}s", flush=True)
    return name, code, sec


def run_jobs(names: tuple[str, ...], train: bool) -> list[str]:
    """ジョブを走らせ、失敗したものの名前を返す（学習しないものは 2 本ずつ）。

    Args:
        names (tuple[str, ...]): ジョブの名前。
        train (bool): 学習するジョブか。

    Returns:
        list[str]: 失敗したジョブ。

    Examples:
        >>> run_jobs((), False)
        []
    """
    with ThreadPoolExecutor(1 if train else 2) as ex:
        res = list(ex.map(lambda n: run_job(n, train), names))
    return [n for n, code, _ in res if code != 0]


def main() -> None:
    """引数で選んだ段階かジョブを流す。

    Returns:
        None
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--phase", nargs="+", choices=list(PHASES))
    ap.add_argument("--only", nargs="+")
    args = ap.parse_args()
    if args.list or not (args.phase or args.only):
        for k, (train, names) in PHASES.items():
            print(f"{k:12s} {'学習' if train else '    '} {' '.join(names)}")
        return
    failed: list[str] = []
    for phase in args.phase or []:
        train, names = PHASES[phase]
        print(f"--- {phase}", flush=True)
        failed += run_jobs(names, train)
    for name in args.only or []:
        train = any(name in names and t for t, names in PHASES.values())
        failed += run_jobs((name,), train)
    if failed:
        raise SystemExit(f"失敗: {' '.join(failed)}")


if __name__ == "__main__":
    main()
