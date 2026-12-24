"""入力ファイルの指紋（中身のハッシュ）。計算結果のキャッシュの名前に入れて、入力が変わったら作り直させる。

第 10 ラウンドまでは、キャッシュの名前に入れていたのはコードのハッシュだけだった。そのため、上流の特徴量
``holding_age`` の先読みが 2026-12-18 に直された後も、直す前のデータで学んだ t014 のスコアを使い続けていた
（:mod:`auto_research.analysis.a13_holding_age_fix`、``README.md`` §16）。

中身を毎回読むと数秒かかるので、パス・大きさ・更新時刻がすべて前回と同じなら、前回のハッシュを
``cache/input_fingerprints.json`` から読む。更新時刻だけが変わって中身が同じとき（git の切り替えなど）は、
中身を読み直して同じ指紋になるので、キャッシュは作り直しにならない。

Examples:
    >>> from auto_research.common.fingerprint import fingerprint
    >>> len(fingerprint((Path(__file__).parent,), memo=None))
    6
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from . import config

#: 学習の特徴量に使う ``input/msci_india_imi/alpha`` のグループ（どれかのトライが読むもの全部）
ALPHA_GROUPS: tuple[str, ...] = (
    "shareholdings",
    "revision",
    "reprisk",
    "holding_age",
    "hc",
    "daynight",
    "cgo",
    "abn_to",
    "segment",
    "transcripts",
    "sentiment",
    "macro_beta",
    "alt",
)
#: ファクターの元データ
CORE_INPUTS: tuple[Path, ...] = (config.DATA_DIR / "factor" / "core",)
#: 日次データ由来の特徴量の元データ
PRICE_INPUTS: tuple[Path, ...] = (
    config.DATA_DIR / "market_panel_px",
    config.DATA_DIR / "daynight" / "daily_flags.pkl",
    config.INPUT_DIR / "risk_models" / "GEMLT" / "return",
)
#: 学習スコアの元データ（特徴量・目的変数・ユニバース・時価総額・為替）
TRAINING_INPUTS: tuple[Path, ...] = (
    *(config.INPUT_DIR / "alpha" / g for g in ALPHA_GROUPS),
    *CORE_INPUTS,
    *PRICE_INPUTS,
    config.INPUT_DIR / "univ",
    config.DATA_DIR / "universe",
    config.DATA_DIR / "fx.csv",
)
#: 指紋に入れるファイルの拡張子
SUFFIXES: tuple[str, ...] = (".dat", ".pkl", ".csv", ".py")
MEMO: Path = config.CACHE_DIR / "input_fingerprints.json"


def list_files(paths: tuple[Path, ...]) -> list[str]:
    """``paths`` の下のデータファイルを、名前の順に並べて返す（無いパスは飛ばす）。

    Args:
        paths (tuple[Path, ...]): フォルダかファイル。

    Returns:
        list[str]: ファイルのパス。

    Examples:
        >>> list_files((Path(__file__),)) == [str(Path(__file__))]
        True
    """
    out: list[str] = []
    for p in paths:
        if p.is_file():
            out.append(str(p))
            continue
        for root, _, names in os.walk(p):
            out.extend(os.path.join(root, n) for n in names if n.endswith(SUFFIXES))
    return sorted(out)


def _load_memo(memo: Path) -> dict[str, str]:
    """前回までの結果（パス・大きさ・更新時刻のハッシュ → 指紋）を読む。"""
    try:
        return json.loads(memo.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_memo(memo: Path, key: str, value: str) -> None:
    """結果を 1 つ書き足す（同時に走るほかのプロセスの分を消さないよう、ロックして読み直す）。"""
    memo.parent.mkdir(parents=True, exist_ok=True)
    with open(memo.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        known = _load_memo(memo)
        known[key] = value
        tmp = memo.with_suffix(".tmp")
        tmp.write_text(json.dumps(known, indent=0, sort_keys=True), encoding="utf-8")
        tmp.replace(memo)


@lru_cache(maxsize=32)
def fingerprint(paths: tuple[Path, ...], memo: Path | None = MEMO) -> str:
    """``paths`` の下のファイルの名前と中身から作ったハッシュ（6 桁）を返す。

    Args:
        paths (tuple[Path, ...]): フォルダかファイル。
        memo (Path | None): 前回の結果を置くファイル。``None`` なら毎回中身を読む。

    Returns:
        str: 16 進 6 桁。ファイルの追加・削除・中身の変更のどれでも変わる。

    Examples:
        >>> a = fingerprint((Path(__file__),), memo=None)
        >>> a == fingerprint((Path(__file__),), memo=None)
        True
    """
    files = list_files(paths)
    stat = hashlib.md5()
    for f in files:
        s = os.stat(f)
        stat.update(f"{f}|{s.st_size}|{s.st_mtime_ns}\n".encode())
    key = stat.hexdigest()
    if memo is not None and key in (known := _load_memo(memo)):
        return known[key]
    body = hashlib.md5()
    for f in files:
        rel = os.path.relpath(f, config.ROOT)
        body.update(f"{rel}|{os.path.getsize(f)}\n".encode())
        with open(f, "rb") as fh:
            body.update(fh.read())
    value = body.hexdigest()[:6]
    if memo is not None:
        _save_memo(memo, key, value)
    return value


def input_tag() -> str:
    """学習スコアの元データ（:data:`TRAINING_INPUTS`）の指紋。``results.csv`` にも書く。

    Returns:
        str: 16 進 6 桁。

    Examples:
        >>> len(input_tag())  # doctest: +SKIP
        6
    """
    return fingerprint(TRAINING_INPUTS)


__all__ = [
    "ALPHA_GROUPS",
    "CORE_INPUTS",
    "PRICE_INPUTS",
    "TRAINING_INPUTS",
    "fingerprint",
    "input_tag",
    "list_files",
]
