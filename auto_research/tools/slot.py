"""重い計算の同時実行数を絞って、コマンドを実行する。

ワークフローで複数のトライを並行して作るとき、学習（LightGBM は 10 スレッド）や評価の並列プロセスが
重なると、10 コア・32GB の手元の環境では遅くなり、メモリも足りなくなる。このモジュールは
``cache/slot{i}.lock`` のどれか 1 つを取れるまで待ってから、コマンドを実行する。

使い方::

    uv run python -m auto_research.tools.slot -- python -m auto_research.t024_x.run
    uv run python -m auto_research.tools.slot --lock ml -- python -m auto_research.t027_x.run

``--`` の後の ``python`` は、このモジュールを動かしている Python（``sys.executable``）に置き換える。
``--lock NAME`` を付けると、スロットを取る前に ``cache/NAME.lock`` を排他的に取る（同じ名前のジョブは
1 つずつしか走らない。LightGBM を 10 スレッドで回す学習のジョブは ``--lock ml`` で直列にする）。
待ち始め・開始・終了の時刻を標準エラーに出す。終了コードはコマンドのものをそのまま返す。

Examples:
    >>> parse_command(["--", "python", "-m", "x"])[0] == sys.executable
    True
    >>> parse_lock(["--lock", "ml", "--", "python"])
    'ml'
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from typing import IO

from auto_research.common import config

#: 同時に走らせる重い計算の数（環境変数 ``AUTO_RESEARCH_SLOTS`` で変えられる）
N_SLOTS: int = int(os.environ.get("AUTO_RESEARCH_SLOTS", "2"))
#: 空きを確かめる間隔（秒）
POLL_SECONDS: float = 5.0


def parse_command(argv: list[str]) -> list[str]:
    """``--`` の後ろを実行するコマンドとして取り出す（先頭の ``python`` は今の Python に置き換える）。

    Args:
        argv (list[str]): ``sys.argv[1:]``。

    Returns:
        list[str]: 実行するコマンド。

    Raises:
        SystemExit: ``--`` の後ろが空のとき。

    Examples:
        >>> parse_command(["--", "echo", "hi"])
        ['echo', 'hi']
    """
    cmd = argv[argv.index("--") + 1 :] if "--" in argv else list(argv)
    if not cmd:
        raise SystemExit("usage: python -m auto_research.tools.slot -- <command>")
    if cmd[0] in ("python", "python3"):
        cmd = [sys.executable, *cmd[1:]]
    return cmd


def parse_lock(argv: list[str]) -> str | None:
    """``--`` より前にある ``--lock NAME`` の名前を取り出す。

    Args:
        argv (list[str]): ``sys.argv[1:]``。

    Returns:
        str | None: ロックの名前（無ければ ``None``）。

    Raises:
        SystemExit: ``--lock`` の後ろに名前が無いとき。

    Examples:
        >>> parse_lock(["--", "python", "--lock", "x"]) is None
        True
    """
    head = argv[: argv.index("--")] if "--" in argv else []
    if "--lock" not in head:
        return None
    k = head.index("--lock")
    if k + 1 >= len(head):
        raise SystemExit(
            "usage: python -m auto_research.tools.slot --lock NAME -- <command>"
        )
    return head[k + 1]


def acquire_named(name: str) -> IO[str]:
    """名前付きのロック ``cache/NAME.lock`` を取るまで待つ。

    Args:
        name (str): ロックの名前（英数字と ``_``）。

    Returns:
        IO[str]: ロックを持っているファイル（閉じるとロックが外れる）。

    Raises:
        ValueError: 名前に使えない文字があるとき。

    Examples:
        >>> fh = acquire_named("ml")  # doctest: +SKIP
    """
    if not name.replace("_", "").isalnum():
        raise ValueError(name)
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(config.CACHE_DIR / f"{name}.lock", "w")  # noqa: SIM115 - ロックを持ち続けるため閉じない
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def acquire(n_slots: int = N_SLOTS) -> IO[str]:
    """空いているスロットのロックを取るまで待つ。

    Args:
        n_slots (int): スロットの数。

    Returns:
        IO[str]: ロックを持っているファイル（閉じるとロックが外れる）。

    Examples:
        >>> fh = acquire(1)  # doctest: +SKIP
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(n_slots):
            fh = open(config.CACHE_DIR / f"slot{i}.lock", "w")  # noqa: SIM115 - 同上
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            return fh
        time.sleep(POLL_SECONDS)


def main(argv: list[str] | None = None) -> int:
    """スロットを取ってからコマンドを実行し、その終了コードを返す。

    Args:
        argv (list[str] | None): 引数（``None`` なら ``sys.argv[1:]``）。

    Returns:
        int: コマンドの終了コード。
    """
    args = sys.argv[1:] if argv is None else argv
    cmd = parse_command(args)
    lock = parse_lock(args)
    t0 = time.time()
    print(f"[slot] waiting: {' '.join(cmd)}", file=sys.stderr, flush=True)
    named = acquire_named(lock) if lock else None
    if named is not None:
        print(
            f"[slot] got lock {lock} after {time.time() - t0:.0f}s",
            file=sys.stderr,
            flush=True,
        )
    fh = acquire()
    try:
        print(
            f"[slot] start after {time.time() - t0:.0f}s", file=sys.stderr, flush=True
        )
        t1 = time.time()
        rc = subprocess.call(cmd)
        print(
            f"[slot] done rc={rc} in {time.time() - t1:.0f}s",
            file=sys.stderr,
            flush=True,
        )
        return rc
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()
        if named is not None:
            fcntl.flock(named, fcntl.LOCK_UN)
            named.close()


if __name__ == "__main__":
    raise SystemExit(main())
