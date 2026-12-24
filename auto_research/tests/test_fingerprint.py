"""入力ファイルの指紋のテスト。"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from auto_research.common import config, data, features, ml, signals
from auto_research.common import fingerprint as fp


@pytest.fixture(autouse=True)
def _clear() -> None:
    """同じプロセスの中の記憶を消す（テストごとに読み直させる）。"""
    fp.fingerprint.cache_clear()


def _make(root: Path) -> tuple[Path, ...]:
    """月次ファイルを 2 つ持つフォルダを作る。"""
    (root / "a").mkdir()
    (root / "a" / "202001.dat").write_text("x 1\n")
    (root / "a" / "202002.dat").write_text("x 2\n")
    return (root / "a",)


def test_changes_with_content_add_and_delete(tmp_path: Path) -> None:
    """中身の変更・追加・削除のどれでも指紋が変わる（大きさが同じ変更も）。"""
    paths = _make(tmp_path)
    seen = [fp.fingerprint(paths, memo=None)]
    for act in (
        lambda: (tmp_path / "a" / "202002.dat").write_text("x 9\n"),
        lambda: (tmp_path / "a" / "202003.dat").write_text("x 3\n"),
        lambda: (tmp_path / "a" / "202001.dat").unlink(),
    ):
        act()
        fp.fingerprint.cache_clear()
        seen.append(fp.fingerprint(paths, memo=None))
    assert len(set(seen)) == 4


def test_touch_only_keeps_fingerprint(tmp_path: Path) -> None:
    """更新時刻だけが変わっても、中身が同じなら同じ指紋になる。"""
    paths = _make(tmp_path)
    memo = tmp_path / "memo.json"
    before = fp.fingerprint(paths, memo)
    os.utime(tmp_path / "a" / "202001.dat", (1, 1))
    fp.fingerprint.cache_clear()
    assert fp.fingerprint(paths, memo) == before
    assert len(fp._load_memo(memo)) == 2


def test_memo_is_used(tmp_path: Path) -> None:
    """パス・大きさ・更新時刻が同じなら、前回の結果を使う。"""
    paths = _make(tmp_path)
    memo = tmp_path / "memo.json"
    fp.fingerprint(paths, memo)
    key = next(iter(fp._load_memo(memo)))
    memo.write_text(json.dumps({key: "ffffff"}))
    fp.fingerprint.cache_clear()
    assert fp.fingerprint(paths, memo) == "ffffff"


def test_ignores_other_files(tmp_path: Path) -> None:
    """README などデータでないファイルは指紋に入れない。"""
    paths = _make(tmp_path)
    before = fp.fingerprint(paths, memo=None)
    (tmp_path / "a" / "README.md").write_text("説明")
    (tmp_path / "a" / ".DS_Store").write_text("x")
    fp.fingerprint.cache_clear()
    assert fp.fingerprint(paths, memo=None) == before


def test_cache_names_follow_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """入力データの指紋が変われば、学習スコア・価格の特徴量・ファクターのキャッシュの名前も変わる。"""
    from auto_research.t007_ml_walkforward.run import score_path

    names = []
    for tag in ("aaaaaa", "bbbbbb"):
        monkeypatch.setattr(ml, "input_tag", lambda tag=tag: tag)
        monkeypatch.setattr(features, "fingerprint", lambda _, tag=tag: tag)
        monkeypatch.setattr(data, "fingerprint", lambda _, tag=tag: tag)
        names.append(
            (
                ml.code_hash(),
                features._code_hash(),
                data._core_cache_path().name,
                score_path("main", "sealed").name,
            )
        )
    assert all(a != b for a, b in zip(*names, strict=True))


def test_every_group_read_is_fingerprinted() -> None:
    """コードが読む ``alpha`` のグループは、すべて指紋の対象に入っている（入力の足し忘れを防ぐ）。"""
    used = set(signals.FULL_GROUPS) | set(signals.LATE_GROUPS)
    for f in config.AR_DIR.rglob("*.py"):
        if "cache" in f.parts or "tests" in f.parts:
            continue
        text = f.read_text(encoding="utf-8")
        used |= set(re.findall(r"""\balpha\(\s*f?["'](\w+)/""", text))
    used |= {"holding_age", "hc"}  # t007.extra_signals が変数で渡すグループ
    assert used <= set(fp.ALPHA_GROUPS), used - set(fp.ALPHA_GROUPS)
    missing = [str(p) for p in fp.TRAINING_INPUTS if not p.exists()]
    assert not missing, missing
