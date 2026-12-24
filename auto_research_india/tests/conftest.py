"""auto_research_india のテスト設定（プロジェクトのルートを import パスに入れる）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_configure(config: pytest.Config) -> None:
    """``slow`` マーカー（実データを読むテスト）を登録する。

    Args:
        config (pytest.Config): pytest の設定。

    Returns:
        None
    """
    config.addinivalue_line("markers", "slow: 実データを読む遅いテスト")
