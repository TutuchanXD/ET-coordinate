from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def root_dir() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def data_dir(root_dir: Path) -> Path:
    return root_dir / "data"


@pytest.fixture(scope="session")
def registry(data_dir: Path):
    from et_coord import load_registry

    return load_registry(data_dir)


@pytest.fixture(scope="session")
def transformer(registry):
    from et_coord import Transformer

    return Transformer(registry)
