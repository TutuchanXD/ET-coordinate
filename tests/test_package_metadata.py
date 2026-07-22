from __future__ import annotations

import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_project_version_marks_semantic_registry_identity_release() -> None:
    payload = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert payload["project"]["version"] == "0.1.2"
