from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from main import Engine, Fixer, load_constitution


@pytest.fixture
def rules_path() -> Path:
    return Path(__file__).resolve().parent.parent / "code" / "rules.yml"


@pytest.fixture
def rules_json_path(tmp_path: Path, rules_path: Path) -> Path:
    raw = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


@pytest.fixture
def shipped_engine_fixer(rules_path: Path) -> tuple[Engine, Fixer]:
    rules = load_constitution(rules_path)
    return Engine(rules), Fixer(rules)
