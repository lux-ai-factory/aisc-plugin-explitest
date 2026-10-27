"""Shared fixtures + auto-regeneration of generated test fixtures.

``tests/generate_files.py`` deterministically derives each case's inputs into
``tests/files/<case>/``. If the fixtures are missing (fresh clone), regenerate
them at import time so no test is skipped.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests import generate_files


def _ensure_fixtures() -> None:
    """Regenerate tests/files/<case>/ fixtures when they are missing."""
    if not generate_files.FILES.exists() or not any(generate_files.FILES.iterdir()):
        generate_files.main()


_ensure_fixtures()

CASES = sorted(c.name for c in generate_files.FILES.iterdir() if c.is_dir())


def load_case(case: str) -> dict[str, Any]:
    """Load a generated case folder (model, datasets, datashape, config)."""
    folder = generate_files.FILES / case
    return {
        "config": json.loads((folder / "config.json").read_text()),
        "datashape": json.loads((folder / "datashape.json").read_text()),
        "model": (folder / "model.onnx").read_bytes(),
        "train": (folder / "train.csv").read_bytes(),
        "test": (folder / "test.csv").read_bytes(),
    }


@pytest.fixture
def plugin() -> Any:
    from explitest_plugin import ExpliTestPlugin

    return ExpliTestPlugin()
