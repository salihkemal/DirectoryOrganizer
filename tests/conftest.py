from __future__ import annotations

from pathlib import Path

import pytest

from organizer.classifiers.base import Context
from organizer.core.config import Settings, Target


@pytest.fixture
def home(tmp_path: Path) -> Path:
    """Sahte ev dizini: Downloads + hedef kökler."""
    for d in ("Downloads", "Documents/Okul", "Documents/Belgeler", "Pictures/WhatsApp", "Projeler"):
        (tmp_path / d).mkdir(parents=True)
    return tmp_path


@pytest.fixture
def settings(home: Path) -> Settings:
    return Settings(
        watch_dir=home / "Downloads",
        review_dir=home / "Downloads" / "_İncele",
        journal_path=home / "journal.sqlite3",
        targets=[
            Target(home / "Documents/Okul", "Okul", children_are_targets=True),
            Target(home / "Documents/Belgeler", "Belgeler"),
            Target(home / "Pictures/WhatsApp", "WhatsApp", children_are_targets=True),
            Target(home / "Projeler", "Projeler", children_are_targets=True),
        ],
        classifiers=[],
    )


@pytest.fixture
def ctx(settings: Settings) -> Context:
    return Context(settings=settings)


def write(path: Path, data: bytes | str = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    path.write_bytes(data)
    return path
