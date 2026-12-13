"""settings.yaml ve rules.yaml yükleme.

Yapılandırma klasörü şu sırayla aranır:
1. --config-dir argümanı
2. $ORGANIZER_CONFIG_DIR
3. ~/.config/directory-organizer/ (içinde settings.yaml varsa)
4. depodaki config/ klasörü
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
USER_CONFIG_DIR = Path.home() / ".config" / "directory-organizer"


class ConfigError(ValueError):
    pass


def expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p)))).absolute()


@dataclass
class Target:
    """İzinli bir hedef klasör.

    children_are_targets=True ise bu klasörün alt klasörleri de (henüz yoksa
    oluşturulacak olanlar dahil) geçerli hedeftir. Örn. ~/Documents/Okul/<DERS>.
    """

    path: Path
    label: str
    children_are_targets: bool = False
    description: str = ""


@dataclass
class Thresholds:
    auto_move: float = 0.85
    suggest: float = 0.50


@dataclass
class WatcherSettings:
    stable_seconds: float = 5.0
    settle_seconds: float = 30.0
    poll_seconds: float = 5.0      # watcher klasöre bu aralıkla bakar (sadece stat; ucuz)
    ignore_suffixes: list[str] = field(
        default_factory=lambda: [".crdownload", ".part", ".tmp", ".download", ".opdownload"]
    )


@dataclass
class ExtractSettings:
    max_text_chars: int = 6000
    pdf_pages: int = 2
    max_parse_bytes: int = 64 * 1024 * 1024   # bundan büyük office/text dosyası parse edilmez
    hash_max_bytes: int = 1024 * 1024 * 1024  # bundan büyük dosyanın hash'i alınmaz
    dir_scan_limit: int = 5000                # klasör türü tespitinde bakılacak en fazla öğe
    ocr: bool = True                          # taranmış PDF'lerde metni tesseract ile çıkar


@dataclass
class Settings:
    watch_dir: Path
    review_dir: Path
    journal_path: Path
    targets: list[Target]
    thresholds: Thresholds = field(default_factory=Thresholds)
    watcher: WatcherSettings = field(default_factory=WatcherSettings)
    extract: ExtractSettings = field(default_factory=ExtractSettings)
    classifiers: list[str] = field(default_factory=lambda: ["rules"])
    # Her sınıflandırıcının kendi ayar bölümü; şemasını sınıflandırıcı kendisi doğrular.
    classifier_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    rules: dict[str, Any] = field(default_factory=dict)  # rules.yaml ham içeriği
    config_dir: Path | None = None


def find_config_dir(explicit: str | Path | None = None) -> Path:
    if explicit:
        return expand(explicit)
    env = os.environ.get("ORGANIZER_CONFIG_DIR")
    if env:
        return expand(env)
    if (USER_CONFIG_DIR / "settings.yaml").exists():
        return USER_CONFIG_DIR
    return REPO_CONFIG_DIR


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: en üst seviye bir sözlük olmalı")
    return data


def _dataclass_from(cls, data: dict[str, Any] | None, section: str):
    data = data or {}
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"settings.{section}: bilinmeyen alan(lar): {', '.join(sorted(unknown))}")
    return cls(**data)


def load_settings(config_dir: str | Path | None = None) -> Settings:
    cdir = find_config_dir(config_dir)
    raw = _load_yaml(cdir / "settings.yaml")
    if not raw:
        raise ConfigError(f"{cdir / 'settings.yaml'} bulunamadı veya boş")

    watch_dir = expand(raw.get("watch_dir", "~/Downloads"))
    targets: list[Target] = []
    for i, t in enumerate(raw.get("targets") or []):
        if "path" not in t:
            raise ConfigError(f"targets[{i}]: 'path' zorunlu")
        targets.append(
            Target(
                path=expand(t["path"]),
                label=t.get("label") or Path(t["path"]).name,
                children_are_targets=bool(t.get("children_are_targets", False)),
                description=t.get("description", ""),
            )
        )
    if not targets:
        raise ConfigError("settings.targets: en az bir hedef klasör tanımlanmalı")
    for t in targets:
        if t.path == watch_dir:
            raise ConfigError(f"hedef klasör izlenen klasörle aynı olamaz: {t.path}")

    known_top = {
        "watch_dir", "review_dir", "journal_path", "targets", "thresholds",
        "watcher", "extract", "classifiers",
    }
    classifier_settings = {k: v for k, v in raw.items() if k not in known_top and isinstance(v, dict)}

    thresholds = _dataclass_from(Thresholds, raw.get("thresholds"), "thresholds")
    if not 0 <= thresholds.suggest <= thresholds.auto_move <= 1:
        raise ConfigError("thresholds: 0 <= suggest <= auto_move <= 1 olmalı")

    return Settings(
        watch_dir=watch_dir,
        review_dir=expand(raw.get("review_dir", watch_dir / "_İncele")),
        journal_path=expand(
            raw.get("journal_path", "~/.local/share/directory-organizer/journal.sqlite3")
        ),
        targets=targets,
        thresholds=thresholds,
        watcher=_dataclass_from(WatcherSettings, raw.get("watcher"), "watcher"),
        extract=_dataclass_from(ExtractSettings, raw.get("extract"), "extract"),
        classifiers=list(raw.get("classifiers") or []),
        classifier_settings=classifier_settings,
        rules=_load_yaml(cdir / "rules.yaml"),
        config_dir=cdir,
    )
