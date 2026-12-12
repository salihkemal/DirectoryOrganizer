"""Tüm katmanların paylaştığı veri modelleri.

Bu dosya F1 subagent'ları için sözleşmedir. Alan eklemek serbest; mevcut alanları
yeniden adlandırmak veya silmek tüm sınıflandırıcıları bozar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class ItemKind(str, Enum):
    FILE = "file"            # tek dosya
    GROUP = "group"          # birlikte taşınması gereken dosyalar (png+txt, html+_files)
    DIRECTORY = "directory"  # tek birim olarak ele alınan klasör; içine girilmez


class DirKind(str, Enum):
    VENV = "venv"            # Python sanal ortamı (pyvenv.cfg)
    PROJECT = "project"      # kod projesi (README, CMakeLists, package.xml, .git ...)
    SDK = "sdk"              # derlenmiş kütüphaneler (.so, include/, lib/)
    FONT = "font"            # çoğunluğu .ttf/.otf
    MEDIA = "media"          # çoğunluğu görsel/video
    GENERIC = "generic"


# FileItem.flags içinde kullanılan sabit adlar
FLAG_SENSITIVE = "sensitive"            # kişisel veri (TC kimlik no vb.); LLM'e gitmez
FLAG_COPY_SUFFIX = "copy_suffix"        # adında " (1)" gibi tarayıcı kopya eki var
FLAG_CONTAINS_VENV = "contains_venv"    # klasörün içinde bir venv var; taşınınca bozulur
FLAG_CONTAINS_SYMLINKS = "contains_symlinks"
FLAG_MIME_MISMATCH = "mime_mismatch"    # libmagic ile uzantı farklı tür söylüyor
FLAG_SCANNED = "scanned"                # metin katmanı olmayan PDF; OCR gerekir
FLAG_DUPLICATE = "duplicate"            # aynı içerikli başka dosya var (bkz. duplicate_of)


@dataclass
class Extracted:
    """Dosyadan çıkarılan içerik ve metadata. Her alan boş olabilir."""

    mime: str | None = None          # gerçek içerik türü (uyuşmazlık düzeltilmiş)
    raw_mime: str | None = None      # libmagic'in ham çıktısı
    text: str = ""                   # ilk N karakter (settings.extract.max_text_chars)
    word_count: int = 0
    title: str | None = None         # PDF/HTML/Office başlığı
    page_count: int | None = None
    exif: dict[str, str] = field(default_factory=dict)        # Make, Model, DateTimeOriginal
    archive_members: list[str] = field(default_factory=list)  # zip/tar içi (açılmadan)
    errors: list[str] = field(default_factory=list)


@dataclass
class FileItem:
    """Sınıflandırılacak tek birim. Taşınırken `members` hep birlikte taşınır."""

    path: Path                       # birincil yol (grup için ana dosya)
    kind: ItemKind
    members: list[Path]              # birlikte taşınacak tüm yollar; path dahil
    size: int                        # bayt; klasör/grup için toplam
    mtime: float
    extension: str                   # küçük harf, noktasız; "tar.gz" gibi çok parçalı olabilir
    stem: str                        # uzantısız ad
    dir_kind: DirKind | None = None
    dir_markers: list[str] = field(default_factory=list)  # tespit edilen işaret dosyaları
    extracted: Extracted | None = None
    flags: set[str] = field(default_factory=set)
    sha256: str | None = None
    duplicate_of: Path | None = None

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def is_dir(self) -> bool:
        return self.kind == ItemKind.DIRECTORY


@dataclass
class Candidate:
    """Bir sınıflandırıcının önerisi."""

    target: Path          # hedef klasör (dosyanın kendisi değil); Context.is_allowed ile doğrulanır
    confidence: float     # 0..1
    reason: str           # insan okuyabilir gerekçe; loga ve bildirime yazılır
    source: str           # "rules" | "semantic" | "llm"
    new_folder: bool = False  # hedef henüz yok; izinli bir kökün altında oluşturulacak


class Action(str, Enum):
    MOVE = "move"        # otomatik taşı
    SUGGEST = "suggest"  # öneri kuyruğu; kullanıcı onaylar
    REVIEW = "review"    # _İncele klasörüne
    SKIP = "skip"        # dokunma


@dataclass
class Decision:
    item: FileItem
    action: Action
    target: Path | None = None
    chosen: Candidate | None = None
    candidates: list[Candidate] = field(default_factory=list)
    note: str = ""
