"""İzlenen klasörü taşınabilir birimlere (FileItem) ayırır.

- Sadece en üst seviyeye bakılır. Klasörler tek birimdir; içleri ayrı ayrı taşınmaz.
- Birlikte gitmesi gerekenler gruplanır: `X.html` + `X_files/`, `frame.png` + `frame.txt`.
- Yarım indirmeler, gizli dosyalar, symlink'ler ve _İncele klasörü atlanır.
- Aynı içerikli dosyalar (sha256) işaretlenir.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from organizer.core.config import Settings
from organizer.core.extract import IMAGE_EXTENSIONS, split_extension
from organizer.core.models import (
    FLAG_CONTAINS_SYMLINKS,
    FLAG_CONTAINS_VENV,
    FLAG_COPY_SUFFIX,
    FLAG_DUPLICATE,
    DirKind,
    FileItem,
    ItemKind,
)
from organizer.core.textnorm import strip_copy_suffix

SIDECAR_EXTENSIONS = {"txt", "json", "xml", "xmp", "srt", "vtt", "aae"}
SIDECAR_PRIMARY_EXTENSIONS = IMAGE_EXTENSIONS | {"mp4", "mkv", "mov", "webm", "pdf", "wav", "mp3"}
HTML_EXTENSIONS = ("html", "htm")

PROJECT_MARKERS = {
    ".git", "CMakeLists.txt", "package.xml", "setup.py", "pyproject.toml", "Makefile",
    "package.json", "Cargo.toml", "go.mod", "pom.xml", "build.gradle", "colcon.pkg",
    "platformio.ini",
}
# Sadece kayda geçen (türü değiştirmeyen) işaret dosyaları; rules.yaml yönlendirmeleri için
INFO_MARKERS = {"index.theme", "cursor.theme", "gtk.css", "gtkrc"}
FONT_EXTENSIONS = {"ttf", "otf", "woff", "woff2"}
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | {"mp4", "mkv", "mov", "webm", "mp3", "wav", "flac"}


@dataclass
class ScanResult:
    items: list[FileItem]
    skipped: list[tuple[Path, str]] = field(default_factory=list)  # (yol, sebep)


def _is_partial(name: str, suffixes: list[str]) -> bool:
    lower = name.lower()
    return any(lower.endswith(s) for s in suffixes)


def _classify_dir(path: Path, limit: int) -> tuple[DirKind, list[str], set[str], int]:
    """Klasörün türünü, işaretlerini, bayraklarını ve toplam boyutunu döndürür.

    Symlink'ler takip edilmez. En fazla `limit` öğeye bakılır.
    """
    markers: set[str] = set()
    flags: set[str] = set()
    ext_counts: dict[str, int] = defaultdict(int)
    files = 0
    so_count = 0
    seen = 0
    root_venv = (path / "pyvenv.cfg").exists()

    root_entries = [e.name for e in os.scandir(path)] if path.is_dir() else []
    if "include" in root_entries and "lib" in root_entries:
        markers.add("include+lib")
    for n in root_entries:
        if n.upper().startswith("README"):
            markers.add("README")
        if n == "__MACOSX":
            markers.add("__MACOSX")
    # Zip açılınca oluşan iç içe aynı adlı klasör: X/X/...
    if len(root_entries) == 1 and root_entries[0] == path.name:
        markers.add("nested_same_name")

    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        if seen >= limit:
            markers.add(f"scan_limit_{limit}")
            break
        if "pyvenv.cfg" in filenames:
            flags.add(FLAG_CONTAINS_VENV)
            markers.add("pyvenv.cfg")
        for d in list(dirnames):
            full = os.path.join(dirpath, d)
            if os.path.islink(full):
                flags.add(FLAG_CONTAINS_SYMLINKS)
            if d in PROJECT_MARKERS:
                markers.add(d)
            # venv/.git içini sayma: türü bozar ve yavaştır
            if d in {".git", "node_modules", "__pycache__"} or os.path.exists(
                os.path.join(full, "pyvenv.cfg")
            ):
                if os.path.exists(os.path.join(full, "pyvenv.cfg")):
                    flags.add(FLAG_CONTAINS_VENV)
                    markers.add("pyvenv.cfg")
                dirnames.remove(d)
        for f in filenames:
            seen += 1
            full = os.path.join(dirpath, f)
            if os.path.islink(full):
                flags.add(FLAG_CONTAINS_SYMLINKS)
                continue
            files += 1
            if f in PROJECT_MARKERS or f in INFO_MARKERS:
                markers.add(f)
            _, ext = split_extension(f)
            ext_counts[ext] += 1
            if ext == "so" or ".so." in f:
                so_count += 1

    font_ratio = sum(ext_counts[e] for e in FONT_EXTENSIONS) / files if files else 0
    media_ratio = sum(ext_counts[e] for e in MEDIA_EXTENSIONS) / files if files else 0

    if root_venv:
        kind = DirKind.VENV
    elif so_count >= 3 or ("include+lib" in markers and so_count >= 1):
        kind = DirKind.SDK
    elif markers & (PROJECT_MARKERS | {"README", "pyvenv.cfg"}):
        kind = DirKind.PROJECT
    elif font_ratio >= 0.5:
        kind = DirKind.FONT
    elif media_ratio >= 0.7:
        kind = DirKind.MEDIA
    else:
        kind = DirKind.GENERIC
    if so_count:
        markers.add(f".so x{so_count}")
    return kind, sorted(markers), flags, _tree_size(path, limit * 20)


def _tree_size(path: Path, limit: int) -> int:
    """Klasörün toplam boyutu (venv dahil, symlink'ler hariç). limit öğeden sonra durur."""
    total = 0
    seen = 0
    for dirpath, _, filenames in os.walk(path, followlinks=False):
        for f in filenames:
            seen += 1
            if seen > limit:
                return total
            try:
                st = os.lstat(os.path.join(dirpath, f))
            except OSError:
                continue
            if not os.path.islink(os.path.join(dirpath, f)):
                total += st.st_size
    return total


def _sha256(path: Path, max_bytes: int) -> str | None:
    try:
        if path.stat().st_size > max_bytes:
            return None
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _mark_duplicates(items: list[FileItem], max_bytes: int) -> None:
    """Aynı boyutlu dosyaların hash'ini alır; en eski olan asıl, diğerleri duplikat."""
    by_size: dict[int, list[FileItem]] = defaultdict(list)
    for it in items:
        if it.kind == ItemKind.FILE and it.size > 0:
            by_size[it.size].append(it)
    for same in by_size.values():
        if len(same) < 2:
            continue
        by_hash: dict[str, list[FileItem]] = defaultdict(list)
        for it in same:
            it.sha256 = _sha256(it.path, max_bytes)
            if it.sha256:
                by_hash[it.sha256].append(it)
        for group in by_hash.values():
            if len(group) < 2:
                continue
            group.sort(key=lambda i: (i.mtime, len(i.name)))
            for dup in group[1:]:
                dup.flags.add(FLAG_DUPLICATE)
                dup.duplicate_of = group[0].path


def scan(
    watch_dir: Path,
    settings: Settings,
    *,
    settle: bool = False,
    now: float | None = None,
    names: set[str] | None = None,
) -> ScanResult:
    """watch_dir'in üst seviyesini FileItem'lara ayırır.

    settle=True ise son `watcher.settle_seconds` içinde değişmiş öğeler atlanır.
    names verilirse gruplama tüm klasöre göre yapılır ama sadece bu adlardaki öğeler
    (ve onların yan dosyaları) döndürülür; watcher pahalı klasör taramasını yeni
    öğelerle sınırlamak için kullanır.
    """
    now = now or time.time()
    result = ScanResult(items=[])
    suffixes = [s.lower() for s in settings.watcher.ignore_suffixes]
    entries = sorted(watch_dir.iterdir(), key=lambda p: p.name)
    all_names = {p.name for p in entries}

    # Yarım indirmelerin hedef adları da atlanır: "x.pdf.crdownload" varken "x.pdf" dokunulmaz.
    partial_targets = set()
    for p in entries:
        for s in suffixes:
            if p.name.lower().endswith(s):
                partial_targets.add(p.name[: -len(s)])

    claimed: set[str] = set()
    html_companions: dict[str, Path] = {}
    for p in entries:
        stem, ext = split_extension(p.name)
        if p.is_file() and ext in HTML_EXTENSIONS:
            for cand in (f"{stem}_files", f"{stem}-Dateien", f"{stem}_dosyalar"):
                if cand in all_names and (watch_dir / cand).is_dir():
                    html_companions[p.name] = watch_dir / cand
                    claimed.add(cand)

    # Yan dosyalar: aynı stem'e sahip birincil + sidecar
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for p in entries:
        if p.is_file() and not p.is_symlink():
            by_stem[split_extension(p.name)[0]].append(p)
    sidecars_of: dict[str, list[Path]] = {}
    for stem, paths in by_stem.items():
        if len(paths) < 2:
            continue
        primaries = [p for p in paths if split_extension(p.name)[1] in SIDECAR_PRIMARY_EXTENSIONS]
        sides = [p for p in paths if split_extension(p.name)[1] in SIDECAR_EXTENSIONS]
        if len(primaries) == 1 and sides:
            sidecars_of[primaries[0].name] = sides
            claimed.update(s.name for s in sides)

    for p in entries:
        name = p.name
        if name in claimed:
            continue
        if names is not None and name not in names:
            continue
        if name.startswith("."):
            result.skipped.append((p, "gizli"))
            continue
        if p.absolute() == settings.review_dir:
            result.skipped.append((p, "inceleme klasörü"))
            continue
        if p.is_symlink():
            result.skipped.append((p, "symlink"))
            continue
        if _is_partial(name, suffixes) or name in partial_targets:
            result.skipped.append((p, "indirme sürüyor"))
            continue
        try:
            st = p.stat()
        except OSError as e:
            result.skipped.append((p, f"okunamadı: {e}"))
            continue
        if settle and now - st.st_mtime < settings.watcher.settle_seconds:
            result.skipped.append((p, "yeni değişti; bekleniyor"))
            continue

        stem, ext = split_extension(name)
        if p.is_dir():
            kind, markers, flags, size = _classify_dir(p, settings.extract.dir_scan_limit)
            item = FileItem(
                path=p, kind=ItemKind.DIRECTORY, members=[p], size=size, mtime=st.st_mtime,
                extension="", stem=name, dir_kind=kind, dir_markers=markers, flags=flags,
            )
        else:
            members = [p]
            size = st.st_size
            if name in html_companions:
                comp = html_companions[name]
                members.append(comp)
                size += _classify_dir(comp, settings.extract.dir_scan_limit)[3]
            members.extend(sidecars_of.get(name, []))
            size += sum(s.stat().st_size for s in sidecars_of.get(name, []))
            item = FileItem(
                path=p,
                kind=ItemKind.GROUP if len(members) > 1 else ItemKind.FILE,
                members=members, size=size, mtime=st.st_mtime, extension=ext, stem=stem,
            )
        if strip_copy_suffix(item.stem)[1] is not None:
            item.flags.add(FLAG_COPY_SUFFIX)
        result.items.append(item)

    _mark_duplicates(result.items, settings.extract.hash_max_bytes)
    return result
