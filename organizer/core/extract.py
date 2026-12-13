"""Dosyalardan içerik ve metadata çıkarma.

Kurallar:
- İndirilen dosyalar güvenilmezdir. Arşivler asla açılmaz, sadece listelenir.
- Hiçbir fonksiyon istisna fırlatmaz; hatalar Extracted.errors'a yazılır.
- Harici araçlar (pdftotext, pdfinfo) zaman aşımıyla çağrılır.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

from organizer.core.config import ExtractSettings
from organizer.core.models import (
    FLAG_MIME_MISMATCH,
    FLAG_SCANNED,
    Extracted,
    FileItem,
    ItemKind,
)

try:
    import magic  # python-magic (libmagic)
except ImportError:  # pragma: no cover
    magic = None

TOOL_TIMEOUT = 20

COMPOUND_EXTENSIONS = ("tar.gz", "tar.bz2", "tar.xz", "tar.zst")

# Office Open XML: uzantı -> zip içinde bulunması gereken klasör ve doğru MIME
OOXML = {
    "docx": ("word/", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "pptx": ("ppt/", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    "xlsx": ("xl/", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
}
TEXT_EXTENSIONS = {
    "txt", "md", "py", "java", "c", "h", "cpp", "hpp", "js", "ts", "json", "yaml", "yml",
    "csv", "tsv", "xml", "launch", "sh", "rs", "go", "m", "tex", "ini", "cfg", "toml",
}
HTML_EXTENSIONS = {"html", "htm"}
IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "heic", "gif", "bmp", "tif", "tiff"}
ARCHIVE_EXTENSIONS = {"zip", "tar", "tgz", *COMPOUND_EXTENSIONS}
SCANNED_WORD_THRESHOLD = 5  # ilk sayfalarda bundan az kelime varsa "taranmış" say

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_WS_RE = re.compile(r"\s+")


def split_extension(name: str) -> tuple[str, str]:
    """'a.tar.gz' -> ('a', 'tar.gz'); 'Vize 1.pdf' -> ('Vize 1', 'pdf'); '.bashrc' -> ('.bashrc', '')."""
    lower = name.lower()
    for ext in COMPOUND_EXTENSIONS:
        if lower.endswith("." + ext) and len(name) > len(ext) + 1:
            return name[: -(len(ext) + 1)], ext
    p = Path(name)
    if p.suffix and p.stem:
        return p.stem, p.suffix[1:].lower()
    return name, ""


def detect_mime(path: Path) -> str | None:
    try:
        if magic is not None:
            return magic.from_file(str(path), mime=True)
        out = subprocess.run(
            ["file", "-b", "--mime-type", "--", str(path)],
            capture_output=True, text=True, timeout=TOOL_TIMEOUT,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _clip(text: str, limit: int) -> str:
    text = _WS_RE.sub(" ", text).strip()
    return text[:limit]


def _pdf(path: Path, ex: Extracted, cfg: ExtractSettings) -> None:
    if shutil.which("pdfinfo"):
        try:
            out = subprocess.run(
                ["pdfinfo", "--", str(path)], capture_output=True, text=True,
                timeout=TOOL_TIMEOUT, errors="replace",
            ).stdout
            for line in out.splitlines():
                key, _, val = line.partition(":")
                val = val.strip()
                if key == "Title" and val:
                    ex.title = val
                elif key == "Pages" and val.isdigit():
                    ex.page_count = int(val)
        except Exception as e:
            ex.errors.append(f"pdfinfo: {e}")
    if not shutil.which("pdftotext"):
        ex.errors.append("pdftotext bulunamadı (poppler-utils)")
        return
    try:
        out = subprocess.run(
            ["pdftotext", "-l", str(cfg.pdf_pages), "-enc", "UTF-8", "--", str(path), "-"],
            capture_output=True, text=True, timeout=TOOL_TIMEOUT, errors="replace",
        ).stdout
        ex.text = _clip(out, cfg.max_text_chars)
        ex.word_count = len(out.split())
    except Exception as e:
        ex.errors.append(f"pdftotext: {e}")


def _ocr_pdf(path: Path, ex: Extracted, cfg: ExtractSettings) -> None:
    """Taranmış PDF: metni OCR ile doldurur. FLAG_SCANNED kalır; OCR başarısızsa sessizce geçer."""
    from organizer.core.ocr import ocr_pdf

    text = ocr_pdf(path, cfg.pdf_pages)
    if text.strip():
        ex.text = _clip(text, cfg.max_text_chars)
        ex.word_count = len(text.split())


def _docx(path: Path, ex: Extracted, cfg: ExtractSettings) -> None:
    import docx  # python-docx

    d = docx.Document(str(path))
    ex.title = d.core_properties.title or None
    parts: list[str] = []
    total = 0
    for para in d.paragraphs:
        if para.text.strip():
            parts.append(para.text)
            total += len(para.text)
            if total > cfg.max_text_chars:
                break
    text = "\n".join(parts)
    ex.text = _clip(text, cfg.max_text_chars)
    ex.word_count = len(text.split())


def _pptx(path: Path, ex: Extracted, cfg: ExtractSettings) -> None:
    from pptx import Presentation

    prs = Presentation(str(path))
    ex.title = prs.core_properties.title or None
    ex.page_count = len(prs.slides)
    parts: list[str] = []
    total = 0
    for slide in prs.slides:
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text)
                total += len(shape.text_frame.text)
        if total > cfg.max_text_chars:
            break
    text = "\n".join(parts)
    ex.text = _clip(text, cfg.max_text_chars)
    ex.word_count = len(text.split())


def _html(path: Path, ex: Extracted, cfg: ExtractSettings) -> None:
    with path.open("rb") as f:
        raw = f.read(cfg.max_text_chars * 20).decode("utf-8", errors="replace")
    m = _TITLE_RE.search(raw)
    if m:
        ex.title = _clip(html.unescape(m.group(1)), 300) or None
    body = html.unescape(_TAG_RE.sub(" ", _SCRIPT_RE.sub(" ", raw)))
    ex.text = _clip(body, cfg.max_text_chars)
    ex.word_count = len(ex.text.split())


def _text(path: Path, ex: Extracted, cfg: ExtractSettings) -> None:
    with path.open("rb") as f:
        raw = f.read(cfg.max_text_chars * 4).decode("utf-8", errors="replace")
    ex.text = _clip(raw, cfg.max_text_chars)
    ex.word_count = len(ex.text.split())


def _image(path: Path, ex: Extracted) -> None:
    from PIL import Image

    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(0x8769)  # Exif IFD: DateTimeOriginal burada
        for tag, key in ((271, "Make"), (272, "Model"), (306, "DateTime")):
            if exif.get(tag):
                ex.exif[key] = str(exif.get(tag)).strip("\x00 ")
        if sub.get(36867):
            ex.exif["DateTimeOriginal"] = str(sub.get(36867)).strip("\x00 ")
        ex.exif["Size"] = f"{im.width}x{im.height}"


def _archive(path: Path, ext: str, ex: Extracted, limit: int = 300) -> None:
    if ext == "zip" or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            ex.archive_members = [i.filename for i in z.infolist()[:limit]]
    else:
        with tarfile.open(path) as t:
            ex.archive_members = [m.name for _, m in zip(range(limit), t)]


def _fix_ooxml_mime(path: Path, ext: str, ex: Extracted, item: FileItem) -> None:
    """libmagic bazen .pptx/.docx'i application/zip der. Zip içine bakıp düzelt."""
    if ext not in OOXML or ex.raw_mime == OOXML[ext][1]:
        return
    folder, real_mime = OOXML[ext]
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        if "[Content_Types].xml" in names and any(n.startswith(folder) for n in names):
            ex.mime = real_mime
            return
    except Exception:
        pass
    item.flags.add(FLAG_MIME_MISMATCH)


def extract(item: FileItem, cfg: ExtractSettings) -> Extracted:
    """FileItem için Extracted üretir ve item.extracted'a da yazar. Klasörler için minimal."""
    ex = Extracted()
    item.extracted = ex
    if item.kind == ItemKind.DIRECTORY:
        ex.mime = "inode/directory"
        return ex

    path = item.path
    ext = item.extension
    ex.raw_mime = detect_mime(path)
    ex.mime = ex.raw_mime
    _fix_ooxml_mime(path, ext, ex, item)

    mime = ex.mime or ""
    parseable = ext in {"docx", "pptx", *HTML_EXTENSIONS, *TEXT_EXTENSIONS} or mime.startswith("text/")
    if parseable and path.stat().st_size > cfg.max_parse_bytes:
        ex.errors.append("dosya çok büyük; içerik okunmadı")
        return ex

    try:
        if ext == "pdf" or mime == "application/pdf":
            _pdf(path, ex, cfg)
            if ex.word_count < SCANNED_WORD_THRESHOLD:
                item.flags.add(FLAG_SCANNED)
                if cfg.ocr:
                    _ocr_pdf(path, ex, cfg)
        elif ext == "docx":
            _docx(path, ex, cfg)
        elif ext == "pptx":
            _pptx(path, ex, cfg)
        elif ext in HTML_EXTENSIONS or mime == "text/html":
            _html(path, ex, cfg)
        elif ext in IMAGE_EXTENSIONS or mime.startswith("image/"):
            _image(path, ex)
        elif ext in ARCHIVE_EXTENSIONS or mime in {"application/zip", "application/x-tar", "application/gzip"}:
            _archive(path, ext, ex)
        elif ext in TEXT_EXTENSIONS or mime.startswith("text/"):
            _text(path, ex, cfg)
    except Exception as e:  # bozuk/şifreli dosya vb.
        ex.errors.append(f"{type(e).__name__}: {e}")
    return ex
