"""OCR modülü ve extract() içindeki taranmış PDF kancası."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from organizer.core import ocr
from organizer.core.config import ExtractSettings
from organizer.core.extract import extract
from organizer.core.models import FLAG_SCANNED, FileItem, ItemKind

needs_tesseract = pytest.mark.skipif(
    not (shutil.which("tesseract") and shutil.which("pdftoppm")),
    reason="tesseract/pdftoppm kurulu değil",
)

WORDS = "MERHABA DUNYA OPTIMIZASYON"


def _text_image(path: Path, text: str = WORDS) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (1400, 260), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 90), text, fill="black", font=ImageFont.load_default(size=64))
    im.save(path)
    return path


def _scanned_pdf(path: Path) -> Path:
    """Metin katmanı olmayan (sadece görüntü) PDF."""
    from PIL import Image

    img = _text_image(path.with_suffix(".png"))
    Image.open(img).convert("RGB").save(path, "PDF", resolution=150)
    img.unlink()
    return path


def _item(path: Path) -> FileItem:
    st = path.stat()
    return FileItem(path=path, kind=ItemKind.FILE, members=[path], size=st.st_size,
                    mtime=st.st_mtime, extension=path.suffix[1:], stem=path.stem)


@needs_tesseract
def test_ocr_image_reads_text(tmp_path):
    out = ocr.ocr_image(_text_image(tmp_path / "a.png"))
    assert "MERHABA" in out and "OPTIMIZASYON" in out


@needs_tesseract
def test_ocr_pdf_reads_text(tmp_path):
    out = ocr.ocr_pdf(_scanned_pdf(tmp_path / "scan.pdf"), pages=1)
    assert "MERHABA" in out


@needs_tesseract
def test_render_pdf_page(tmp_path):
    png = tmp_path / "page.png"
    assert ocr.render_pdf_page(_scanned_pdf(tmp_path / "s.pdf"), png)
    assert png.is_file()
    assert not ocr.render_pdf_page(tmp_path / "missing.pdf", tmp_path / "x.png")


def test_never_raises_on_bad_input(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    assert ocr.ocr_pdf(bad) == ""
    assert ocr.ocr_pdf(tmp_path / "missing.pdf") == ""
    assert ocr.ocr_image(tmp_path / "missing.png") == ""
    junk = tmp_path / "junk.jpg"
    junk.write_bytes(b"\xff\xd8garbage")
    assert ocr.ocr_image(junk) == ""


@needs_tesseract
def test_timeout_returns_empty(tmp_path, monkeypatch):
    img = _text_image(tmp_path / "a.png")
    real_run = subprocess.run

    def slow(cmd, *a, **kw):
        if cmd[0] == "tesseract" and "--list-langs" not in cmd:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(ocr.subprocess, "run", slow)
    assert ocr.ocr_image(img) == ""


def test_missing_tesseract(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    assert ocr.ocr_image(tmp_path / "a.png") == ""
    assert ocr.ocr_pdf(tmp_path / "a.pdf") == ""


@needs_tesseract
def test_extract_scanned_pdf_uses_ocr(tmp_path):
    item = _item(_scanned_pdf(tmp_path / "Vize 1.pdf"))
    ex = extract(item, ExtractSettings())
    assert FLAG_SCANNED in item.flags          # bayrak kalır
    assert "MERHABA" in ex.text and ex.word_count >= 2
    assert ex.errors == []


@needs_tesseract
def test_extract_ocr_can_be_disabled(tmp_path):
    item = _item(_scanned_pdf(tmp_path / "scan.pdf"))
    ex = extract(item, ExtractSettings(ocr=False))
    assert FLAG_SCANNED in item.flags
    assert "MERHABA" not in ex.text
