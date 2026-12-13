"""Taranmış PDF ve görseller için OCR (pdftoppm → tesseract).

Kurallar:
- Tamamen local; hiçbir içerik dışarı gönderilmez.
- Hiçbir fonksiyon istisna fırlatmaz; araç yoksa, zaman aşımı olursa veya dosya
  bozuksa boş metin döner.
- Her harici çağrı zaman aşımıyla yapılır; toplam süre de bir bütçeyle sınırlıdır.
- Geçici sayfa görüntüleri TemporaryDirectory içinde üretilir ve silinir.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_LANG = "tur+eng"
RENDER_DPI = 200            # pdftoppm çözünürlüğü; 200 dpi tesseract için yeterli ve hızlı
PAGE_TIMEOUT = 30           # tek bir pdftoppm/tesseract çağrısı için saniye
TOTAL_BUDGET = 60           # bir dosyanın OCR'ı için toplam saniye
MAX_IMAGE_SIDE = 3000       # daha büyük görseller tesseract'a verilmeden önce küçültülür
MAX_IMAGE_PIXELS = 80_000_000  # bundan büyük görsel (decompression bomb) hiç açılmaz

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")


def available() -> bool:
    """tesseract kurulu mu?"""
    return shutil.which("tesseract") is not None


@functools.lru_cache(maxsize=1)
def _installed_langs() -> frozenset[str]:
    try:
        out = subprocess.run(
            ["tesseract", "--list-langs"], capture_output=True, text=True,
            timeout=10, errors="replace",
        )
        lines = (out.stdout + out.stderr).splitlines()
        return frozenset(ln.strip() for ln in lines if ln.strip() and " " not in ln.strip())
    except Exception:
        return frozenset()


def _effective_lang(lang: str) -> str:
    """İstenen dillerden kurulu olanları seçer ("tur+eng" → "eng" gibi). Hiçbiri yoksa eng."""
    installed = _installed_langs()
    if not installed:
        return lang
    parts = [p for p in lang.split("+") if p in installed]
    return "+".join(parts) if parts else ("eng" if "eng" in installed else lang)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    # tesseract'ın OpenMP iş parçacıkları küçük sayfalarda yavaşlatır ve diğer
    # işlerle CPU yarıştırır; sayfa başına birkaç çekirdek yeterli.
    env.setdefault("OMP_THREAD_LIMIT", "4")
    return env


def _clean(text: str) -> str:
    text = _WS_RE.sub(" ", text)
    return _BLANK_LINES_RE.sub("\n", text).strip()


def _tesseract(image: Path, lang: str, timeout: float) -> str:
    if timeout <= 0:
        return ""
    try:
        out = subprocess.run(
            ["tesseract", str(image), "stdout", "-l", _effective_lang(lang)],
            capture_output=True, text=True, timeout=timeout, errors="replace", env=_env(),
        )
        return out.stdout
    except subprocess.TimeoutExpired:
        log.warning("tesseract zaman aşımı: %s", image.name)
        return ""
    except Exception as e:
        log.warning("tesseract hatası (%s): %s", image.name, e)
        return ""


def ocr_pdf(path: Path, pages: int = 2, lang: str = DEFAULT_LANG, *,
            dpi: int = RENDER_DPI, budget: float = TOTAL_BUDGET) -> str:
    """PDF'in ilk `pages` sayfasını görüntüye çevirip OCR'lar. Hata olursa ""."""
    if not (available() and shutil.which("pdftoppm")):
        return ""
    path = Path(path).absolute()
    deadline = time.monotonic() + budget
    try:
        with tempfile.TemporaryDirectory(prefix="organizer-ocr-") as tmp:
            prefix = Path(tmp) / "p"
            try:
                subprocess.run(
                    ["pdftoppm", "-r", str(dpi), "-gray", "-png", "-f", "1",
                     "-l", str(max(1, pages)), "--", str(path), str(prefix)],
                    capture_output=True, timeout=min(PAGE_TIMEOUT * max(1, pages), budget),
                )
            except subprocess.TimeoutExpired:
                log.warning("pdftoppm zaman aşımı: %s", path.name)
            parts: list[str] = []
            for img in sorted(Path(tmp).glob("p*.png")):
                left = deadline - time.monotonic()
                parts.append(_tesseract(img, lang, min(PAGE_TIMEOUT, left)))
            return _clean("\n".join(parts))
    except Exception as e:
        log.warning("PDF OCR başarısız (%s): %s", path.name, e)
        return ""


def ocr_image(path: Path, lang: str = DEFAULT_LANG, *, timeout: float = PAGE_TIMEOUT) -> str:
    """Görseldeki metni OCR'lar. Büyük görseller önce küçültülür. Hata olursa ""."""
    if not available():
        return ""
    path = Path(path).absolute()
    try:
        from PIL import Image, ImageOps

        with tempfile.TemporaryDirectory(prefix="organizer-ocr-") as tmp:
            with Image.open(path) as im:
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    return ""
                im = ImageOps.exif_transpose(im).convert("L")
                if max(im.size) > MAX_IMAGE_SIDE:
                    im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
                tmp_img = Path(tmp) / "img.png"
                im.save(tmp_img)
            return _clean(_tesseract(tmp_img, lang, timeout))
    except Exception as e:
        log.warning("görsel OCR başarısız (%s): %s", path.name, e)
        return ""


def render_pdf_page(path: Path, out_png: Path, page: int = 1, dpi: int = 100) -> bool:
    """PDF'in bir sayfasını PNG'ye çevirir (CLIP için). Başarılıysa True."""
    if not shutil.which("pdftoppm"):
        return False
    path, out_png = Path(path).absolute(), Path(out_png)
    try:
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-png", "-singlefile", "-f", str(page), "-l", str(page),
             "--", str(path), str(out_png.with_suffix(""))],
            capture_output=True, timeout=PAGE_TIMEOUT,
        )
        return out_png.with_suffix(".png").is_file()
    except Exception as e:
        log.warning("PDF sayfası çizilemedi (%s): %s", path.name, e)
        return False
