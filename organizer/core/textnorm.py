"""Türkçe'ye duyarlı metin normalizasyonu.

Python'un str.lower() fonksiyonu Türkçe için yanlıştır:
    "İ".lower() == "i̇"   (i + birleşik nokta, iki karakter)
    "I".lower() == "i"    (Türkçe'de "ı" olmalı)
Bu modül eşleştirme için tutarlı anahtarlar üretir.
"""

from __future__ import annotations

import re
import unicodedata

_TR_UPPER_TO_LOWER = str.maketrans({"İ": "i", "I": "ı"})
_ASCII_FOLD = str.maketrans(
    {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u"}
)

# "Vize 1 (1)", "rapor (12)", "foto-1" değil; sadece tarayıcının eklediği " (n)" eki
COPY_SUFFIX_RE = re.compile(r"\s\((\d{1,3})\)$")
_SEPARATORS_RE = re.compile(r"[\s_\-.]+")


def tr_lower(s: str) -> str:
    """Türkçe kurallarıyla küçük harf. Harfleri korur (ı, ş, ğ kalır)."""
    s = unicodedata.normalize("NFC", s).translate(_TR_UPPER_TO_LOWER).lower()
    # Kalan birleşik noktaları temizle (ayrıştırılmış "İ" girdisinden gelebilir)
    return s.replace("i\u0307", "i")


def fold(s: str) -> str:
    """Eşleştirme anahtarı: Türkçe küçük harf + ASCII'ye katlama + aksan silme.

    fold("OPTİMİZASYON TEKNİKLERİ") == "optimizasyon teknikleri"
    fold("Diferansiyel") == fold("DİFERANSİYEL") == "diferansiyel"
    """
    s = tr_lower(s).translate(_ASCII_FOLD)
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def strip_copy_suffix(stem: str) -> tuple[str, int | None]:
    """'Vize 1 (1)' -> ('Vize 1', 1). Ek yoksa (stem, None)."""
    m = COPY_SUFFIX_RE.search(stem)
    if not m:
        return stem, None
    return stem[: m.start()], int(m.group(1))


def name_key(stem: str) -> str:
    """Dosya adından karşılaştırma anahtarı: kopya eki silinir, ayraçlar boşluğa döner."""
    base, _ = strip_copy_suffix(stem)
    return _SEPARATORS_RE.sub(" ", fold(base)).strip()


def tokens(s: str) -> list[str]:
    return [t for t in _SEPARATORS_RE.split(fold(s)) if t]
