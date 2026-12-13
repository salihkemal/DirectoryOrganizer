"""Katman 2: anlamsal sınıflandırıcı (metin embedding + CLIP + OCR).

Metin yolu
    Girdi = bilgilendirici dosya adı (textnorm.name_key) + başlık + çıkarılan metin.
    `intfloat/multilingual-e5-small` ile gömülür. e5 önekleri: belgeler (indirilen
    dosya ve hedef klasördeki örnek belgeler) "passage: ", kısa klasör profilleri
    "query: " ile kodlanır (e5'in asimetrik arama kullanımı).

    Her hedef klasör için iki vektör vardır:
    - centroid: klasördeki (derinlik ≤ 2) en fazla ~30 belgenin embedding ortalaması.
      Belge embedding'leri SQLite'ta (yol, boyut, mtime, model) anahtarıyla önbelleklenir.
    - profil: etiket + açıklama + rules.yaml'daki ders adı/eşanlamlılar/anahtar kelimeler.
      Klasör boş veya henüz yoksa tek dayanak budur.
    Skor = w·cos(öğe, centroid) + (1-w)·cos(öğe, profil), w = min(0.7, n/(n+5)).

Kalibrasyon (bkz. `calibrate`)
    e5 kosinüsleri sıkışıktır (hemen hepsi 0.75–0.90); ham skor güven değildir.
    s1 ≥ s2 ≥ … sıralı skorlar, T sıcaklık, μ fark ölçeği, C tavan olmak üzere:
        p_i   = softmax(s / T)_i
        m     = s1 - s2
        g(m)  = 1 - exp(-m / μ)
        conf1 = C · sqrt(p1 · g(m))
        conf_k = conf1 · p_k / p1          (k = 2, 3; alternatif adaylar)
    Varsayılan T=0.02, μ=0.04, C=0.95: fark 0.03 → ~0.5, fark 0.07 → ~0.8;
    0.85'i (otomatik taşıma) geçmek için fark ≳ 0.09 gerekir.

Görsel yolu
    Adı bilgi taşımayan görseller (`1.jpg`, `ata.jpeg`) open_clip ViT-B-32 ile
    yapılandırılabilir etiket kümesine göre sıfır-örnekli sınıflandırılır. Etiket →
    hedef (ekran görüntüsü), → OCR + metin yolu (kâğıt belge, devre şeması; yedek hedef
    yok) veya → aday yok (sıradan fotoğraf, tasarım). Görsel güveni
    `image_max_confidence · p` (varsayılan tavan 0.86) olduğundan çoğu öneri olur.

Taranmış ve OCR'ı boş çıkan PDF'lerin (ör. sadece devre çizimi) ilk sayfası
görüntüye çevrilip aynı CLIP yolundan geçirilir.

Tüm modeller ilk kullanımda yüklenir; her şey local çalışır. classify() istisna
fırlatmaz.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from organizer.classifiers.base import Context
from organizer.core.config import Settings, expand
from organizer.core.extract import IMAGE_EXTENSIONS, extract, split_extension
from organizer.core.models import (
    FLAG_SCANNED,
    Candidate,
    FileItem,
    ItemKind,
)
from organizer.core.textnorm import fold, name_key

log = logging.getLogger(__name__)

SOURCE = "semantic"
TEXT_RECIPE = "v1"  # belge metni üretimi değişirse önbelleği geçersiz kılmak için artır

DOC_EXTENSIONS = {"pdf", "docx", "pptx", "txt", "md", "html", "htm"}
SKIP_DIR_NAMES = {
    "build", "install", "log", "logs", "node_modules", "__pycache__", "site-packages",
    "venv", "env", "dist", "target", "devel", "out", "bin", "obj", "__MACOSX",
}
GENERIC_TITLES = {
    "powerpoint presentation", "powerpoint sunusu", "slide 1", "untitled", "adsiz",
    "document", "microsoft word", "sunum", "presentation",
}
GENERIC_NAME_TOKENS = {
    "new", "project", "image", "img", "untitled", "adsiz", "dokuman", "document",
    "file", "copy", "kopya", "yeni", "photo", "foto", "pic", "picture", "scan",
}
_UUID_RE = re.compile(r"^[0-9a-f]{8}(?:[-_ ]?[0-9a-f]{4}){3}[-_ ]?[0-9a-f]{12}$", re.I)
_HEXLIKE_RE = re.compile(r"^(?=.*\d)[0-9a-f]{8,}$")
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")

# Bilinen hedef etiketleri için profil ipuçları (katlanmış etiket → ek metin).
# settings.yaml'da `semantic.profiles: {<yol>: <metin>}` ile genişletilir/ezilir.
DEFAULT_PROFILE_HINTS: dict[str, str] = {
    "is basvurulari": (
        "iş ilanı, iş başvurusu, özgeçmiş, CV, ön yazı, işe alım, pozisyon, maaş. "
        "job posting, job application, position, employer, hourly wage, cover letter, "
        "resume, summer job, Work and Travel"
    ),
    "kisisel": (
        "kişisel resmi belgeler: öğrenci belgesi, transkript, kimlik, nüfus kayıt, "
        "ikametgah, sağlık raporu, dilekçe. student certificate, transcript, ID card"
    ),
}
COURSE_HINT = (
    "üniversite dersi; ders notu, sunum, slayt, hafta, vize, final, sınav soruları, ödev, "
    "quiz, lecture notes, slides, exam, homework"
)

# CLIP etiketleri. target: hedef yol | None (aday yok). action: "target" | "ocr".
# hint: ocr eyleminde OCR metnine eklenen ipucu (metin yoluna gider).
DEFAULT_IMAGE_LABELS: dict[str, dict[str, Any]] = {
    "ekran görüntüsü": {
        "prompts": [
            "a screenshot of a computer screen", "a screenshot of a desktop application",
            "a screenshot of a website", "a screenshot of a phone app",
            "bilgisayar ekran görüntüsü", "telefon ekran görüntüsü",
        ],
        "target": "~/Pictures/Screenshots", "action": "target",
    },
    "tasarım": {
        "prompts": [
            "a logo design", "a poster design", "a graphic design", "a digital illustration",
            "a flyer with typography", "logo tasarımı", "afiş tasarımı", "grafik tasarım",
        ],
        # Ayrı tasarım klasörü yok: ad/içerik kuralı yoksa Downloads'ta kalır
        "target": None, "action": "none",
    },
    "kâğıt belge": {
        "prompts": [
            "a photo of a printed paper document", "a photo of a receipt",
            "a photo of handwritten notes", "a photo of an exam paper",
            "a scanned page of text", "kâğıt belge fotoğrafı", "el yazısı notlar", "fiş",
        ],
        "target": None, "action": "ocr", "hint": "",
    },
    "devre şeması": {
        "prompts": [
            "an electronic circuit schematic", "a logic gate circuit diagram",
            "a circuit simulator screenshot", "a printed circuit board",
            "elektronik devre şeması", "lojik devre çizimi",
        ],
        "target": None, "action": "ocr",
        "hint": "lojik devre şeması: lojik kapılar, boole cebri, elektronik devre",
    },
    "fotoğraf": {
        "prompts": [
            "a photo of people", "a selfie", "a photo of a person", "a group photo of friends",
            "a photo of a landscape", "a photo of a city street", "a photo of food",
            "a photo of an animal", "a photo of an object", "a photo of a room",
            "insan fotoğrafı", "manzara fotoğrafı",
        ],
        "target": None, "action": "none",
    },
}

DEFAULTS: dict[str, Any] = {
    "text_model": "intfloat/multilingual-e5-small",
    "image_model": "ViT-B-32",
    "image_pretrained": "laion2b_s34b_b79k",
    "device": "auto",                       # auto | cuda | cpu
    "cache_path": "~/.cache/directory-organizer/semantic.sqlite3",
    "max_input_chars": 2000,                # e5 en fazla 512 token görür
    "min_words": 3,                         # daha az kelimeli girdi sınıflandırılmaz
    "index_max_docs": 30,
    "index_max_depth": 2,
    "index_max_file_bytes": 30 * 1024 * 1024,
    "index_max_walk": 5000,                 # klasör başına bakılacak en fazla girdi
    "index_ttl_seconds": 900,               # uzun süren (watch) oturumda indeks tazeleme
    "centroid_weight_max": 0.7,
    "temperature": 0.02,
    "margin_scale": 0.04,
    "max_confidence": 0.95,
    "min_confidence": 0.35,                 # bunun altındaki en iyi aday döndürülmez
    "min_similarity": 0.80,                 # en iyi ham kosinüs bunun altındaysa aday yok
    "alt_min_confidence": 0.15,             # 2. ve 3. adaylar için alt sınır
    "name_only_factor": 0.8,                # içerik yoksa (sadece ad) güven çarpanı
    "ocr_text_cap": 0.80,                   # OCR'dan gelen metin yolu en fazla öneri
    "ocr_min_confidence": 0.45,             # OCR metni gürültülü; en iyi aday için daha yüksek taban
    "image_max_confidence": 0.86,           # tek başına otomatik taşıma için p ≥ 0.99 gerekir
    "image_min_prob": 0.40,                 # CLIP en iyi etiket olasılığı bundan azsa aday yok
    "ocr_min_words": 8,
    "text_exclude": ["~/Pictures", "~/.local/share/fonts", "~/Apps", "~/Arsiv"],
    "profiles": {},
    "image_labels": None,                   # None → DEFAULT_IMAGE_LABELS
}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def informative_name(stem: str) -> str:
    """Dosya adındaki anlamlı kısım. UUID/sayı/'New Project' gibi adlar için ""."""
    key = name_key(stem)
    if _UUID_RE.match(key.replace(" ", "-")):
        return ""
    toks = key.split()
    words = [t for t in toks if not _HEXLIKE_RE.match(t) and any(c.isalpha() for c in t)
             and t not in GENERIC_NAME_TOKENS and len(t) >= 2]
    if not words:
        return ""
    return " ".join(t for t in toks if not _HEXLIKE_RE.match(t) and t not in GENERIC_NAME_TOKENS)


def useful_title(title: str | None) -> str:
    if not title:
        return ""
    t = re.sub(r"^microsoft (word|powerpoint|excel) - ", "", title.strip(), flags=re.I)
    t = re.sub(r"\.(docx?|pptx?|pdf)$", "", t, flags=re.I)
    if fold(t).strip() in GENERIC_TITLES or len(t) < 3:
        return ""
    return t


def item_text(item: FileItem, max_chars: int) -> tuple[str, bool]:
    """Sınıflandırma girdisi ve içerik olup olmadığı (False: sadece ad)."""
    ex = item.extracted
    parts = [informative_name(item.stem)]
    has_content = False
    if ex is not None:
        parts.append(useful_title(ex.title))
        if ex.text.strip():
            parts.append(ex.text)
            has_content = True
        elif ex.archive_members:
            parts.append(" ".join(Path(m).name for m in ex.archive_members[:60]))
            has_content = True
    text = ". ".join(p for p in parts if p).strip()
    return text[:max_chars], has_content


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    z = (x - x.max()) / max(temperature, 1e-6)
    e = np.exp(z)
    return e / e.sum()


@dataclass
class Calibrated:
    index: int          # skor dizisindeki konum
    confidence: float
    score: float        # ham kosinüs (karışık)
    margin: float       # s1 - s2 (sadece ilk aday için anlamlı)


def calibrate(scores: list[float] | np.ndarray, *, temperature: float = 0.02,
              margin_scale: float = 0.04, cap: float = 0.95, top_k: int = 3) -> list[Calibrated]:
    """Ham kosinüs skorlarını güvene çevirir (formül modül başında).

    Tek hedef varsa fark tanımsızdır; muhafazakâr olarak m = s1 - 0.80 alınır.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return []
    order = np.argsort(-s)
    s1 = float(s[order[0]])
    s2 = float(s[order[1]]) if s.size > 1 else 0.80
    margin = max(0.0, s1 - s2)
    p = softmax(s, temperature)
    p1 = float(p[order[0]])
    g = 1.0 - math.exp(-margin / max(margin_scale, 1e-6))
    conf1 = cap * math.sqrt(max(0.0, p1 * g))
    out = [Calibrated(int(order[0]), round(conf1, 4), s1, margin)]
    for k in range(1, min(top_k, s.size)):
        i = int(order[k])
        out.append(Calibrated(i, round(conf1 * float(p[i]) / p1, 4), float(s[i]),
                              float(s[i] - (s[order[k + 1]] if k + 1 < s.size else s[i]))))
    return out


# ---------------------------------------------------------------------------
# Modeller (tembel yüklenir)
# ---------------------------------------------------------------------------

class TextEmbedder(Protocol):
    model_id: str

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        """kind: "query" | "passage". Satırları L2-normalize edilmiş (n, d) dizi."""
        ...


def resolve_device(pref: str) -> str:
    pref = (pref or "auto").lower()
    if pref in {"cpu", "cuda"} or pref.startswith("cuda:"):
        if pref.startswith("cuda"):
            try:
                import torch

                if not torch.cuda.is_available():
                    return "cpu"
            except Exception:
                return "cpu"
        return pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class E5Embedder:
    """sentence-transformers ile e5; "query: " / "passage: " öneklerini kendisi ekler."""

    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 16):
        self.model_id = model_name
        self.device_pref = device
        self.batch_size = batch_size
        self._model = None
        self.device: str | None = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                dev = resolve_device(self.device_pref)
                try:
                    self._model = SentenceTransformer(self.model_id, device=dev)
                except Exception as e:  # örn. CUDA belleği dolu
                    if dev == "cpu":
                        raise
                    log.warning("e5 %s üzerinde yüklenemedi (%s); CPU'ya geçiliyor", dev, e)
                    dev = "cpu"
                    self._model = SentenceTransformer(self.model_id, device=dev)
                self._model.max_seq_length = 512
                self.device = dev
        return self._model

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        model = self._load()
        prefix = "query: " if kind == "query" else "passage: "
        vecs = model.encode(
            [prefix + t for t in texts], batch_size=self.batch_size,
            normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class ImageScorer(Protocol):
    def label_probs(self, image_path: Path, labels: dict[str, list[str]]) -> dict[str, float]:
        ...


class ClipScorer:
    """open_clip sıfır-örnekli sınıflandırma. Her etiketin prompt'ları ortalanır."""

    MAX_PIXELS = 80_000_000

    def __init__(self, model_name: str, pretrained: str, device: str = "auto"):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device_pref = device
        self.device: str | None = None
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._label_cache: dict[tuple, tuple[list[str], Any]] = {}
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import open_clip

                dev = resolve_device(self.device_pref)
                try:
                    model, _, pre = open_clip.create_model_and_transforms(
                        self.model_name, pretrained=self.pretrained, device=dev)
                except Exception as e:
                    if dev == "cpu":
                        raise
                    log.warning("CLIP %s üzerinde yüklenemedi (%s); CPU'ya geçiliyor", dev, e)
                    dev = "cpu"
                    model, _, pre = open_clip.create_model_and_transforms(
                        self.model_name, pretrained=self.pretrained, device=dev)
                model.eval()
                self._model, self._preprocess = model, pre
                self._tokenizer = open_clip.get_tokenizer(self.model_name)
                self.device = dev
        return self._model

    def _label_matrix(self, labels: dict[str, list[str]]):
        import torch

        key = tuple((k, tuple(v)) for k, v in labels.items())
        if key not in self._label_cache:
            model = self._load()
            names, rows = [], []
            with torch.no_grad():
                for name, prompts in labels.items():
                    tok = self._tokenizer(list(prompts)).to(self.device)
                    emb = model.encode_text(tok).float()
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    mean = emb.mean(dim=0)
                    rows.append(mean / mean.norm())
                    names.append(name)
            self._label_cache[key] = (names, torch.stack(rows))
        return self._label_cache[key]

    def label_probs(self, image_path: Path, labels: dict[str, list[str]]) -> dict[str, float]:
        import torch
        from PIL import Image, ImageOps

        model = self._load()
        names, text_mat = self._label_matrix(labels)
        with Image.open(image_path) as im:
            if im.width * im.height > self.MAX_PIXELS:
                return {}
            im = ImageOps.exif_transpose(im)
            im.draft("RGB", (448, 448))  # büyük JPEG'leri hızlı küçült
            img = self._preprocess(im.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = model.encode_image(img).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
            logits = model.logit_scale.exp().float() * emb @ text_mat.T
            probs = logits.softmax(dim=-1)[0].cpu().numpy()
        return {n: float(p) for n, p in zip(names, probs)}


# ---------------------------------------------------------------------------
# Önbellek
# ---------------------------------------------------------------------------

class EmbeddingCache:
    """(yol, boyut, mtime, model) → float32 vektör. SQLite açılamazsa bellek içi."""

    def __init__(self, path: Path | None):
        self._mem: dict[tuple, np.ndarray] = {}
        self._db: sqlite3.Connection | None = None
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(path), timeout=5, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS emb (path TEXT, model TEXT, size INTEGER, "
                "mtime REAL, dim INTEGER, vec BLOB, PRIMARY KEY (path, model))"
            )
            self._db.commit()
        except Exception as e:
            log.warning("semantic önbellek açılamadı (%s): %s", path, e)
            self._db = None

    def get(self, path: Path, size: int, mtime: float, model: str) -> np.ndarray | None:
        key = (str(path), model, size, mtime)
        if key in self._mem:
            return self._mem[key]
        if self._db is None:
            return None
        try:
            row = self._db.execute(
                "SELECT size, mtime, dim, vec FROM emb WHERE path=? AND model=?",
                (str(path), model),
            ).fetchone()
        except Exception:
            return None
        if not row or row[0] != size or abs(row[1] - mtime) > 1e-3:
            return None
        vec = np.frombuffer(row[3], dtype=np.float32)
        if vec.size != row[2]:
            return None
        self._mem[key] = vec
        return vec

    def put_many(self, rows: list[tuple[Path, int, float, str, np.ndarray]]) -> None:
        for p, size, mtime, model, vec in rows:
            self._mem[(str(p), model, size, mtime)] = vec
        if self._db is None or not rows:
            return
        try:
            self._db.executemany(
                "INSERT OR REPLACE INTO emb VALUES (?, ?, ?, ?, ?, ?)",
                [(str(p), model, size, mtime, int(v.size), v.astype(np.float32).tobytes())
                 for p, size, mtime, model, v in rows],
            )
            self._db.commit()
        except Exception as e:
            log.warning("semantic önbelleğe yazılamadı: %s", e)


# ---------------------------------------------------------------------------
# Hedef indeksi
# ---------------------------------------------------------------------------

@dataclass
class TextTarget:
    path: Path
    label: str               # gerekçede gösterilen kısa ad (ör. ENF1180)
    profile: str             # yedek profil metni
    new_folder: bool = False
    profile_vec: np.ndarray | None = None
    centroid: np.ndarray | None = None
    n_docs: int = 0


def _under(path: Path, prefixes: list[Path]) -> bool:
    return any(path == p or p in path.parents for p in prefixes)


def _rules_terms(rules: dict[str, Any]) -> dict[Path, list[str]]:
    """rules.yaml `keywords` bölümünden hedef → düz anahtar kelimeler (regex olmayanlar)."""
    out: dict[Path, list[str]] = {}
    kw = rules.get("keywords") if isinstance(rules, dict) else None
    if not isinstance(kw, dict):
        return out
    for spec in kw.values():
        if not isinstance(spec, dict) or not spec.get("target"):
            continue
        terms = [str(t).rstrip("*") for t in spec.get("terms") or []
                 if isinstance(t, str) and not t.startswith("re:")]
        out.setdefault(expand(spec["target"]), []).extend(terms)
    return out


def _course_root(settings: Settings) -> Path | None:
    raw = settings.rules.get("course_root") if isinstance(settings.rules, dict) else None
    if raw:
        return expand(raw)
    for t in settings.targets:
        if t.children_are_targets and fold(t.label) == "okul":
            return t.path
    return None


def build_text_targets(ctx: Context, cfg: dict[str, Any]) -> list[TextTarget]:
    """Metin sınıflandırmasında yarışacak hedefler ve profil metinleri."""
    settings = ctx.settings
    exclude = [expand(p) for p in cfg.get("text_exclude") or []]
    hints_by_path = {expand(k): str(v) for k, v in (cfg.get("profiles") or {}).items()}
    kw_terms = _rules_terms(settings.rules)
    course_root = _course_root(settings)
    courses = settings.rules.get("courses") if isinstance(settings.rules, dict) else None
    courses = courses if isinstance(courses, dict) else {}

    out: dict[Path, TextTarget] = {}

    def add(path: Path, label: str, profile: str) -> None:
        if path in out or not ctx.is_allowed(path) or _under(path, exclude):
            return
        extra = [hints_by_path.get(path, "")]
        if kw_terms.get(path):
            extra.append(", ".join(dict.fromkeys(kw_terms[path])))
        text = ". ".join(p for p in [profile, *extra] if p)
        out[path] = TextTarget(path, label, text, new_folder=not path.is_dir())

    for t in settings.targets:
        if _under(t.path, exclude):
            continue
        if not t.children_are_targets:
            hint = DEFAULT_PROFILE_HINTS.get(fold(t.label), "")
            add(t.path, t.label, ". ".join(p for p in [t.label, t.description, hint] if p))
            continue
        children = []
        if t.path.is_dir():
            try:
                children = sorted(c for c in t.path.iterdir()
                                  if c.is_dir() and not c.name.startswith("."))
            except OSError:
                children = []
        used: set[Path] = set()
        if course_root is not None and t.path == course_root:
            # folder_of: aynı klasörü paylaşan kodlar (CENG222 → BLM2011, OPT/DIF → BLM2642)
            # tek profilde birleşir; böylece var olmayan "OPT ..." klasörü aday olmaz.
            groups: dict[str, list[tuple[str, dict]]] = {}
            for code, spec in courses.items():
                spec = spec if isinstance(spec, dict) else {}
                primary = str(spec.get("folder_of") or code).upper()
                groups.setdefault(primary, []).append((str(code), spec))
            specs_by_upper = {str(k).upper(): (str(k), v if isinstance(v, dict) else {})
                              for k, v in courses.items()}
            for primary, members in groups.items():
                pcode, pspec = specs_by_upper.get(primary, (primary, {}))
                cname = str(pspec.get("name") or "").strip()
                codes = list(dict.fromkeys(c for c, _ in members))
                names = list(dict.fromkeys(
                    str(sp.get("name") or "").strip() for _, sp in members if sp.get("name")))
                aliases = list(dict.fromkeys(
                    str(a) for _, sp in members for a in (sp.get("aliases") or [])))
                existing = next((c for c in children
                                 if fold(c.name).split(" ")[0] == fold(pcode)), None)
                path = existing or (t.path / (f"{pcode} {cname}" if cname else pcode))
                used.add(path)
                desc = " / ".join(codes) + (" " + ", ".join(names) if names else "")
                parts = [f"{desc} dersi", f"{t.label}: {desc}"]
                if aliases:
                    parts.append("konular: " + ", ".join(aliases))
                parts.append(COURSE_HINT)
                add(path, pcode, ". ".join(parts))
        for c in children:
            if c in used or _YEAR_RE.match(c.name):
                continue
            add(c, c.name, f"{t.label}: {c.name}")
    # rules.yaml anahtar kelime hedefleri (ör. ~/Projeler/YODA) henüz yoksa da yarışır
    for path, terms in kw_terms.items():
        if path not in out:
            add(path, path.name, f"{path.name}: " + ", ".join(dict.fromkeys(terms)))
    return list(out.values())


def sample_documents(root: Path, *, max_docs: int, max_depth: int, max_bytes: int,
                     max_walk: int) -> list[tuple[Path, os.stat_result]]:
    """Klasördeki belge örnekleri (en yeniler önce). Gizli/venv/derleme klasörleri atlanır."""
    found: list[tuple[Path, os.stat_result]] = []
    seen = 0
    root = Path(root)
    if not root.is_dir():
        return []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        depth = len(Path(dirpath).relative_to(root).parts)
        keep = []
        for d in dirnames:
            full = os.path.join(dirpath, d)
            if (d.startswith(".") or d.lower() in SKIP_DIR_NAMES or os.path.islink(full)
                    or os.path.exists(os.path.join(full, "pyvenv.cfg"))):
                continue
            keep.append(d)
        dirnames[:] = keep if depth < max_depth else []
        for f in filenames:
            seen += 1
            if seen > max_walk:
                break
            if f.startswith("."):
                continue
            if split_extension(f)[1] not in DOC_EXTENSIONS:
                continue
            full = Path(dirpath) / f
            try:
                st = full.lstat()
            except OSError:
                continue
            if full.is_symlink() or not 0 < st.st_size <= max_bytes:
                continue
            found.append((full, st))
        if seen > max_walk:
            break
    found.sort(key=lambda x: x[1].st_mtime, reverse=True)
    return found[:max_docs]


def doc_item(path: Path, st: os.stat_result) -> FileItem:
    stem, ext = split_extension(path.name)
    return FileItem(path=path, kind=ItemKind.FILE, members=[path], size=st.st_size,
                    mtime=st.st_mtime, extension=ext, stem=stem)


# ---------------------------------------------------------------------------
# Sınıflandırıcı
# ---------------------------------------------------------------------------

@dataclass
class _Index:
    targets: list[TextTarget]
    built_at: float
    profile_mat: np.ndarray | None = None
    stats: dict[str, Any] = field(default_factory=dict)


class SemanticClassifier:
    name = "semantic"
    accepts_sensitive = True  # tamamen local

    def __init__(self, settings: Settings, *, embedder: TextEmbedder | None = None,
                 image_scorer: ImageScorer | None = None, ocr_image=None,
                 render_pdf_page=None):
        self.settings = settings
        cfg = dict(DEFAULTS)
        user = settings.classifier_settings.get("semantic") or {}
        cfg.update({k: v for k, v in user.items() if v is not None})
        self.cfg = cfg
        self.labels: dict[str, dict[str, Any]] = cfg.get("image_labels") or DEFAULT_IMAGE_LABELS
        # Modeller burada yüklenmez; sadece nesneler hazırlanır.
        self._embedder = embedder
        self._image_scorer = image_scorer
        self._ocr_image = ocr_image
        self._render_pdf_page = render_pdf_page
        self._cache: EmbeddingCache | None = None
        self._index: _Index | None = None
        self._lock = threading.RLock()

    # --- tembel bileşenler -------------------------------------------------

    @property
    def embedder(self) -> TextEmbedder:
        if self._embedder is None:
            self._embedder = E5Embedder(self.cfg["text_model"], self.cfg["device"])
        return self._embedder

    @property
    def image_scorer(self) -> ImageScorer:
        if self._image_scorer is None:
            self._image_scorer = ClipScorer(self.cfg["image_model"], self.cfg["image_pretrained"],
                                            self.cfg["device"])
        return self._image_scorer

    @property
    def cache(self) -> EmbeddingCache:
        if self._cache is None:
            p = self.cfg.get("cache_path")
            self._cache = EmbeddingCache(expand(p) if p else None)
        return self._cache

    def _ocr(self, path: Path) -> str:
        if self._ocr_image is None:
            from organizer.core.ocr import ocr_image

            self._ocr_image = ocr_image
        return self._ocr_image(path)

    def _render(self, pdf: Path, out_png: Path) -> bool:
        if self._render_pdf_page is None:
            from organizer.core.ocr import render_pdf_page

            self._render_pdf_page = render_pdf_page
        return self._render_pdf_page(pdf, out_png)

    # --- indeks ------------------------------------------------------------

    def index(self, ctx: Context) -> _Index:
        with self._lock:
            ttl = float(self.cfg["index_ttl_seconds"])
            if self._index is None or time.monotonic() - self._index.built_at > ttl:
                self._index = self._build_index(ctx)
            return self._index

    def _build_index(self, ctx: Context) -> _Index:
        t0 = time.monotonic()
        targets = build_text_targets(ctx, self.cfg)
        idx = _Index(targets=targets, built_at=time.monotonic())
        if not targets:
            return idx
        model_key = f"{self.embedder.model_id}|{TEXT_RECIPE}"
        prof = self.embedder.encode([t.profile for t in targets], "query")
        for t, v in zip(targets, prof):
            t.profile_vec = v
        idx.profile_mat = np.stack([t.profile_vec for t in targets])

        existing = {p.absolute() for p in ctx.existing_target_dirs() if p.is_dir()}
        n_new = n_cached = 0
        for t in targets:
            if t.path not in existing:
                continue
            docs = sample_documents(
                t.path, max_docs=int(self.cfg["index_max_docs"]),
                max_depth=int(self.cfg["index_max_depth"]),
                max_bytes=int(self.cfg["index_max_file_bytes"]),
                max_walk=int(self.cfg["index_max_walk"]),
            )
            vecs: list[np.ndarray] = []
            todo: list[tuple[Path, os.stat_result, str]] = []
            for path, st in docs:
                v = self.cache.get(path, st.st_size, st.st_mtime, model_key)
                if v is not None:
                    vecs.append(v)
                    n_cached += 1
                    continue
                try:
                    it = doc_item(path, st)
                    extract(it, self.settings.extract)
                    text, has_content = item_text(it, int(self.cfg["max_input_chars"]))
                except Exception as e:
                    log.debug("indeks: %s okunamadı: %s", path, e)
                    continue
                if has_content and len(text.split()) >= int(self.cfg["min_words"]):
                    todo.append((path, st, text))
            if todo:
                new = self.embedder.encode([x[2] for x in todo], "passage")
                self.cache.put_many([(p, st.st_size, st.st_mtime, model_key, v)
                                     for (p, st, _), v in zip(todo, new)])
                vecs.extend(new)
                n_new += len(todo)
            if vecs:
                t.centroid = _normalize(np.mean(np.stack(vecs), axis=0))
                t.n_docs = len(vecs)
        idx.stats = {"targets": len(targets), "docs_new": n_new, "docs_cached": n_cached,
                     "seconds": round(time.monotonic() - t0, 2)}
        log.info("semantic indeks: %s", idx.stats)
        return idx

    # --- puanlama ----------------------------------------------------------

    def score_text(self, text: str, ctx: Context) -> tuple[list[TextTarget], np.ndarray]:
        idx = self.index(ctx)
        if not idx.targets:
            return [], np.zeros(0)
        q = self.embedder.encode([text], "passage")[0]
        s_prof = idx.profile_mat @ q
        scores = np.empty(len(idx.targets))
        wmax = float(self.cfg["centroid_weight_max"])
        for i, t in enumerate(idx.targets):
            if t.centroid is not None and t.n_docs:
                w = min(wmax, t.n_docs / (t.n_docs + 5))
                scores[i] = w * float(t.centroid @ q) + (1 - w) * float(s_prof[i])
            else:
                scores[i] = float(s_prof[i])
        return idx.targets, scores

    def text_candidates(self, text: str, ctx: Context, *, factor: float = 1.0,
                        cap: float | None = None, prefix: str = "",
                        min_conf: float | None = None) -> list[Candidate]:
        targets, scores = self.score_text(text, ctx)
        if not targets:
            return []
        if float(scores.max()) < float(self.cfg["min_similarity"]):
            return []  # hiçbir hedefe gerçekten benzemiyor
        cal = calibrate(scores, temperature=float(self.cfg["temperature"]),
                        margin_scale=float(self.cfg["margin_scale"]),
                        cap=float(self.cfg["max_confidence"]))
        out: list[Candidate] = []
        top_margin = cal[0].margin
        for rank, c in enumerate(cal):
            conf = c.confidence * factor
            if cap is not None:
                conf = min(conf, cap)
            floor = (min_conf if min_conf is not None else self.cfg["min_confidence"]) \
                if rank == 0 else self.cfg["alt_min_confidence"]
            if conf < float(floor):
                if rank == 0:
                    return []
                continue
            t = targets[c.index]
            if not ctx.is_allowed(t.path):
                continue
            if rank == 0:
                reason = f"{prefix}içerik benzerliği: {t.label} ({c.score:.2f}, fark {top_margin:.2f})"
            else:
                reason = f"{prefix}içerik benzerliği (alternatif): {t.label} ({c.score:.2f})"
            out.append(Candidate(target=t.path, confidence=round(conf, 4), reason=reason,
                                 source=SOURCE, new_folder=not t.path.is_dir()))
        return out

    # --- görsel ------------------------------------------------------------

    def image_candidates(self, image: Path, item: FileItem, ctx: Context, *,
                         what: str = "", ocr_text: str | None = None) -> list[Candidate]:
        """CLIP etiketi → hedef. ocr_text verilirse görsel yeniden OCR'lanmaz."""
        prompts = {k: list(v.get("prompts") or []) for k, v in self.labels.items()
                   if v.get("prompts")}
        probs = self.image_scorer.label_probs(image, prompts)
        if not probs:
            return []
        label, p = max(probs.items(), key=lambda kv: kv[1])
        spec = self.labels[label]
        clip_reason = f"CLIP{what}: {label} ({p:.2f})"
        if p < float(self.cfg["image_min_prob"]) or not spec.get("target") and spec.get(
                "action") != "ocr":
            log.debug("%s: %s; aday yok", item.name, clip_reason)
            return []
        img_conf = round(float(self.cfg["image_max_confidence"]) * p, 4)
        out: list[Candidate] = []
        if spec.get("action") == "ocr":
            text = self._ocr(image) if ocr_text is None else ocr_text
            body = ". ".join(x for x in [informative_name(item.stem), spec.get("hint", ""),
                                         text] if x)
            if len(text.split()) >= int(self.cfg["ocr_min_words"]) or spec.get("hint"):
                cap = min(float(self.cfg["ocr_text_cap"]), max(img_conf, 0.5))
                out = self.text_candidates(body[: int(self.cfg["max_input_chars"])], ctx,
                                           cap=cap, prefix=f"{clip_reason} → OCR; ",
                                           min_conf=float(self.cfg["ocr_min_confidence"]))
        target = spec.get("target")
        if target:
            tp = expand(target)
            if ctx.is_allowed(tp) and not any(c.target == tp for c in out):
                conf = img_conf
                if spec.get("action") == "ocr":
                    # Yedek hedef: metin yolu aday bulduysa sadece zayıf alternatif kalır
                    conf = min(img_conf, 0.6) * (0.5 if out else 1.0)
                out.append(Candidate(target=tp, confidence=conf, reason=clip_reason,
                                     source=SOURCE, new_folder=not tp.is_dir()))
        out.sort(key=lambda c: c.confidence, reverse=True)
        return out[:3]

    # --- giriş noktası -----------------------------------------------------

    def classify(self, item: FileItem, ctx: Context) -> list[Candidate]:
        try:
            return self._classify(item, ctx)
        except Exception:
            log.exception("semantic: %s sınıflandırılamadı", item.name)
            return []

    def _classify(self, item: FileItem, ctx: Context) -> list[Candidate]:
        if item.kind == ItemKind.DIRECTORY:
            return []  # proje/venv klasörleri için anlamsal içerik güvenilmez
        auto = ctx.settings.thresholds.auto_move
        if any(c.confidence >= auto and ctx.is_allowed(c.target) for c in ctx.prior):
            return []  # kurallar zaten emin
        if item.extracted is None:
            extract(item, ctx.settings.extract)
        ex = item.extracted
        mime = (ex.mime or "") if ex else ""

        if item.extension in IMAGE_EXTENSIONS or mime.startswith("image/"):
            return self.image_candidates(item.path, item, ctx)

        text, has_content = item_text(item, int(self.cfg["max_input_chars"]))
        scanned = FLAG_SCANNED in item.flags
        out: list[Candidate] = []
        ocr_words = len((ex.text if ex else "").split())
        if len(text.split()) >= int(self.cfg["min_words"]) and (
                not scanned or ocr_words >= int(self.cfg["ocr_min_words"])):
            factor = 1.0 if has_content else float(self.cfg["name_only_factor"])
            out = self.text_candidates(
                text, ctx, factor=factor,
                cap=float(self.cfg["ocr_text_cap"]) if scanned else None,
                prefix="OCR; " if scanned else "",
                min_conf=float(self.cfg["ocr_min_confidence"]) if scanned else None)
        if scanned and not out:
            # OCR metni yok/yetersiz (ör. sadece devre çizimi): 1. sayfayı CLIP'e ver
            with tempfile.TemporaryDirectory(prefix="organizer-sem-") as tmp:
                png = Path(tmp) / "page.png"
                if self._render(item.path, png):
                    out = self.image_candidates(png, item, ctx, what=" (1. sayfa)",
                                                ocr_text=ex.text if ex else "")
        return out


def CLASSIFIER(settings: Settings) -> SemanticClassifier:
    return SemanticClassifier(settings)
