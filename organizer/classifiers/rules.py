"""Katman 1: kural tabanlı sınıflandırıcı (config/rules.yaml).

Ucuz ve açıklanabilir kurallar:
- ders kodu / ders adı / eşanlamlı (ad, başlık, metin, arşiv içi adlar)
- uzantı → sabit hedef (AppImage, font)
- ad kalıpları (WhatsApp, telefon kamerası, ekran görüntüsü), {year} yerine koyma
- anahtar kelime kategorileri (iş ilanı, takım/yarışma, makale); isteğe bağlı ön koşul
  terimleri (requires_any), uzantı/öğe türü süzgeci ve {year} (öğenin değişiklik yılı)
- hassas veri (TC kimlik no, öğrenci belgesi) → FLAG_SENSITIVE + Kişisel
- klasör türleri (font, proje) ve klasör yönlendirmeleri (ad kalıbı / işaret dosyası)

Tüm eşleştirmeler textnorm.fold() anahtarları üzerinde yapılır. rules.yaml yükleme
sırasında doğrulanır; hatalı yapı ValueError (ConfigError) fırlatır. classify() ise
hiçbir zaman istisna fırlatmaz.

Gizlilik: TC kimlik numarasının kendisi asla gerekçeye veya loga yazılmaz.
"""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from organizer.classifiers.base import Context
from organizer.core.config import ConfigError, Settings, expand
from organizer.core.models import (
    FLAG_DUPLICATE,
    FLAG_SENSITIVE,
    Candidate,
    DirKind,
    FileItem,
)
from organizer.core.textnorm import fold, strip_copy_suffix

log = logging.getLogger(__name__)

SOURCE = "rules"

DEFAULT_SCORES: dict[str, float] = {
    "code_in_name": 0.95,
    "code_in_title": 0.90,
    "code_in_text": 0.90,
    "code_in_members": 0.90,
    "code_ambiguous": 0.70,
    "name_in_name": 0.90,
    "name_in_title": 0.90,
    "name_in_text": 0.80,
    "alias_in_name": 0.80,
    "alias_in_title": 0.75,
    "alias_in_text": 0.70,
    "extension": 0.95,
    "font_dir": 0.90,
    "project_dir": 0.60,
}

TOP_KEYS = {
    "version", "scores", "course_root", "courses", "extensions", "patterns", "keywords",
    "sensitive", "directories",
}

# Kelime içi ayraçlar: "Work & Travel", "T.C.", "Retail_Associate", "j-1"
_SEP = r"[\s_\-.&+/]+"
_WORD_RE = re.compile(r"[a-z0-9]+")
_CODE_RE = re.compile(r"^(?P<letters>[A-Za-z]+)(?P<digits>\d*)$")
_TC_RE = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
_VERSION_SUFFIX_RE = re.compile(r"[\s_\-.]*v?\d+(\.\d+)+$", re.I)
_BRANCH_SUFFIX_RE = re.compile(r"-(main|master)$", re.I)
_REASON_LIMIT = 3  # aynı hedef için en fazla bu kadar gerekçe birleştirilir


# --- yardımcılar ------------------------------------------------------------

def valid_tc_kimlik(s: str) -> bool:
    """Resmi algoritma: 11 hane, ilk hane 0 değil, 10. ve 11. hane kontrol hanesi."""
    if len(s) != 11 or not s.isdigit() or s[0] == "0":
        return False
    d = [int(c) for c in s]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d11 = sum(d[:10]) % 10
    return d[9] == d10 and d[10] == d11


def _has_tc(s: str) -> bool:
    return any(valid_tc_kimlik(m.group(0)) for m in _TC_RE.finditer(s))


def clean_project_name(name: str) -> str:
    """'YODA-Otonom_v1.0.0' → 'YODA-Otonom'; 'repo-main' → 'repo'; kopya eki silinir."""
    name, _ = strip_copy_suffix(name)
    name = _BRANCH_SUFFIX_RE.sub("", _VERSION_SUFFIX_RE.sub("", name))
    return name.strip(" _-.")


def compile_term(term: str) -> re.Pattern[str]:
    """Anahtar kelimeyi katlanmış metinde aranacak regex'e çevirir.

    "work and travel" → kelime sınırlı, ayraçlara esnek; "şartname*" → ek alabilir;
    "re:..." → ham regex (katlanmış metne uygulanır).
    """
    if not isinstance(term, str) or not term.strip():
        raise ConfigError("boş anahtar kelime")
    term = term.strip()
    if term.startswith("re:"):
        try:
            return re.compile(term[3:])
        except re.error as e:
            raise ConfigError(f"geçersiz regex {term!r}: {e}") from None
    prefix = term.endswith("*")
    toks = _WORD_RE.findall(fold(term.rstrip("*")))
    if not toks:
        raise ConfigError(f"anahtar kelimede harf/rakam yok: {term!r}")
    body = _SEP.join(re.escape(t) for t in toks)
    return re.compile(r"(?<![a-z0-9])" + body + ("" if prefix else r"(?![a-z0-9])"))


def _err(where: str, msg: str) -> ConfigError:
    return ConfigError(f"rules.yaml {where}: {msg}")


def _conf(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
        raise _err(where, f"güven 0..1 arası bir sayı olmalı (verilen: {v!r})")
    return float(v)


def _str_list(v: Any, where: str) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
        raise _err(where, "boş olmayan metinlerden oluşan bir liste olmalı")
    return [x.strip() for x in v]


def _check_keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise _err(where, f"bilinmeyen alan(lar): {', '.join(sorted(map(str, unknown)))}")


# --- derlenmiş kurallar -----------------------------------------------------

@dataclass
class Course:
    code: str                      # büyük harf, "ENF1180"
    name: str
    letters_only: bool
    name_re: re.Pattern[str] | None
    aliases: list[tuple[str, re.Pattern[str]]]
    # Bu kod başka bir dersin klasörünü paylaşır (aynı dersin farklı kodu veya bir bölümü).
    folder_of: str | None = None
    # Açık klasör adı (kodu olmayan/uydurma kodlu dersler için); yoksa "<KOD> <Ad>"
    folder: str | None = None
    # ad / arşiv / katlanmış metin için (harf duyarsız)
    loose_re: re.Pattern[str] = field(init=False)
    # sadece harften oluşan kodlar için metinde büyük harf zorunlu
    strict_re: re.Pattern[str] = field(init=False)

    def __post_init__(self) -> None:
        m = _CODE_RE.match(self.code)
        assert m
        letters, digits = m.group("letters"), m.group("digits")
        if digits:
            body = re.escape(letters.lower()) + r"[\s_\-.]?" + re.escape(digits)
            self.loose_re = re.compile(r"(?<![a-z0-9])" + body + r"(?!\d)")
            self.strict_re = self.loose_re
        else:
            # "nyp07", "nyp-07a" eşleşir; "nypx", "anyp" eşleşmez
            self.loose_re = re.compile(r"(?<![a-z0-9])" + re.escape(letters.lower()) + r"(?![a-z])")
            self.strict_re = re.compile(r"(?<![A-Za-z0-9])" + re.escape(letters.upper()) + r"(?![A-Za-z])")

    @property
    def folder_name(self) -> str:
        return self.folder or f"{self.code} {self.name}".strip()


@dataclass
class Pattern:
    name: str
    regex: re.Pattern[str]
    target: str
    confidence: float
    extensions: set[str]
    exif_keys: list[str]
    exif_confidence: float | None


@dataclass
class KeywordCategory:
    name: str
    target: str                    # yol şablonu; {year} öğenin değişiklik yılı olur
    confidence: float
    name_bonus: float
    strong_hits: int
    strong_confidence: float
    terms: list[tuple[str, re.Pattern[str]]]
    # bunlardan en az biri ad/başlık/metinde geçmezse kategori hiç denenmez
    requires_any: list[re.Pattern[str]] = field(default_factory=list)
    extensions: set[str] = field(default_factory=set)   # boş: tüm dosyalar
    only: str | None = None        # "files" | "dirs" | None (ikisi de)


@dataclass
class DirRoute:
    """Klasör yönlendirmesi: ad kalıbı VEYA işaret dosyalarından biri eşleşirse."""

    name: str
    regex: re.Pattern[str] | None  # katlanmış ada uygulanır
    markers: set[str]
    target: Path
    confidence: float


@dataclass
class SensitiveRules:
    target: Path | None = None
    confidence: float = 0.9
    weak_confidence: float = 0.55
    tc_kimlik: bool = True
    tc_context: list[re.Pattern[str]] = field(default_factory=list)
    phrase_sets: list[list[tuple[str, re.Pattern[str]]]] = field(default_factory=list)


@dataclass
class _Texts:
    """Bir öğeden çıkarılan, eşleştirmeye hazır metinler."""

    name_raw: str      # kopya eki silinmiş ad (uzantısız; klasörde tam ad)
    name: str          # fold(name_raw)
    title_raw: str
    title: str
    text_raw: str
    text: str
    members: str       # arşiv içi adlar, katlanmış, satır satır

    @property
    def all_folded(self) -> str:
        return "\n".join((self.name, self.title, self.text))


def _texts(item: FileItem) -> _Texts:
    ex = item.extracted
    base = item.path.name if item.is_dir else item.stem
    base, _ = strip_copy_suffix(base)
    title = (ex.title or "") if ex else ""
    text = (ex.text or "") if ex else ""
    members = "\n".join(ex.archive_members) if ex else ""
    return _Texts(base, fold(base), title, fold(title), text, fold(text), fold(members))


# --- sınıflandırıcı ---------------------------------------------------------

class RulesClassifier:
    name = "rules"
    accepts_sensitive = True

    def __init__(self, settings: Settings):
        self.settings = settings
        self.warnings: list[str] = []
        self._load(settings.rules or {})

    # -- yükleme ve doğrulama --

    def _load(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            raise _err("üst seviye", "bir sözlük olmalı")
        _check_keys(raw, TOP_KEYS, "üst seviye")

        scores = raw.get("scores") or {}
        if not isinstance(scores, dict):
            raise _err("scores", "bir sözlük olmalı")
        _check_keys(scores, set(DEFAULT_SCORES), "scores")
        self.scores = dict(DEFAULT_SCORES)
        for k, v in scores.items():
            self.scores[k] = _conf(v, f"scores.{k}")

        self.course_root = expand(raw.get("course_root") or "~/Documents/Okul")
        dirs = raw.get("directories") or {}
        if not isinstance(dirs, dict):
            raise _err("directories", "sözlük olmalı")
        _check_keys(dirs, {"font", "project_root", "routes"}, "directories")
        for k in ("font", "project_root"):
            if k in dirs and (not isinstance(dirs[k], str) or not dirs[k].strip()):
                raise _err(f"directories.{k}", "yol metin olmalı")
        self.font_dir = expand(dirs["font"]) if dirs.get("font") else None
        self.project_root = expand(dirs["project_root"]) if dirs.get("project_root") else None
        self.dir_routes = self._load_dir_routes(dirs.get("routes"))
        self.courses = self._load_courses(raw.get("courses"))
        self.extensions = self._load_extensions(raw.get("extensions"))
        self.patterns = self._load_patterns(raw.get("patterns"))
        self.keywords = self._load_keywords(raw.get("keywords"))
        self.sensitive = self._load_sensitive(raw.get("sensitive"))

        # Hedefler settings.targets dışında kalıyorsa yükleme bozulmaz; uyarı verilir.
        ctx = Context(settings=self.settings)
        static = [("course_root", self.course_root, True)]
        if self.font_dir:
            static.append(("directories.font", self.font_dir, False))
        if self.project_root:
            static.append(("directories.project_root", self.project_root, False))
        static += [(f"extensions.{e}", t, False) for e, (t, _) in self.extensions.items()]
        this_year = str(time.localtime().tm_year)
        static += [(f"keywords.{k.name}", expand(k.target.replace("{year}", this_year)), False)
                   for k in self.keywords]
        static += [(f"directories.routes.{r.name}", r.target, False) for r in self.dir_routes]
        if self.sensitive.target:
            static.append(("sensitive.target", self.sensitive.target, False))
        for where, path, is_root in static:
            probe = path / "x" if is_root else path
            if not ctx.is_allowed(probe):
                self.warnings.append(f"{where}: {path} settings.targets içinde izinli değil")
        for w in self.warnings:
            log.warning("rules: %s", w)

    def _load_courses(self, raw: Any) -> list[Course]:
        if raw is None:
            return []
        if not isinstance(raw, dict):
            raise _err("courses", "ders kodu → {name, aliases} sözlüğü olmalı")
        out: list[Course] = []
        seen: set[str] = set()
        for code, spec in raw.items():
            where = f"courses.{code}"
            if not isinstance(code, str) or not _CODE_RE.match(code):
                raise _err(where, "ders kodu harf veya harf+rakam olmalı (örn. ENF1180, NYP)")
            if code.upper() in seen:
                raise _err(where, "ders kodu iki kez tanımlanmış")
            seen.add(code.upper())
            spec = spec or {}
            if isinstance(spec, str):
                spec = {"name": spec}
            if not isinstance(spec, dict):
                raise _err(where, "{name, aliases} sözlüğü olmalı")
            _check_keys(spec, {"name", "aliases", "folder_of", "folder"}, where)
            name = spec.get("name") or ""
            if not isinstance(name, str):
                raise _err(f"{where}.name", "metin olmalı")
            name = name.strip()
            aliases = [(a, compile_term(a)) for a in _str_list(spec.get("aliases"), f"{where}.aliases")]
            name_re = compile_term(name) if name else None
            folder_of = spec.get("folder_of")
            if folder_of is not None and (not isinstance(folder_of, str) or not folder_of.strip()):
                raise _err(f"{where}.folder_of", "başka bir ders kodu olmalı")
            folder = spec.get("folder")
            if folder is not None:
                if (not isinstance(folder, str) or not folder.strip() or "/" in folder
                        or folder.strip().startswith(".")):
                    raise _err(f"{where}.folder", "tek seviyeli bir klasör adı olmalı")
                if folder_of:
                    raise _err(f"{where}.folder", "folder_of ile birlikte kullanılamaz")
            out.append(Course(code.upper(), name, code.isalpha(), name_re, aliases,
                              folder_of.strip().upper() if folder_of else None,
                              folder.strip() if folder else None))
        by_code = {c.code: c for c in out}
        for c in out:
            if c.folder_of is None:
                continue
            where = f"courses.{c.code}.folder_of"
            if c.folder_of == c.code:
                raise _err(where, "ders kendi klasörünü gösteremez")
            if c.folder_of not in by_code:
                raise _err(where, f"tanımsız ders kodu: {c.folder_of}")
            if by_code[c.folder_of].folder_of is not None:
                raise _err(where, f"{c.folder_of} de başka bir klasörü gösteriyor; zincir yasak")
        return out

    def _load_extensions(self, raw: Any) -> dict[str, tuple[Path, float]]:
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise _err("extensions", "uzantı → hedef sözlüğü olmalı")
        out: dict[str, tuple[Path, float]] = {}
        for ext, spec in raw.items():
            where = f"extensions.{ext}"
            if not isinstance(ext, str) or not ext.strip(". "):
                raise _err(where, "uzantı boş olamaz")
            conf = self.scores["extension"]
            if isinstance(spec, dict):
                _check_keys(spec, {"target", "confidence"}, where)
                if "confidence" in spec:
                    conf = _conf(spec["confidence"], f"{where}.confidence")
                spec = spec.get("target")
            if not isinstance(spec, str) or not spec.strip():
                raise _err(where, "hedef yol metin olmalı")
            out[ext.strip(". ").lower()] = (expand(spec), conf)
        return out

    def _load_patterns(self, raw: Any) -> list[Pattern]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise _err("patterns", "liste olmalı")
        out: list[Pattern] = []
        for i, spec in enumerate(raw):
            where = f"patterns[{i}]"
            if not isinstance(spec, dict):
                raise _err(where, "sözlük olmalı")
            _check_keys(spec, {"name", "match", "target", "confidence", "extensions", "exif_boost"}, where)
            for req in ("match", "target"):
                if not isinstance(spec.get(req), str) or not spec[req].strip():
                    raise _err(where, f"'{req}' zorunlu bir metin")
            try:
                rx = re.compile(spec["match"], re.I)
            except re.error as e:
                raise _err(f"{where}.match", f"geçersiz regex: {e}") from None
            target = spec["target"]
            placeholders = set(re.findall(r"\{(\w+)\}", target))
            missing = placeholders - set(rx.groupindex)
            if missing:
                raise _err(f"{where}.target", f"regex'te olmayan grup(lar): {', '.join(sorted(missing))}")
            exif_keys: list[str] = []
            exif_conf = None
            if spec.get("exif_boost") is not None:
                eb = spec["exif_boost"]
                if not isinstance(eb, dict):
                    raise _err(f"{where}.exif_boost", "{keys, confidence} sözlüğü olmalı")
                _check_keys(eb, {"keys", "confidence"}, f"{where}.exif_boost")
                exif_keys = _str_list(eb.get("keys"), f"{where}.exif_boost.keys")
                if not exif_keys:
                    raise _err(f"{where}.exif_boost.keys", "en az bir EXIF alanı gerekli")
                exif_conf = _conf(eb.get("confidence"), f"{where}.exif_boost.confidence")
            out.append(Pattern(
                name=str(spec.get("name") or f"pattern{i}"),
                regex=rx,
                target=target,
                confidence=_conf(spec.get("confidence", 0.9), f"{where}.confidence"),
                extensions={e.lower().lstrip(".") for e in _str_list(spec.get("extensions"), f"{where}.extensions")},
                exif_keys=exif_keys,
                exif_confidence=exif_conf,
            ))
        return out

    def _load_keywords(self, raw: Any) -> list[KeywordCategory]:
        if raw is None:
            return []
        if not isinstance(raw, dict):
            raise _err("keywords", "kategori adı → ayarlar sözlüğü olmalı")
        out: list[KeywordCategory] = []
        allowed = {"target", "confidence", "name_bonus", "strong_hits", "strong_confidence", "terms",
                   "requires_any", "extensions", "only"}
        for name, spec in raw.items():
            where = f"keywords.{name}"
            if not isinstance(spec, dict):
                raise _err(where, "sözlük olmalı")
            _check_keys(spec, allowed, where)
            if not isinstance(spec.get("target"), str) or not spec["target"].strip():
                raise _err(where, "'target' zorunlu bir metin")
            terms = _str_list(spec.get("terms"), f"{where}.terms")
            if not terms:
                raise _err(f"{where}.terms", "en az bir anahtar kelime gerekli")
            strong_hits = spec.get("strong_hits", 3)
            if isinstance(strong_hits, bool) or not isinstance(strong_hits, int) or strong_hits < 1:
                raise _err(f"{where}.strong_hits", "pozitif tam sayı olmalı")
            target = spec["target"].strip()
            unknown = set(re.findall(r"\{(\w*)\}", target)) - {"year"}
            if unknown:
                raise _err(f"{where}.target", f"sadece {{year}} kullanılabilir: {', '.join(sorted(unknown))}")
            only = spec.get("only")
            if only is not None and only not in ("files", "dirs"):
                raise _err(f"{where}.only", "'files' veya 'dirs' olmalı")
            exts = {e.lower().lstrip(".") for e in _str_list(spec.get("extensions"), f"{where}.extensions")}
            if exts and only == "dirs":
                raise _err(f"{where}.extensions", "only: dirs ile birlikte kullanılamaz")
            out.append(KeywordCategory(
                name=str(name),
                target=target,
                confidence=_conf(spec.get("confidence", 0.7), f"{where}.confidence"),
                name_bonus=_conf(spec.get("name_bonus", 0.05), f"{where}.name_bonus"),
                strong_hits=strong_hits,
                strong_confidence=_conf(spec.get("strong_confidence", 0.88), f"{where}.strong_confidence"),
                terms=[(t, compile_term(t)) for t in terms],
                requires_any=[compile_term(t) for t in
                              _str_list(spec.get("requires_any"), f"{where}.requires_any")],
                extensions=exts,
                only=only,
            ))
        return out

    def _load_dir_routes(self, raw: Any) -> list[DirRoute]:
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise _err("directories.routes", "liste olmalı")
        out: list[DirRoute] = []
        for i, spec in enumerate(raw):
            where = f"directories.routes[{i}]"
            if not isinstance(spec, dict):
                raise _err(where, "sözlük olmalı")
            _check_keys(spec, {"name", "match", "markers", "target", "confidence"}, where)
            if not isinstance(spec.get("target"), str) or not spec["target"].strip():
                raise _err(where, "'target' zorunlu bir metin")
            rx = None
            if spec.get("match") is not None:
                if not isinstance(spec["match"], str) or not spec["match"].strip():
                    raise _err(f"{where}.match", "regex metni olmalı")
                try:
                    rx = re.compile(spec["match"])
                except re.error as e:
                    raise _err(f"{where}.match", f"geçersiz regex: {e}") from None
            markers = set(_str_list(spec.get("markers"), f"{where}.markers"))
            if rx is None and not markers:
                raise _err(where, "'match' veya 'markers' gerekli")
            out.append(DirRoute(
                name=str(spec.get("name") or f"route{i}"),
                regex=rx,
                markers=markers,
                target=expand(spec["target"]),
                confidence=_conf(spec.get("confidence", 0.75), f"{where}.confidence"),
            ))
        return out

    def _load_sensitive(self, raw: Any) -> SensitiveRules:
        if raw is None:
            return SensitiveRules(target=None, tc_kimlik=False)
        if not isinstance(raw, dict):
            raise _err("sensitive", "sözlük olmalı")
        _check_keys(raw, {"target", "confidence", "weak_confidence", "tc_kimlik", "tc_context",
                          "phrase_sets"}, "sensitive")
        target = raw.get("target")
        if not isinstance(target, str) or not target.strip():
            raise _err("sensitive", "'target' zorunlu bir metin")
        sets_raw = raw.get("phrase_sets") or []
        if not isinstance(sets_raw, list):
            raise _err("sensitive.phrase_sets", "liste listesi olmalı")
        phrase_sets = []
        for i, ps in enumerate(sets_raw):
            phrases = _str_list(ps, f"sensitive.phrase_sets[{i}]")
            if not phrases:
                raise _err(f"sensitive.phrase_sets[{i}]", "boş olamaz")
            phrase_sets.append([(p, compile_term(p)) for p in phrases])
        tc = raw.get("tc_kimlik", True)
        if not isinstance(tc, bool):
            raise _err("sensitive.tc_kimlik", "true/false olmalı")
        return SensitiveRules(
            target=expand(target),
            confidence=_conf(raw.get("confidence", 0.9), "sensitive.confidence"),
            weak_confidence=_conf(raw.get("weak_confidence", 0.55), "sensitive.weak_confidence"),
            tc_kimlik=tc,
            tc_context=[compile_term(t) for t in _str_list(raw.get("tc_context"), "sensitive.tc_context")],
            phrase_sets=phrase_sets,
        )

    # -- sınıflandırma --

    def classify(self, item: FileItem, ctx: Context) -> list[Candidate]:
        try:
            return self._classify(item, ctx)
        except Exception:  # sözleşme: istisna fırlatma
            log.exception("rules: %s sınıflandırılamadı", item.name)
            return []

    def _classify(self, item: FileItem, ctx: Context) -> list[Candidate]:
        t = _texts(item)
        raw: list[Candidate] = []
        raw += self._sensitive(item, t)
        if item.is_dir:
            raw += self._directory(item, t)
        else:
            raw += self._extension(item)
            raw += self._patterns(item, t)
        raw += self._courses(item, t)
        raw += self._keywords(item, t)

        out = self._merge([c for c in raw if ctx.is_allowed(c.target)])
        if FLAG_DUPLICATE in item.flags:
            orig = item.duplicate_of.name if item.duplicate_of else "?"
            for c in out:
                c.reason += f" (duplikat: {orig})"
        return out

    @staticmethod
    def _cand(target: Path, conf: float, reason: str) -> Candidate:
        target = Path(target)
        return Candidate(target=target, confidence=round(min(conf, 1.0), 4), reason=reason,
                         source=SOURCE, new_folder=not target.is_dir())

    @staticmethod
    def _merge(cands: list[Candidate]) -> list[Candidate]:
        """Aynı hedef için en yüksek güveni tutar, gerekçeleri birleştirir."""
        by_target: dict[Path, list[Candidate]] = {}
        for c in cands:
            by_target.setdefault(c.target.absolute(), []).append(c)
        out = []
        for group in by_target.values():
            group.sort(key=lambda c: c.confidence, reverse=True)
            best = group[0]
            reasons: list[str] = []
            for c in group:
                if c.reason not in reasons:
                    reasons.append(c.reason)
            out.append(Candidate(best.target, best.confidence, "; ".join(reasons[:_REASON_LIMIT]),
                                 SOURCE, best.new_folder))
        return sorted(out, key=lambda c: c.confidence, reverse=True)

    # hassas veri
    def _sensitive(self, item: FileItem, t: _Texts) -> list[Candidate]:
        s = self.sensitive
        if s.target is None:
            return []
        found: list[tuple[float, str]] = []
        if s.tc_kimlik:
            if _has_tc(t.name_raw):
                found.append((s.confidence, "ad: TC kimlik no tespit edildi"))
            elif _has_tc(t.text_raw) or _has_tc(t.title_raw):
                if any(rx.search(t.text) or rx.search(t.title) for rx in s.tc_context):
                    found.append((s.confidence, "içerik: TC kimlik no tespit edildi"))
                else:
                    found.append((s.weak_confidence, "içerik: TC kimlik no olabilecek sayı tespit edildi"))
        hay = t.all_folded
        for ps in s.phrase_sets:
            if all(rx.search(hay) for _, rx in ps):
                found.append((s.confidence, "hassas belge: " + " + ".join(p for p, _ in ps)))
                break
        if not found:
            return []
        item.flags.add(FLAG_SENSITIVE)
        return [self._cand(s.target, conf, reason) for conf, reason in found]

    # klasörler
    def _directory(self, item: FileItem, t: _Texts) -> list[Candidate]:
        sc = self.scores
        if item.dir_kind == DirKind.FONT and self.font_dir:
            return [self._cand(self.font_dir, sc["font_dir"], "klasör: font klasörü")]
        # Hedefler kökün kendisi: mover klasörü hedefin İÇİNE taşır, alt klasör önerilirse
        # ~/Projeler/X/X_v1.0.0 gibi iç içe yapı oluşur.
        out = []
        markers = set(item.dir_markers)
        for r in self.dir_routes:
            hit_marker = sorted(r.markers & markers)
            hit_name = r.regex.search(t.name) if r.regex else None
            if hit_marker or hit_name:
                why = f"işaret {hit_marker[0]}" if hit_marker else f"ad '{hit_name.group(0)}'"
                out.append(self._cand(r.target, r.confidence, f"klasör: {r.name} ({why})"))
        if item.dir_kind == DirKind.PROJECT and self.project_root:
            clean = clean_project_name(t.name_raw)
            if clean:
                shown = ", ".join(m for m in item.dir_markers if m != "nested_same_name")[:60]
                out.append(self._cand(self.project_root, sc["project_dir"],
                                      f"klasör: proje {clean} ({shown or 'işaret dosyası'})"))
        return out

    # uzantı
    def _extension(self, item: FileItem) -> list[Candidate]:
        ext = item.extension.lower()
        if ext in self.extensions:
            target, conf = self.extensions[ext]
            return [self._cand(target, conf, f"uzantı: .{ext}")]
        return []

    # ad kalıpları
    def _patterns(self, item: FileItem, t: _Texts) -> list[Candidate]:
        out = []
        max_year = time.localtime().tm_year + 1
        for p in self.patterns:
            if p.extensions and item.extension.lower() not in p.extensions:
                continue
            m = p.regex.search(t.name_raw) or p.regex.search(t.name)
            if not m:
                continue
            groups = {k: v for k, v in m.groupdict().items() if v is not None}
            if "year" in groups and not (groups["year"].isdigit() and 1990 <= int(groups["year"]) <= max_year):
                continue
            try:
                target = expand(p.target.format(**groups))
            except (KeyError, IndexError, ValueError):
                continue
            conf = p.confidence
            reason = f"ad kalıbı: {p.name}"
            exif = item.extracted.exif if item.extracted else {}
            if p.exif_confidence is not None and all(exif.get(k) for k in p.exif_keys):
                conf = max(conf, p.exif_confidence)
                reason += " + EXIF " + " ".join(exif[k] for k in p.exif_keys)
            out.append(self._cand(target, conf, reason))
        return out

    # dersler
    def _course_target(self, course: Course) -> Path:
        """Kökte '<KOD>...' ile başlayan klasör varsa onu, yoksa '<KOD> <Ad>' döndürür.

        folder_of tanımlıysa o dersin klasörü kullanılır (CENG222 → BLM2011 klasörü).
        """
        if course.folder_of:
            course = next(c for c in self.courses if c.code == course.folder_of)
        root = self.course_root
        try:
            if root.is_dir():
                rx = re.compile(r"^" + re.escape(fold(course.code)) + r"(?![a-z0-9])")
                want = fold(course.folder) if course.folder else None
                for child in sorted(root.iterdir()):
                    if child.is_dir() and (rx.match(fold(child.name)) or fold(child.name) == want):
                        return child
        except OSError:
            pass
        return root / course.folder_name

    def _courses(self, item: FileItem, t: _Texts) -> list[Candidate]:
        if not self.courses:
            return []
        sc = self.scores
        best: dict[str, tuple[float, str]] = {}

        def offer(course: Course, conf: float, reason: str) -> None:
            if course.code not in best or conf > best[course.code][0]:
                best[course.code] = (conf, reason)

        # 1) kod adda
        for c in self.courses:
            if c.loose_re.search(t.name):
                offer(c, sc["code_in_name"], f"ad: ders kodu {c.code}")

        # 2) kod başlık + metinde: en sık geçen
        counts: Counter[str] = Counter()
        in_title: set[str] = set()
        for c in self.courses:
            if c.letters_only:
                n_title = len(c.strict_re.findall(t.title_raw))
                n_text = len(c.strict_re.findall(t.text_raw))
            else:
                n_title = len(c.loose_re.findall(t.title))
                n_text = len(c.loose_re.findall(t.text))
            if n_title + n_text:
                counts[c.code] = n_title + n_text
                if n_title:
                    in_title.add(c.code)
        if counts:
            ranked = counts.most_common()
            top_code, top_n = ranked[0]
            dominant = len(ranked) == 1 or top_n >= 2 * ranked[1][1]
            by_code = {c.code: c for c in self.courses}
            if dominant:
                key = "code_in_title" if top_code in in_title else "code_in_text"
                offer(by_code[top_code], sc[key], f"içerik: ders kodu {top_code} ({top_n} kez)")
            else:
                for code, n in ranked[:2]:
                    offer(by_code[code], sc["code_ambiguous"],
                          f"içerik: birden çok ders kodu, {code} ({n} kez)")

        # 3) kod arşiv içi adlarda
        if t.members:
            mcounts = Counter({c.code: len(c.loose_re.findall(t.members)) for c in self.courses})
            mcounts = +mcounts
            if mcounts:
                code, n = mcounts.most_common(1)[0]
                c = next(x for x in self.courses if x.code == code)
                offer(c, sc["code_in_members"], f"arşiv: ders kodu {code} ({n} dosya adında)")

        # 4) ders adı ve eşanlamlılar
        for c in self.courses:
            if c.name_re is not None:
                if c.name_re.search(t.name):
                    offer(c, sc["name_in_name"], f"ad: ders adı '{c.name}'")
                elif c.name_re.search(t.title):
                    offer(c, sc["name_in_title"], f"başlık: ders adı '{c.name}'")
                elif c.name_re.search(t.text):
                    offer(c, sc["name_in_text"], f"içerik: ders adı '{c.name}'")
            hits_name = [a for a, rx in c.aliases if rx.search(t.name)]
            hits_title = [a for a, rx in c.aliases if rx.search(t.title)]
            hits_text = [a for a, rx in c.aliases if rx.search(t.text)]
            if hits_name:
                offer(c, sc["alias_in_name"], f"ad: '{hits_name[0]}' → {c.code}")
            elif hits_title:
                offer(c, sc["alias_in_title"], f"başlık: '{hits_title[0]}' → {c.code}")
            elif hits_text:
                distinct = len(set(hits_text))
                conf = sc["alias_in_text"] + (0.05 if distinct >= 2 else 0.0)
                conf = min(conf, sc["alias_in_name"])
                offer(c, conf, f"içerik: {', '.join(repr(a) for a in hits_text[:3])} → {c.code}")

        by_code = {c.code: c for c in self.courses}
        return [self._cand(self._course_target(by_code[code]), conf, reason)
                for code, (conf, reason) in best.items()]

    # anahtar kelimeler
    def _keywords(self, item: FileItem, t: _Texts) -> list[Candidate]:
        out = []
        hays = (t.name, t.title, t.text)
        for k in self.keywords:
            if k.only == ("files" if item.is_dir else "dirs"):
                continue
            if k.extensions and (item.is_dir or item.extension.lower() not in k.extensions):
                continue
            if k.requires_any and not any(rx.search(h) for rx in k.requires_any for h in hays):
                continue
            in_name: list[str] = []
            in_other: list[str] = []
            for term, rx in k.terms:
                for hay, bucket in ((t.name, in_name), (t.title, in_other), (t.text, in_other)):
                    m = rx.search(hay)
                    if m:
                        # regex terimlerinde kalıp yerine eşleşen metni göster
                        bucket.append(m.group(0).strip() if term.startswith("re:") else term)
                        break
            hits = in_name + in_other
            if not hits:
                continue
            if len(hits) >= k.strong_hits:
                conf = k.strong_confidence
            else:
                conf = k.confidence + (k.name_bonus if in_name else 0.0)
            shown = ", ".join(hits[:3])
            more = f" +{len(hits) - 3}" if len(hits) > 3 else ""
            where = "ad" if in_name and not in_other else ("içerik" if not in_name else "ad+içerik")
            year = time.localtime(item.mtime).tm_year if item.mtime else time.localtime().tm_year
            target = expand(k.target.replace("{year}", str(year)))
            out.append(self._cand(target, conf, f"{where}: {k.name} ({shown}{more})"))
        return out


CLASSIFIER = RulesClassifier
