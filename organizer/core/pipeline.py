"""Tarama → çıkarma → sınıflandırma → karar."""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from organizer.classifiers.base import Classifier, Context
from organizer.core.config import Settings
from organizer.core.extract import extract
from organizer.core.grouping import scan
from organizer.core.models import (
    FLAG_CONTAINS_VENV,
    FLAG_SENSITIVE,
    Action,
    Candidate,
    Decision,
    DirKind,
    FileItem,
)

log = logging.getLogger(__name__)

# Bu türdeki klasörler hiçbir zaman otomatik taşınmaz; en fazla öneri olur.
NEVER_AUTO_DIR_KINDS = {DirKind.VENV, DirKind.SDK, DirKind.PROJECT}


@dataclass
class LoadedClassifiers:
    classifiers: list[Classifier] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)   # modülü henüz yok (F1)
    errors: list[str] = field(default_factory=list)    # yüklenirken hata verdi


def load_classifiers(settings: Settings) -> LoadedClassifiers:
    out = LoadedClassifiers()
    for name in settings.classifiers:
        try:
            mod = importlib.import_module(f"organizer.classifiers.{name}")
        except ModuleNotFoundError as e:
            if e.name == f"organizer.classifiers.{name}":
                out.missing.append(name)
            else:
                out.errors.append(f"{name}: bağımlılık eksik ({e.name})")
            continue
        try:
            factory = getattr(mod, "CLASSIFIER")
            out.classifiers.append(factory(settings))
        except Exception as e:
            out.errors.append(f"{name}: {type(e).__name__}: {e}")
    return out


def _combine(cands: list[Candidate]) -> list[Candidate]:
    """Aynı hedefi öneren farklı katmanların güvenini birleştirir: 1 - Π(1 - c)."""
    by_target: dict[Path, list[Candidate]] = {}
    for c in cands:
        by_target.setdefault(Path(c.target).absolute(), []).append(c)
    merged: list[Candidate] = []
    for target, group in by_target.items():
        best = max(group, key=lambda c: c.confidence)
        sources = {c.source for c in group}
        if len(sources) == 1:
            merged.append(best)
            continue
        miss = 1.0
        for src in sources:
            miss *= 1 - max(c.confidence for c in group if c.source == src)
        merged.append(Candidate(
            target=target, confidence=round(1 - miss, 4),
            reason=" + ".join(c.reason for c in group), source="+".join(sorted(sources)),
            new_folder=best.new_folder,
        ))
    return sorted(merged, key=lambda c: c.confidence, reverse=True)


def decide(item: FileItem, candidates: list[Candidate], ctx: Context) -> Decision:
    th = ctx.settings.thresholds
    notes: list[str] = []
    valid = []
    for c in candidates:
        if ctx.is_allowed(c.target):
            valid.append(c)
        else:
            notes.append(f"izinsiz hedef reddedildi ({c.source}): {c.target}")
    ranked = _combine(valid)
    if not ranked:
        return Decision(item, Action.SKIP, candidates=candidates,
                        note="; ".join(notes) or "aday yok")
    best = ranked[0]
    if best.confidence >= th.auto_move:
        action = Action.MOVE
    elif best.confidence >= th.suggest:
        action = Action.SUGGEST
    elif best.new_folder:
        # Yeni klasör fikri düşük güvenle de olsa kullanıcıya sorulur (bildirim + kuyruk);
        # _İncele'ye atılmaz. Onaysız hiçbir zaman yeni klasör açılmaz.
        action = Action.SUGGEST
        notes.append("yeni klasör önerisi (düşük güven)")
    else:
        return Decision(item, Action.REVIEW, target=ctx.settings.review_dir, chosen=best,
                        candidates=ranked, note="; ".join(notes) or "düşük güven")

    if action == Action.MOVE and item.is_dir and (
        item.dir_kind in NEVER_AUTO_DIR_KINDS or FLAG_CONTAINS_VENV in item.flags
    ):
        action = Action.SUGGEST
        notes.append(f"{item.dir_kind.value} klasörü otomatik taşınmaz")
    return Decision(item, action, target=best.target, chosen=best, candidates=ranked,
                    note="; ".join(notes))


def classify_item(item: FileItem, classifiers: list[Classifier], ctx: Context) -> Decision:
    if item.extracted is None:
        extract(item, ctx.settings.extract)
    all_cands: list[Candidate] = []
    errors: list[str] = []
    for clf in classifiers:
        if FLAG_SENSITIVE in item.flags and not clf.accepts_sensitive:
            continue
        ctx.prior = list(all_cands)
        try:
            cands = clf.classify(item, ctx) or []
        except Exception as e:  # bir katmanın hatası taramayı durdurmaz
            log.exception("%s sınıflandırıcısı %s için hata verdi", clf.name, item.name)
            errors.append(f"{clf.name}: {type(e).__name__}: {e}")
            continue
        all_cands.extend(cands)
        if any(c.confidence >= ctx.settings.thresholds.auto_move and ctx.is_allowed(c.target)
               for c in cands):
            break  # yeterince emin; pahalı katmanlara gerek yok
    d = decide(item, all_cands, ctx)
    if errors:
        d.note = "; ".join(filter(None, [d.note, *errors]))
    return d


def run(settings: Settings, watch_dir: Path | None = None, *, settle: bool = False):
    """Klasörü tarayıp her öğe için karar üretir. Hiçbir dosyaya dokunmaz."""
    loaded = load_classifiers(settings)
    ctx = Context(settings=settings)
    result = scan(watch_dir or settings.watch_dir, settings, settle=settle)
    decisions = [classify_item(it, loaded.classifiers, ctx) for it in result.items]
    return decisions, result, loaded
