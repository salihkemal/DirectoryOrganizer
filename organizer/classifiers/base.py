"""Sınıflandırıcı sözleşmesi.

Her katman (rules, semantic, llm) bu protokole uyan bir sınıf sağlar ve
`organizer.classifiers.<ad>` modülünde `CLASSIFIER` adıyla bir fabrika fonksiyonu
veya sınıf dışa verir:

    CLASSIFIER = RulesClassifier   # CLASSIFIER(settings: Settings) -> Classifier

Ağır modeller (embedding, CLIP, LLM) yapıcıda değil ilk classify() çağrısında
yüklenmelidir; böylece hiç gerekmeyen taramalarda bellek harcanmaz.

Pipeline sınıflandırıcıları settings.classifiers sırasıyla çalıştırır. Bir
sınıflandırıcı auto_move eşiğini geçen bir aday döndürürse sonrakiler çağrılmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from organizer.core.config import Settings, Target
from organizer.core.models import Candidate, FileItem


@dataclass
class Context:
    settings: Settings
    # Önceki katmanların adayları; sonraki katman bunları ipucu olarak kullanabilir.
    prior: list[Candidate] = field(default_factory=list)

    @property
    def targets(self) -> list[Target]:
        return self.settings.targets

    def resolve_target(self, path: Path) -> Target | None:
        """path izinli bir hedefse onu kapsayan Target'ı döndürür, değilse None."""
        p = Path(path).absolute()
        for t in self.targets:
            if p == t.path:
                return t
            if t.children_are_targets and p.parent == t.path:
                return t
        return None

    def is_allowed(self, path: Path) -> bool:
        return self.resolve_target(path) is not None

    def existing_target_dirs(self) -> list[Path]:
        """Diskte var olan tüm geçerli hedef klasörler (children_are_targets kökleri açılmış)."""
        out: list[Path] = []
        for t in self.targets:
            out.append(t.path)
            if t.children_are_targets and t.path.is_dir():
                out.extend(
                    sorted(c for c in t.path.iterdir() if c.is_dir() and not c.name.startswith("."))
                )
        return out


@runtime_checkable
class Classifier(Protocol):
    name: str
    # False ise FLAG_SENSITIVE taşıyan öğeler bu sınıflandırıcıya hiç verilmez (örn. llm).
    accepts_sensitive: bool

    def classify(self, item: FileItem, ctx: Context) -> list[Candidate]:
        """Aday listesi döndürür. Emin değilse boş liste döndürür; istisna fırlatmaz."""
        ...
