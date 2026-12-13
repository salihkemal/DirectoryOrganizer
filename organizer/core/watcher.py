"""Downloads izleyicisi (F2).

Döngü her `watcher.poll_seconds` saniyede klasörün üst seviyesine ucuz bir bakış atar
(os.scandir + stat; inotify/watchdog bağımlılığı yok). Bir öğe işlenmeye ancak şu
koşullarda alınır:

- Gizli değildir, yarım indirme (.crdownload, .part ...) veya onun hedef adı değildir,
  inceleme klasörü değildir.
- İmzası (dosyada boyut + mtime; klasörde ayrıca toplam ağaç boyutu)
  `stable_seconds + settle_seconds` boyunca değişmemiştir. Yani indirme bitmiş ve
  kullanıcının dosyayı hemen açabilmesi için bir süre beklenmiştir.
- Watcher başlarken klasörde zaten olan öğeler (backlog) varsayılan olarak hiç
  işlenmez. Bunlar için `organizer scan` kullanılır. `--backlog` bunu değiştirir.
- Kullanıcının geri aldığı bir taşımanın dosyası (undo ile Downloads'a dönmüş,
  mtime'ı değişmemiş) tekrar taşınmaz.

İşlenen her öğe (SKIP dahil) "işlendi" olarak hatırlanır. İmzası değişmedikçe tekrar
sınıflandırılmaz, bu yüzden LLM aynı dosya için bir daha çağrılmaz.

Bellek: isolate=True (servis modu) ise her işleme turu ayrı bir alt süreçte
(multiprocessing spawn) sınıflandırılır. torch/CLIP/e5 belleği tur bitince işletim
sistemine tamamen döner; boşta watcher ~50 MB tutar. Bedeli her turda birkaç saniyelik
model yükleme süresidir (indirmeler seyrek olduğundan önemsiz). Öğeler seri işlenir
(aynı anda en fazla bir LLM çağrısı).
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from organizer.classifiers.base import Context
from organizer.core.apply import Applied, apply_decisions
from organizer.core.config import Settings
from organizer.core.grouping import _tree_size, scan
from organizer.core.journal import Journal
from organizer.core.models import Action, Decision
from organizer.core import pipeline

log = logging.getLogger(__name__)

Sig = tuple


@dataclass
class TickResult:
    decisions: list[Decision] = field(default_factory=list)
    skipped_undone: list[str] = field(default_factory=list)
    applied: Applied | None = None


def classify_items(settings: Settings, items: list) -> tuple[list[Decision], list[str]]:
    """Sınıflandırıcıları yükler, öğeleri sınıflandırır, modelleri bırakır."""
    loaded = pipeline.load_classifiers(settings)
    errors = list(loaded.errors)
    try:
        ctx = Context(settings=settings)
        return [pipeline.classify_item(it, loaded.classifiers, ctx) for it in items], errors
    finally:
        del loaded
        gc.collect()
        _free_accelerator()


def _classify_isolated(settings: Settings, items: list) -> tuple[list[Decision], list[str]]:
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        return pool.apply(classify_items, (settings, items))


def _free_accelerator() -> None:
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - sürücüye bağlı
            pass


class Watcher:
    def __init__(
        self,
        settings: Settings,
        *,
        apply: bool = True,
        backlog: bool = False,
        clock: Callable[[], float] = time.time,
        out: Callable[[str], None] = print,
        describe: Callable[[object], str] = lambda item: "",
        on_applied: Callable[[Applied], None] | None = None,
        isolate: bool = False,
    ):
        self.settings = settings
        self.watch_dir = settings.watch_dir
        self.apply = apply
        self.clock = clock
        self.out = out
        self.describe = describe
        self.on_applied = on_applied
        self.isolate = isolate
        self.suffixes = [s.lower() for s in settings.watcher.ignore_suffixes]
        # ad → (tam imza, imzanın ilk görüldüğü an)
        self.pending: dict[str, tuple[Sig, float]] = {}
        # ad → işlendiği andaki ucuz imza
        self.done: dict[str, Sig] = {}
        self.baseline: set[str] = set() if backlog else set(self._entries())
        self.stop_event = threading.Event()

    # --- klasöre ucuz bakış ------------------------------------------------

    def _entries(self) -> dict[str, os.stat_result]:
        out: dict[str, os.stat_result] = {}
        try:
            it = list(os.scandir(self.watch_dir))
        except OSError as e:
            log.warning("izlenen klasör okunamadı: %s", e)
            return out
        names = {e.name for e in it}
        partial_targets = {n[: -len(s)] for n in names for s in self.suffixes if n.lower().endswith(s)}
        review = self.settings.review_dir
        for e in it:
            n = e.name
            if n.startswith(".") or n in partial_targets:
                continue
            if any(n.lower().endswith(s) for s in self.suffixes):
                continue
            if Path(e.path).absolute() == review:
                continue
            try:
                if e.is_symlink():
                    continue
                out[n] = e.stat(follow_symlinks=False)
            except OSError:
                continue
        return out

    @staticmethod
    def _cheap_sig(st: os.stat_result) -> Sig:
        return (st.st_size, st.st_mtime_ns)

    def _full_sig(self, name: str, st: os.stat_result) -> Sig:
        cheap = self._cheap_sig(st)
        if os.path.isdir(self.watch_dir / name):
            # Klasörün içine yazılırken (zip açma) üst klasörün mtime'ı değişmeyebilir
            return cheap + (_tree_size(self.watch_dir / name, self.settings.extract.dir_scan_limit * 20),)
        return cheap

    # --- tek tur -----------------------------------------------------------

    def ready(self) -> set[str]:
        """İmzaları güncelleyip işlenmeye hazır adları döndürür."""
        now = self.clock()
        entries = self._entries()
        for d in (self.pending, self.done):
            for n in list(d):
                if n not in entries:
                    del d[n]
        self.baseline &= set(entries)
        wait = self.settings.watcher.stable_seconds + self.settings.watcher.settle_seconds
        ready: set[str] = set()
        for name, st in entries.items():
            if name in self.baseline:
                continue
            if self.done.get(name) == self._cheap_sig(st):
                continue
            self.done.pop(name, None)
            try:
                sig = self._full_sig(name, st)
            except OSError:
                continue
            prev = self.pending.get(name)
            if prev is None or prev[0] != sig:
                self.pending[name] = (sig, now)
            elif now - prev[1] >= wait:
                ready.add(name)
        return ready

    def tick(self) -> TickResult:
        names = self.ready()
        if not names:
            return TickResult()
        try:
            return self.process(names)
        finally:
            entries = self._entries()
            for n in names:
                self.pending.pop(n, None)
                if n in entries:  # taşınmayan (SKIP, hata, geri alınmış) öğe tekrar işlenmez
                    self.done[n] = self._cheap_sig(entries[n])

    def process(self, names: set[str]) -> TickResult:
        res = TickResult()
        settings = self.settings
        result = scan(self.watch_dir, settings, names=names)
        if not result.items:
            return res
        items = []
        if settings.journal_path.exists():
            j = Journal(settings.journal_path)
            try:
                for it in result.items:
                    if j.was_undone(it.path, it.mtime):
                        res.skipped_undone.append(it.name)
                        self.out(f"↩ geri alınmıştı, dokunulmadı: {it.name}")
                    else:
                        items.append(it)
            finally:
                j.close()
        else:
            items = list(result.items)
        if not items:
            return res

        run = _classify_isolated if self.isolate else classify_items
        decisions, errors = run(settings, items)
        for e in errors:
            self.out(f"sınıflandırıcı yüklenemedi: {e}")
        for d in decisions:
            res.decisions.append(d)
            self._report(d)

        if self.apply:
            res.applied = apply_decisions(
                res.decisions, settings, mode="watch", watch_dir=self.watch_dir,
                describe=self.describe,
                on_move=lambda name, dst: self.out(f"✓ {name} → {_short(dst)}"),
                on_error=lambda msg: self.out(f"✗ {msg}"),
            )
            if res.applied.new_suggestions:
                self.out(f"{res.applied.new_suggestions} yeni öneri; bekleyen: "
                         f"{res.applied.pending} (organizer review)")
            if self.on_applied:
                self.on_applied(res.applied)
        return res

    def _report(self, d: Decision) -> None:
        label = {Action.MOVE: "TAŞI", Action.SUGGEST: "ÖNER", Action.REVIEW: "İNCELE",
                 Action.SKIP: "-"}[d.action]
        line = f"{label:<6} {d.item.name}"
        if d.action != Action.SKIP and d.chosen:
            line += f" → {_short(d.target)} ({d.chosen.confidence:.2f} {d.chosen.source})"
        if not self.apply:
            line += "  [dry-run]"
        self.out(line)

    # --- döngü -------------------------------------------------------------

    def run(self, *, max_ticks: int | None = None) -> None:
        poll = self.settings.watcher.poll_seconds
        mode = "uygula" if self.apply else "dry-run"
        self.out(f"İzleniyor: {_short(self.watch_dir)} ({mode}, {poll:g} sn aralık, "
                 f"{len(self.baseline)} mevcut öğe yok sayılıyor)")
        n = 0
        while not self.stop_event.is_set():
            try:
                self.tick()
            except Exception:  # tek bir hata izlemeyi durdurmaz
                log.exception("watcher turu başarısız")
            n += 1
            if max_ticks is not None and n >= max_ticks:
                break
            self.stop_event.wait(poll)

    def stop(self) -> None:
        self.stop_event.set()


def _short(p: Path | None) -> str:
    if p is None:
        return "-"
    s = str(p)
    home = str(Path.home())
    return "~" + s[len(home):] if s.startswith(home) else s
