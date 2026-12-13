"""organizer komut satırı.

    organizer scan [KLASÖR]            # dry-run: ne yapılacağını gösterir, dokunmaz
    organizer scan --apply             # MOVE/REVIEW kararlarını onaydan sonra uygular,
                                       # SUGGEST kararlarını öneri kuyruğuna ekler, bildirir
    organizer scan --apply --no-notify # masaüstü bildirimi göstermeden
    organizer review                   # öneri kuyruğunu tek tek onayla/düzelt/reddet
    organizer extract DOSYA            # tek dosyanın çıkarılan bilgisini gösterir (debug)
    organizer history [-n 20] [-v]     # son taşımalar (-v: batch id'leri)
    organizer undo [--last N]          # son N taşıma grubunu geri alır
    organizer undo --batch ID          # belirli bir batch'i geri alır (bildirimdeki [Geri al])
    organizer ground-truth [KLASÖR]    # eval için doldurulacak şablon üretir
    organizer watch [--dry-run]        # Downloads'ı izler, yeni gelenleri işler (F2)
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from organizer.classifiers.base import Context
from organizer.core.apply import apply_decisions, split
from organizer.core.config import ConfigError, Settings, expand, load_settings
from organizer.core.extract import extract, split_extension
from organizer.core.grouping import scan as scan_dir
from organizer.core.journal import Journal
from organizer.core.models import FLAG_DUPLICATE, Action, Candidate, Decision, FileItem, ItemKind
from organizer.core.mover import MoveError, execute, undo_batch
from organizer.core.pipeline import run
from organizer.core.queue import (
    ACCEPTED,
    PENDING,
    CORRECTED,
    REJECTED,
    STALE,
    TRASHED,
    Suggestion,
    SuggestionQueue,
    stale_reason,
)
from organizer.ui.notify import MovedItem, Notifier

ACTION_LABEL = {
    Action.MOVE: "TAŞI",
    Action.SUGGEST: "ÖNER",
    Action.REVIEW: "İNCELE",
    Action.SKIP: "-",
}


def _human(n: int) -> str:
    for unit in ("B", "K", "M", "G"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}T"


def _short_home(p: Path | None) -> str:
    if p is None:
        return ""
    s = str(p)
    home = str(Path.home())
    return "~" + s[len(home):] if s.startswith(home) else s


def describe(item: FileItem) -> str:
    parts: list[str] = []
    if item.kind == ItemKind.DIRECTORY:
        parts.append(f"klasör:{item.dir_kind.value}")
        if item.dir_markers:
            parts.append(",".join(item.dir_markers[:5]))
    else:
        ex = item.extracted
        if ex:
            if ex.mime:
                short = ex.mime.split("/")[-1]
                if "officedocument" in short:
                    short = item.extension or "office"
                parts.append(short[:24])
            if ex.page_count:
                parts.append(f"{ex.page_count}sf")
            if ex.word_count:
                parts.append(f"{ex.word_count}kel")
            if ex.exif.get("Model"):
                parts.append(ex.exif["Model"])
            if ex.archive_members:
                parts.append(f"arşiv:{len(ex.archive_members)}")
            if ex.errors:
                parts.append("hata!")
        if item.kind == ItemKind.GROUP:
            parts.append("+" + ",".join(m.name for m in item.members[1:]))
    if item.flags:
        parts.append("[" + ",".join(sorted(item.flags)) + "]")
    if item.duplicate_of:
        parts.append(f"= {item.duplicate_of.name}")
    return " ".join(parts)


def _decision_dict(d: Decision) -> dict:
    it = d.item
    ex = it.extracted
    return {
        "name": it.name,
        "kind": it.kind.value,
        "dir_kind": it.dir_kind.value if it.dir_kind else None,
        "members": [m.name for m in it.members],
        "size": it.size,
        "flags": sorted(it.flags),
        "duplicate_of": str(it.duplicate_of) if it.duplicate_of else None,
        "mime": ex.mime if ex else None,
        "title": ex.title if ex else None,
        "word_count": ex.word_count if ex else 0,
        "exif": ex.exif if ex else {},
        "errors": ex.errors if ex else [],
        "action": d.action.value,
        "target": str(d.target) if d.target else None,
        "confidence": d.chosen.confidence if d.chosen else None,
        "source": d.chosen.source if d.chosen else None,
        "reason": d.chosen.reason if d.chosen else None,
        "note": d.note,
    }


def cmd_scan(args, settings) -> int:
    watch_dir = expand(args.dir) if args.dir else settings.watch_dir
    decisions, result, loaded = run(settings, watch_dir)

    if args.json:
        json.dump({
            "watch_dir": str(watch_dir),
            "classifiers": [c.name for c in loaded.classifiers],
            "missing_classifiers": loaded.missing,
            "classifier_errors": loaded.errors,
            "items": [_decision_dict(d) for d in decisions],
            "skipped": [{"name": p.name, "reason": r} for p, r in result.skipped],
        }, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 0

    active = ", ".join(c.name for c in loaded.classifiers) or "yok"
    print(f"Klasör: {_short_home(watch_dir)}   Sınıflandırıcılar: {active}")
    if loaded.missing:
        print(f"  henüz yazılmamış: {', '.join(loaded.missing)}")
    for e in loaded.errors:
        print(f"  yüklenemedi: {e}")
    print()
    w = min(60, max((len(d.item.name) for d in decisions), default=10))
    for d in decisions:
        name = d.item.name if len(d.item.name) <= w else d.item.name[: w - 1] + "…"
        line = f"{ACTION_LABEL[d.action]:<7} {name:<{w}} {_human(d.item.size):>7}  {describe(d.item)}"
        print(line)
        if d.action != Action.SKIP and d.chosen:
            print(f"        → {_short_home(d.target)}  ({d.chosen.confidence:.2f} {d.chosen.source}: {d.chosen.reason})")
        if args.verbose and d.note:
            print(f"        not: {d.note}")
    if result.skipped:
        print(f"\nAtlananlar ({len(result.skipped)}):")
        for p, reason in result.skipped:
            print(f"  {p.name}: {reason}")

    counts = {a: sum(1 for d in decisions if d.action == a) for a in Action}
    print("\nÖzet: " + "  ".join(f"{ACTION_LABEL[a]}={n}" for a, n in counts.items()))

    if not args.apply:
        print("Dry-run: hiçbir dosyaya dokunulmadı. Uygulamak için --apply.")
        return 0

    todo, suggest = split(decisions)
    if not todo:
        print("Uygulanacak taşıma yok.")
        if not suggest:
            return 0
    elif not args.yes:
        extra = f" ({len(suggest)} öneri kuyruğa eklenecek)" if suggest else ""
        ans = input(f"{len(todo)} öğe taşınacak{extra}. Devam? [e/H] ").strip().lower()
        if ans not in ("e", "evet", "y", "yes"):
            print("İptal edildi.")
            return 1
    notifier = Notifier(settings, enabled=not args.no_notify, runner=args.notify_runner)
    res = apply_decisions(
        decisions, settings, mode="scan", watch_dir=watch_dir, describe=describe,
        on_move=lambda name, dst: print(f"✓ {name} → {_short_home(dst)}"),
        on_error=lambda msg: print(f"✗ {msg}", file=sys.stderr),
    )
    if suggest:
        print(f"{res.new_suggestions} yeni öneri kuyruğa eklendi; bekleyen: {res.pending}  (organizer review)")
    _notify(notifier, res)
    return 1 if res.failed else 0


NEW_FOLDER_NOTIFY_MAX = 3  # bundan fazlaysa tek tek değil genel öneri bildirimi


def _notify(notifier: Notifier, res) -> None:
    notifier.moves([MovedItem(name, dst, batch) for name, dst, batch in res.moved])
    shown = 0
    if 0 < len(res.new_folder) <= NEW_FOLDER_NOTIFY_MAX:
        for sid, name, target in res.new_folder:
            notifier.new_folder(sid, name, target)
        shown = len(res.new_folder)
    if res.new_suggestions > shown:
        notifier.suggestions(res.pending)


def cmd_watch(args, settings) -> int:
    from organizer.core.watcher import Watcher

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.poll is not None:
        settings.watcher.poll_seconds = args.poll
    if not settings.watch_dir.is_dir():
        print(f"izlenecek klasör yok: {settings.watch_dir}", file=sys.stderr)
        return 2
    notifier = Notifier(settings, enabled=not (args.no_notify or args.dry_run),
                        runner=args.notify_runner)
    w = Watcher(settings, apply=not args.dry_run, backlog=args.backlog, describe=describe,
                out=lambda s: print(s, flush=True), on_applied=lambda r: _notify(notifier, r),
                isolate=not args.in_process)

    def _stop(signum, frame):
        print("Durduruluyor…", flush=True)
        w.stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _stop)
    w.run(max_ticks=args.max_ticks)
    return 0


def cmd_extract(args, settings) -> int:
    p = expand(args.file)
    if not p.exists():
        print(f"bulunamadı: {p}", file=sys.stderr)
        return 1
    # Tek öğe için üst klasörü tara ve bu öğeyi seç (grup/klasör tespiti dahil)
    result = scan_dir(p.parent, settings)
    item = next((i for i in result.items if p in i.members), None)
    if item is None:
        stem, ext = split_extension(p.name)
        reason = next((r for q, r in result.skipped if q == p), "bilinmiyor")
        print(f"atlandı: {reason}")
        return 1
    ex = extract(item, settings.extract)
    out = {
        "item": {"path": str(item.path), "kind": item.kind.value,
                 "members": [str(m) for m in item.members], "extension": item.extension,
                 "stem": item.stem, "size": item.size, "flags": sorted(item.flags),
                 "dir_kind": item.dir_kind.value if item.dir_kind else None,
                 "dir_markers": item.dir_markers},
        "extracted": {"mime": ex.mime, "raw_mime": ex.raw_mime, "title": ex.title,
                      "page_count": ex.page_count, "word_count": ex.word_count,
                      "exif": ex.exif, "archive_members": ex.archive_members[:30],
                      "errors": ex.errors, "text": ex.text[: args.chars]},
    }
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


def cmd_history(args, settings) -> int:
    if not settings.journal_path.exists():
        print("Henüz kayıt yok.")
        return 0
    j = Journal(settings.journal_path)
    for r in j.recent_moves(args.n):
        ts = datetime.fromtimestamp(r.ts).strftime("%Y-%m-%d %H:%M")
        undone = " (geri alındı)" if r.undone_at else ""
        batch = f"  batch={r.batch}" if args.verbose else ""
        print(f"{ts}  {r.src.name} → {_short_home(r.dst.parent)}  [{r.source or '?'}]{undone}{batch}")
    j.close()
    return 0


def _resolve_batch(j: Journal, ref: str) -> str | None:
    """Tam batch id'si veya tekil bir öneki tam id'ye çevirir."""
    if j.batch_moves(ref):
        return ref
    if len(ref) < 4:
        return None
    rows = j.db.execute(
        "SELECT DISTINCT batch FROM moves WHERE batch LIKE ? LIMIT 2", (ref + "%",)
    ).fetchall()
    return rows[0][0] if len(rows) == 1 else None


def cmd_undo(args, settings) -> int:
    if not settings.journal_path.exists():
        print("Geri alınacak kayıt yok.")
        return 0
    j = Journal(settings.journal_path)
    failed = 0
    if args.batch:
        batches = []
        for ref in args.batch:
            b = _resolve_batch(j, ref)
            if b is None:
                failed += 1
                print(f"✗ batch bulunamadı: {ref}", file=sys.stderr)
            else:
                batches.append(b)
    else:
        batches = j.last_batches(args.last)
    if not batches and not failed:
        print("Geri alınacak kayıt yok.")
        j.close()
        return 0
    for b in batches:
        records = [r for r in j.batch_moves(b) if r.undone_at is None]
        if not records:
            print(f"Zaten geri alınmış: {b[:8]}")
            continue
        try:
            for mv in undo_batch(j, b):
                print(f"↩ {mv.src.name} → {_short_home(mv.dst)}")
        except (MoveError, OSError) as e:
            failed += 1
            print(f"✗ {e}", file=sys.stderr)
            continue
        # Geri alma, önerinin yanlış olduğu anlamına gelir: öğrenme için kaydet
        primary = next((r for r in records if r.src == r.primary_src), records[0])
        j.record_feedback(primary.src.name, primary.dst.parent, None, primary.source, note="undo")
    j.close()
    return 1 if failed else 0


# --- review ----------------------------------------------------------------

def _gio_trash(paths: list[Path]) -> tuple[bool, str]:
    """Dosyaları çöp kutusuna taşır (geri alınabilir). (başarılı, hata) döndürür."""
    try:
        p = subprocess.run(["gio", "trash", "--", *map(str, paths)],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    return p.returncode == 0, p.stderr.strip()


def _valid_folder_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and not name.startswith(".") \
        and "/" not in name and "\0" not in name and len(name.encode()) <= 255


class ReviewSession:
    """`organizer review` etkileşim döngüsü. Girdi/çıktı fonksiyonları enjekte edilir."""

    CHOICES = {
        "e": "accept", "evet": "accept", "y": "accept",
        "h": "reject", "hayır": "reject", "hayir": "reject", "n": "reject",
        "d": "correct", "düzelt": "correct", "duzelt": "correct",
        "i": "review", "ı": "review", "incele": "review",
        "ç": "trash", "c": "trash", "çöp": "trash", "cop": "trash",
        "a": "skip", "atla": "skip", "s": "skip",
        "q": "quit", "çık": "quit", "cik": "quit",
    }

    def __init__(self, settings: Settings, queue: SuggestionQueue, journal: Journal, *,
                 ask=input, out=print, trash=_gio_trash):
        self.settings = settings
        self.ctx = Context(settings=settings)
        self.queue = queue
        self.journal = journal
        self.ask = ask
        self.out = out
        self.trash = trash
        self.stats: Counter[str] = Counter()
        self.run_id: int | None = None

    # --- yardımcılar -------------------------------------------------------

    def _input(self, prompt: str) -> str | None:
        try:
            return self.ask(prompt)
        except (EOFError, KeyboardInterrupt):
            return None

    def _show(self, s: Suggestion, i: int, n: int) -> None:
        self.out(f"\n[{i}/{n}] {s.item_name}  {_human(s.size)}  {s.info}")
        if len(s.members) > 1:
            self.out(f"      birlikte: {', '.join(m.name for m in s.members[1:])}")
        conf = f"{s.confidence:.2f}" if s.confidence is not None else "?"
        self.out(f"      öneri: {_short_home(s.target)}  ({conf} {s.source or '?'}: {s.reason or ''})")
        if s.is_duplicate:
            self.out(f"      duplikat: {s.duplicate_of.name} ile aynı içerik")

    def _rescan(self, s: Suggestion) -> FileItem | None:
        """Öğeyi bulunduğu klasörde yeniden tarar; mover'ın güvenlik kontrolleri taze veriyle çalışır."""
        why = stale_reason(s)
        if why is None:
            parent = s.item_path.parent
            item = next((it for it in scan_dir(parent, self.settings).items
                         if it.path == s.item_path), None)
            if item is None:
                why = "taramada bulunamadı (atlandı veya grubu değişti)"
            else:
                return item
        self.queue.resolve(s.id, STALE, note=why)
        self.stats["stale"] += 1
        self.out(f"      ! öneri eskimiş: {why}")
        return None

    def _feedback(self, s: Suggestion, actual: Path | None, note: str) -> None:
        self.journal.record_feedback(s.item_name, s.target, actual, s.source, note=note)

    def _move(self, s: Suggestion, target: Path, why: str) -> Path | None:
        item = self._rescan(s)
        if item is None:
            return None
        if self.run_id is None:
            self.run_id = self.journal.start_run("review", s.item_path.parent)
        cand = Candidate(target=target, confidence=s.confidence or 0.0,
                         reason=f"review: {why} ({s.source or '?'} önerisi)", source="user")
        try:
            moves = execute(item, target, journal=self.journal, run_id=self.run_id,
                            candidate=cand, dry_run=False)
        except MoveError as e:
            self.out(f"      ✗ {e}")
            return None
        self.out(f"      ✓ {s.item_name} → {_short_home(moves[0].dst)}")
        return target

    def _pick_target(self) -> Path | None:
        dirs = self.ctx.existing_target_dirs()
        roots = [t.path for t in self.ctx.targets if t.children_are_targets]
        for n, d in enumerate(dirs, 1):
            self.out(f"   {n:>2}) {_short_home(d)}")
        if roots:
            self.out("    y) izinli bir kökün altında yeni alt klasör")
        while True:
            a = self._input("Hedef numarası (boş: vazgeç) > ")
            if a is None or not a.strip():
                return None
            a = a.strip().lower()
            if a == "y" and roots:
                p = self._new_subfolder(roots)
                if p is not None:
                    return p
                continue
            if a.isdigit() and 1 <= int(a) <= len(dirs) and self.ctx.is_allowed(dirs[int(a) - 1]):
                return dirs[int(a) - 1]
            self.out("   geçersiz seçim")

    def _new_subfolder(self, roots: list[Path]) -> Path | None:
        root = roots[0]
        if len(roots) > 1:
            for n, r in enumerate(roots, 1):
                self.out(f"   {n:>2}) {_short_home(r)}/…")
            a = (self._input("Kök numarası > ") or "").strip()
            if not (a.isdigit() and 1 <= int(a) <= len(roots)):
                self.out("   geçersiz seçim")
                return None
            root = roots[int(a) - 1]
        name = (self._input(f"{_short_home(root)}/ altında klasör adı > ") or "").strip()
        if not _valid_folder_name(name):
            self.out("   geçersiz klasör adı")
            return None
        p = root / name
        if not self.ctx.is_allowed(p):
            self.out(f"   izinli bir hedef değil: {_short_home(p)}")
            return None
        return p

    # --- eylemler ----------------------------------------------------------
    # True: öğe bitti, sıradakine geç. False: aynı öğe için tekrar sor.

    def do_accept(self, s: Suggestion) -> bool:
        if s.target is None or not self.ctx.is_allowed(s.target):
            self.out("      önerilen hedef artık izinli değil; [d]üzelt kullanın")
            return False
        if self._move(s, s.target, "onaylandı") is None:
            return True
        self.queue.resolve(s.id, ACCEPTED, actual=s.target)
        self._feedback(s, s.target, "accepted")
        self.stats["accepted"] += 1
        return True

    def do_correct(self, s: Suggestion) -> bool:
        target = self._pick_target()
        if target is None:
            return False
        same = s.target is not None and target.absolute() == s.target.absolute()
        if self._move(s, target, "onaylandı" if same else "düzeltildi") is None:
            return True
        status = ACCEPTED if same else CORRECTED
        self.queue.resolve(s.id, status, actual=target)
        self._feedback(s, target, status)
        self.stats[status] += 1
        return True

    def do_reject(self, s: Suggestion) -> bool:
        self.queue.resolve(s.id, REJECTED, note="yerinde bırakıldı")
        self._feedback(s, None, "rejected")
        self.stats["rejected"] += 1
        self.out("      yerinde bırakıldı")
        return True

    def do_review(self, s: Suggestion) -> bool:
        target = self.settings.review_dir
        if self._move(s, target, "incelemeye") is None:
            return True
        self.queue.resolve(s.id, REJECTED, actual=target, note="incele")
        self._feedback(s, None, "review_dir")
        self.stats["review"] += 1
        return True

    def do_trash(self, s: Suggestion) -> bool:
        if not s.is_duplicate:
            self.out("      [ç]öp sadece duplikat dosyalar için")
            return False
        item = self._rescan(s)
        if item is None:
            return True
        if FLAG_DUPLICATE not in item.flags or item.duplicate_of is None \
                or not item.duplicate_of.exists():
            self.out("      artık duplikat değil; çöpe atılmadı")
            return False
        self.out(f"      {item.name} = {item.duplicate_of.name} (aynı içerik). "
                 "Kalıcı silinmez, çöp kutusuna gider; oradan geri alınabilir.")
        a = (self._input(f"      '{item.name}' çöpe atılsın mı? [e/H] > ") or "").strip().lower()
        if a not in ("e", "evet", "y", "yes"):
            self.out("      vazgeçildi")
            return False
        ok, err = self.trash(list(item.members))
        if not ok:
            self.out(f"      ✗ çöpe atılamadı: {err}")
            return False
        self.queue.resolve(s.id, TRASHED, note=f"duplikat: {item.duplicate_of}")
        self._feedback(s, None, "trashed")
        self.stats["trashed"] += 1
        self.out("      çöpe atıldı")
        return True

    # --- döngü -------------------------------------------------------------

    def run(self) -> Counter:
        for s in self.queue.refresh_stale():
            self.out(f"eskimiş öneri kaldırıldı: {s.item_name} ({s.note})")
            self.stats["stale"] += 1
        items = self.queue.pending()
        if not items:
            self.out("Bekleyen öneri yok.")
            return self.stats
        for i, s in enumerate(items, 1):
            self._show(s, i, len(items))
            menu = "[e]vet [h]ayır [d]üzelt [i]ncele " + ("[ç]öp " if s.is_duplicate else "") \
                + "[a]tla [q]uit > "
            while True:
                a = self._input(menu)
                if a is None:
                    return self.stats
                choice = self.CHOICES.get(a.strip().lower())
                if choice == "quit":
                    return self.stats
                if choice == "skip":
                    self.stats["skipped"] += 1
                    break
                handler = getattr(self, f"do_{choice}", None) if choice else None
                if handler is None:
                    self.out("      geçersiz seçim")
                    continue
                if handler(s):
                    break
        return self.stats


def cmd_review(args, settings) -> int:
    if not settings.journal_path.exists():
        print("Bekleyen öneri yok.")
        return 1 if args.accept is not None else 0
    journal = Journal(settings.journal_path)
    queue = SuggestionQueue(settings.journal_path)
    if args.accept is not None:  # bildirimdeki [Oluştur ve taşı]: tek öneriyi sormadan onayla
        try:
            s = queue.get(args.accept)
            if s is None or s.status != PENDING:
                print(f"Bekleyen öneri bulunamadı: {args.accept}")
                return 1
            sess = ReviewSession(settings, queue, journal, out=print)
            sess.do_accept(s)
            return 0 if sess.stats["accepted"] else 1
        finally:
            queue.close()
            journal.close()
    try:
        sess = ReviewSession(settings, queue, journal, ask=args.input_fn, out=args.output_fn)
        stats = sess.run()
    finally:
        queue.close()
        journal.close()
    if stats:
        args.output_fn("\nÖzet: " + "  ".join(f"{k}={v}" for k, v in sorted(stats.items())))
    return 0


def cmd_ground_truth(args, settings) -> int:
    watch_dir = expand(args.dir) if args.dir else settings.watch_dir
    out = Path(args.output)
    if out.exists() and not args.force:
        print(f"{out} zaten var; üzerine yazmak için --force", file=sys.stderr)
        return 1
    result = scan_dir(watch_dir, settings)
    targets = [_short_home(t.path) + ("/<alt>" if t.children_are_targets else "")
               for t in settings.targets]
    lines = [
        "# Eval için beklenen hedefler. 'target' alanını doldur.",
        "# Boş bırakılan ('') öğeler eval'de sayılmaz. Dokunulmaması gerekenler için: skip",
        "# İzinli hedefler:",
        *[f"#   {t}" for t in targets],
        f"watch_dir: {_short_home(watch_dir)}",
        "items:",
    ]
    for it in result.items:
        lines.append(f"  - name: {json.dumps(it.name, ensure_ascii=False)}")
        lines.append(f"    kind: {it.kind.value}")
        lines.append("    target: ''")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    yaml.safe_load(out.read_text(encoding="utf-8"))  # geçerli YAML mı
    print(f"{len(result.items)} öğe yazıldı: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="organizer", description="Downloads düzenleyici")
    p.add_argument("--config-dir", help="settings.yaml ve rules.yaml'ın bulunduğu klasör")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="klasörü tara (varsayılan dry-run)")
    s.add_argument("dir", nargs="?")
    s.add_argument("--apply", action="store_true", help="MOVE/REVIEW kararlarını uygula")
    s.add_argument("-y", "--yes", action="store_true", help="--apply için onay sorma")
    s.add_argument("--no-notify", action="store_true", help="masaüstü bildirimi gösterme")
    s.add_argument("--json", action="store_true")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_scan)

    r = sub.add_parser("review", help="öneri kuyruğunu gözden geçir")
    r.add_argument("--accept", type=int, metavar="ID",
                   help="tek bir öneriyi sormadan onayla (bildirim düğmesi)")
    r.set_defaults(func=cmd_review)

    e = sub.add_parser("extract", help="tek dosyanın çıkarılan bilgisini göster")
    e.add_argument("file")
    e.add_argument("--chars", type=int, default=500)
    e.set_defaults(func=cmd_extract)

    h = sub.add_parser("history", help="son taşımalar")
    h.add_argument("-n", type=int, default=20)
    h.add_argument("-v", "--verbose", action="store_true", help="batch id'lerini göster")
    h.set_defaults(func=cmd_history)

    u = sub.add_parser("undo", help="son taşımaları geri al")
    u.add_argument("--last", type=int, default=1, help="son N taşıma grubu (varsayılan 1)")
    u.add_argument("--batch", action="append", metavar="ID",
                   help="belirli batch'i geri al (tam id veya tekil önek; tekrarlanabilir)")
    u.set_defaults(func=cmd_undo)

    w = sub.add_parser("watch", help="Downloads'ı izle, yeni gelen öğeleri işle")
    w.add_argument("--dry-run", action="store_true", help="karar ver ama dokunma")
    w.add_argument("--backlog", action="store_true",
                   help="başlarken klasörde olan öğeleri de işle (varsayılan: yok say)")
    w.add_argument("--no-notify", action="store_true", help="masaüstü bildirimi gösterme")
    w.add_argument("--poll", type=float, help="kontrol aralığı, sn (settings: watcher.poll_seconds)")
    w.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)  # testler için
    w.add_argument("--max-ticks", type=int, help=argparse.SUPPRESS)  # testler için
    w.set_defaults(func=cmd_watch)

    g = sub.add_parser("ground-truth", help="eval şablonu üret")
    g.add_argument("dir", nargs="?")
    g.add_argument("-o", "--output", default="tests/ground_truth.yaml")
    g.add_argument("--force", action="store_true")
    g.set_defaults(func=cmd_ground_truth)
    return p


def main(argv: list[str] | None = None, *, notify_runner=None, input_fn=input,
         output_fn=print) -> int:
    """notify_runner/input_fn/output_fn testlerde sahteleriyle değiştirilir."""
    args = build_parser().parse_args(argv)
    args.notify_runner = notify_runner
    args.input_fn = input_fn
    args.output_fn = output_fn
    try:
        settings = load_settings(args.config_dir)
    except ConfigError as e:
        print(f"yapılandırma hatası: {e}", file=sys.stderr)
        return 2
    return args.func(args, settings)


if __name__ == "__main__":
    sys.exit(main())
