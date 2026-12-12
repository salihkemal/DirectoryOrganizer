"""organizer komut satırı.

    organizer scan [KLASÖR]            # dry-run: ne yapılacağını gösterir, dokunmaz
    organizer scan --apply             # MOVE/REVIEW kararlarını onaydan sonra uygular
    organizer extract DOSYA            # tek dosyanın çıkarılan bilgisini gösterir (debug)
    organizer history [-n 20]          # son taşımalar
    organizer undo [--last N]          # son N taşıma grubunu geri alır
    organizer ground-truth [KLASÖR]    # eval için doldurulacak şablon üretir
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

from organizer.core.config import ConfigError, expand, load_settings
from organizer.core.extract import extract, split_extension
from organizer.core.grouping import scan as scan_dir
from organizer.core.journal import Journal
from organizer.core.models import Action, Decision, FileItem, ItemKind
from organizer.core.mover import MoveError, execute, undo_batch
from organizer.core.pipeline import run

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

    todo = [d for d in decisions if d.action in (Action.MOVE, Action.REVIEW) and d.target]
    if not todo:
        print("Uygulanacak taşıma yok.")
        return 0
    if not args.yes:
        ans = input(f"{len(todo)} öğe taşınacak. Devam? [e/H] ").strip().lower()
        if ans not in ("e", "evet", "y", "yes"):
            print("İptal edildi.")
            return 1
    journal = Journal(settings.journal_path)
    run_id = journal.start_run("scan", watch_dir)
    failed = 0
    for d in todo:
        try:
            moves = execute(d.item, d.target, journal=journal, run_id=run_id,
                            candidate=d.chosen, dry_run=False)
            print(f"✓ {d.item.name} → {_short_home(moves[0].dst)}")
        except MoveError as e:
            failed += 1
            print(f"✗ {e}", file=sys.stderr)
    journal.close()
    return 1 if failed else 0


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
        print(f"{ts}  {r.src.name} → {_short_home(r.dst.parent)}  [{r.source or '?'}]{undone}")
    j.close()
    return 0


def cmd_undo(args, settings) -> int:
    if not settings.journal_path.exists():
        print("Geri alınacak kayıt yok.")
        return 0
    j = Journal(settings.journal_path)
    batches = j.last_batches(args.last)
    if not batches:
        print("Geri alınacak kayıt yok.")
        return 0
    failed = 0
    for b in batches:
        try:
            for mv in undo_batch(j, b):
                print(f"↩ {mv.src.name} → {_short_home(mv.dst)}")
        except (MoveError, OSError) as e:
            failed += 1
            print(f"✗ {e}", file=sys.stderr)
    j.close()
    return 1 if failed else 0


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
    s.add_argument("--json", action="store_true")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(func=cmd_scan)

    e = sub.add_parser("extract", help="tek dosyanın çıkarılan bilgisini göster")
    e.add_argument("file")
    e.add_argument("--chars", type=int, default=500)
    e.set_defaults(func=cmd_extract)

    h = sub.add_parser("history", help="son taşımalar")
    h.add_argument("-n", type=int, default=20)
    h.set_defaults(func=cmd_history)

    u = sub.add_parser("undo", help="son taşımaları geri al")
    u.add_argument("--last", type=int, default=1)
    u.set_defaults(func=cmd_undo)

    g = sub.add_parser("ground-truth", help="eval şablonu üret")
    g.add_argument("dir", nargs="?")
    g.add_argument("-o", "--output", default="tests/ground_truth.yaml")
    g.add_argument("--force", action="store_true")
    g.set_defaults(func=cmd_ground_truth)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.config_dir)
    except ConfigError as e:
        print(f"yapılandırma hatası: {e}", file=sys.stderr)
        return 2
    return args.func(args, settings)


if __name__ == "__main__":
    sys.exit(main())
