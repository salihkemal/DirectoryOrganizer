"""Watcher (core/watcher.py) testleri: sahte saat, sahte sınıflandırıcı, tmp ev dizini."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from organizer.classifiers.base import Context
from organizer.core import pipeline
from organizer.core.config import Settings, Target
from organizer.core.journal import Journal
from organizer.core.models import Candidate
from organizer.core.mover import undo_batch
from organizer.core.queue import SuggestionQueue
from organizer.core.watcher import Watcher
from organizer.ui import cli

from .conftest import write

WAIT = 35.0  # stable_seconds (5) + settle_seconds (30)


class FakeClassifier:
    name = "fake"
    accepts_sensitive = True

    def __init__(self, home: Path):
        self.home = home
        self.calls: list[str] = []

    def classify(self, item, ctx: Context):
        self.calls.append(item.name)
        if item.name.startswith("move_"):
            return [Candidate(self.home / "Documents/Belgeler", 0.95, "ad: move", "fake")]
        if item.name.startswith("sugg_"):
            return [Candidate(self.home / "Documents/Belgeler", 0.7, "benzer", "fake")]
        return []


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


@pytest.fixture
def wenv(tmp_path: Path, monkeypatch):
    home = tmp_path
    for d in ("Downloads", "Documents/Belgeler"):
        (home / d).mkdir(parents=True)
    settings = Settings(
        watch_dir=home / "Downloads",
        review_dir=home / "Downloads" / "_İncele",
        journal_path=home / "journal.sqlite3",
        targets=[Target(home / "Documents/Belgeler", "Belgeler")],
        classifiers=[],
    )
    clf = FakeClassifier(home)
    monkeypatch.setattr(pipeline, "load_classifiers",
                        lambda s: pipeline.LoadedClassifiers(classifiers=[clf]))
    return home, settings, clf


def make(wenv, **kw):
    home, settings, clf = wenv
    clock = Clock()
    lines: list[str] = []
    w = Watcher(settings, clock=clock, out=lines.append, **kw)
    return w, clock, lines


def test_existing_files_are_ignored_by_default(wenv):
    home, settings, clf = wenv
    write(home / "Downloads/move_old.pdf")
    w, clock, _ = make(wenv)
    for _ in range(3):
        w.tick()
        clock.advance(WAIT)
    assert (home / "Downloads/move_old.pdf").exists() and clf.calls == []


def test_backlog_processes_existing_files(wenv):
    home, settings, clf = wenv
    write(home / "Downloads/move_old.pdf")
    w, clock, _ = make(wenv, backlog=True)
    w.tick()
    clock.advance(WAIT)
    w.tick()
    assert (home / "Documents/Belgeler/move_old.pdf").exists()


def test_new_file_waits_for_stable_and_settle_then_moves(wenv):
    home, settings, clf = wenv
    w, clock, lines = make(wenv)
    write(home / "Downloads/move_a.pdf")
    assert w.tick().decisions == []           # ilk görüş: sayaç başlar
    clock.advance(WAIT - 1)
    assert w.tick().decisions == []           # henüz erken
    clock.advance(1)
    res = w.tick()
    assert [d.item.name for d in res.decisions] == ["move_a.pdf"]
    assert (home / "Documents/Belgeler/move_a.pdf").exists()
    assert not (home / "Downloads/move_a.pdf").exists()
    assert any(l.startswith("✓ move_a.pdf") for l in lines)
    j = Journal(settings.journal_path)
    assert j.db.execute("SELECT mode FROM runs").fetchone() == ("watch",)
    j.close()


def test_growing_file_resets_timer(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    f = write(home / "Downloads/move_b.pdf", b"x")
    w.tick()
    clock.advance(WAIT - 5)
    f.write_bytes(b"xx")                      # hâlâ yazılıyor
    w.tick()
    clock.advance(10)
    assert w.tick().decisions == []
    clock.advance(WAIT)
    assert w.tick().decisions


def test_partial_downloads_are_ignored(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    write(home / "Downloads/move_c.pdf.crdownload")
    write(home / "Downloads/move_d.pdf.part")
    write(home / "Downloads/move_d.pdf", b"")  # Firefox'un boş yer tutucusu
    write(home / "Downloads/.move_hidden.pdf")
    for _ in range(3):
        w.tick()
        clock.advance(WAIT)
    assert clf.calls == []
    # indirme biter: .part silinir, gerçek dosya dolar
    (home / "Downloads/move_d.pdf.part").unlink()
    write(home / "Downloads/move_d.pdf", b"data")
    w.tick()
    clock.advance(WAIT)
    w.tick()
    assert clf.calls == ["move_d.pdf"]


def test_skipped_item_is_classified_once(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    write(home / "Downloads/belirsiz.bin")
    for _ in range(5):
        w.tick()
        clock.advance(WAIT)
    assert clf.calls == ["belirsiz.bin"]
    # dosya değişirse yeniden değerlendirilir
    write(home / "Downloads/belirsiz.bin", b"degisti")
    os.utime(home / "Downloads/belirsiz.bin", (1, 1))
    for _ in range(3):
        w.tick()
        clock.advance(WAIT)
    assert clf.calls == ["belirsiz.bin", "belirsiz.bin"]


def test_undone_move_is_not_repeated(wenv):
    home, settings, clf = wenv
    w, clock, lines = make(wenv)
    write(home / "Downloads/move_e.pdf")
    w.tick()
    clock.advance(WAIT)
    res = w.tick()
    batch = res.applied.moved[0][2]
    j = Journal(settings.journal_path)
    undo_batch(j, batch)
    j.close()
    assert (home / "Downloads/move_e.pdf").exists()
    for _ in range(3):
        w.tick()
        clock.advance(WAIT)
    assert (home / "Downloads/move_e.pdf").exists()
    assert clf.calls == ["move_e.pdf"]
    assert any("geri alınmıştı" in l for l in lines)


def test_redownload_after_undo_is_processed(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    f = write(home / "Downloads/move_f.pdf")
    w.tick()
    clock.advance(WAIT)
    batch = w.tick().applied.moved[0][2]
    j = Journal(settings.journal_path)
    undo_batch(j, batch)
    j.close()
    # aynı adla yeniden indirildi: mtime geri almadan sonra
    (home / "Downloads/move_f.pdf").unlink()
    f = write(home / "Downloads/move_f.pdf", b"yeni")
    j = Journal(settings.journal_path)
    future = j.db.execute("SELECT MAX(undone_at) FROM moves").fetchone()[0] + 10
    j.close()
    os.utime(f, (future, future))
    w.tick()
    clock.advance(WAIT)
    w.tick()
    assert (home / "Documents/Belgeler/move_f.pdf").read_bytes() == b"yeni"
    assert not (home / "Downloads/move_f.pdf").exists()


def test_suggestion_goes_to_queue_and_dry_run_touches_nothing(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    write(home / "Downloads/sugg_g.pdf")
    w.tick()
    clock.advance(WAIT)
    res = w.tick()
    assert res.applied.new_suggestions == 1
    with SuggestionQueue(settings.journal_path) as q:
        assert [s.item_name for s in q.pending()] == ["sugg_g.pdf"]

    w2, clock2, lines = make(wenv, apply=False)
    write(home / "Downloads/move_h.pdf")
    w2.tick()
    clock2.advance(WAIT)
    res = w2.tick()
    assert res.applied is None and (home / "Downloads/move_h.pdf").exists()
    assert any("[dry-run]" in l for l in lines)


def test_directory_waits_until_tree_stops_growing(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    d = home / "Downloads/move_dir"
    write(d / "a.txt")
    w.tick()
    clock.advance(WAIT - 5)
    write(d / "sub/b.txt", b"buyuk icerik")   # üst klasörün mtime'ı değişmez
    w.tick()
    clock.advance(10)
    assert w.tick().decisions == []
    clock.advance(WAIT)
    assert w.tick().decisions


def test_review_dir_and_symlink_ignored(wenv):
    home, settings, clf = wenv
    w, clock, _ = make(wenv)
    (home / "Downloads/_İncele").mkdir()
    (home / "Downloads/link.pdf").symlink_to(home / "Documents")
    for _ in range(3):
        w.tick()
        clock.advance(WAIT)
    assert clf.calls == []


def test_cli_watch_dry_run(wenv, tmp_path, capsys):
    home, settings, clf = wenv
    cfg = home / "cfg"
    cfg.mkdir()
    (cfg / "settings.yaml").write_text(
        f"watch_dir: {home}/Downloads\n"
        f"journal_path: {home}/journal.sqlite3\n"
        "classifiers: []\n"
        "watcher: {stable_seconds: 0, settle_seconds: 0, poll_seconds: 0.01}\n"
        f"targets:\n  - path: {home}/Documents/Belgeler\n", encoding="utf-8")
    write(home / "Downloads/move_i.pdf")
    rc = cli.main(["--config-dir", str(cfg), "watch", "--dry-run", "--backlog", "--in-process",
                   "--max-ticks", "3"],
                  notify_runner=lambda p: None)
    out = capsys.readouterr().out
    assert rc == 0 and "İzleniyor" in out and "move_i.pdf" in out and "[dry-run]" in out
    assert (home / "Downloads/move_i.pdf").exists()


def test_isolated_classification_returns_decisions(tmp_path):
    """Alt süreçte (spawn) gerçek pipeline: sınıflandırıcı yok, karar SKIP döner."""
    from organizer.core.grouping import scan
    from organizer.core.models import Action
    from organizer.core.watcher import _classify_isolated

    (tmp_path / "Downloads").mkdir()
    write(tmp_path / "Downloads/a.pdf")
    s = Settings(watch_dir=tmp_path / "Downloads", review_dir=tmp_path / "Downloads/_İncele",
                 journal_path=tmp_path / "j.sqlite3", targets=[], classifiers=[])
    items = scan(s.watch_dir, s).items
    decisions, errors = _classify_isolated(s, items)
    assert errors == [] and [d.item.name for d in decisions] == ["a.pdf"]
    assert decisions[0].action == Action.SKIP


def test_scan_names_filter_returns_only_requested(tmp_path):
    from organizer.core.grouping import scan

    (tmp_path / "Downloads").mkdir()
    for n in ("a.pdf", "b.pdf", "c.html"):
        write(tmp_path / "Downloads" / n)
    write(tmp_path / "Downloads/c_files/x.css")
    s = Settings(watch_dir=tmp_path / "Downloads", review_dir=tmp_path / "Downloads/_İncele",
                 journal_path=tmp_path / "j.sqlite3", targets=[], classifiers=[])
    assert [i.name for i in scan(s.watch_dir, s, names={"b.pdf"}).items] == ["b.pdf"]
    assert scan(s.watch_dir, s, names=set()).items == []
    # gruplama tüm klasöre göre yapılmaya devam eder
    (item,) = scan(s.watch_dir, s, names={"c.html"}).items
    assert [m.name for m in item.members] == ["c.html", "c_files"]


def test_new_download_does_not_touch_existing_files(wenv):
    """Servis modu: yeni dosya gelince sadece o işlenir, eski dosyalar yerinde kalır."""
    home, settings, clf = wenv
    write(home / "Downloads/move_eski1.pdf")
    write(home / "Downloads/move_eski2.pdf")
    w, clock, _ = make(wenv)
    write(home / "Downloads/move_yeni.pdf")
    w.tick()
    clock.advance(WAIT)
    w.tick()
    assert clf.calls == ["move_yeni.pdf"]
    assert (home / "Downloads/move_eski1.pdf").exists()
    assert (home / "Downloads/move_eski2.pdf").exists()
    assert (home / "Documents/Belgeler/move_yeni.pdf").exists()
