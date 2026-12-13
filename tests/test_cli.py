from __future__ import annotations

import os
from pathlib import Path

import pytest

from organizer.classifiers.base import Context
from organizer.core import pipeline
from organizer.core.config import load_settings
from organizer.core.journal import Journal
from organizer.core.models import Candidate
from organizer.core.queue import (
    ACCEPTED,
    CORRECTED,
    REJECTED,
    STALE,
    TRASHED,
    SuggestionQueue,
)
from organizer.ui import cli, notify

from .conftest import write


class FakeClassifier:
    """Ada göre karar: move_* → kesin, sugg_* / dup* → öneri, low_* → düşük güven."""

    name = "fake"
    accepts_sensitive = True

    def __init__(self, home: Path):
        self.home = home

    def classify(self, item, ctx: Context):
        n = item.name
        if n.startswith("move_"):
            return [Candidate(self.home / "Documents/Belgeler", 0.95, "ad: move", "fake")]
        if n.startswith("sugg_"):
            return [Candidate(self.home / "Documents/Okul/ENF1180", 0.7, "ders kodu", "fake",
                              new_folder=True)]
        if n.startswith("dup"):
            return [Candidate(self.home / "Documents/Belgeler", 0.6, "benzer", "fake")]
        if n.startswith("low_"):
            return [Candidate(self.home / "Documents/Belgeler", 0.3, "emin değil", "fake")]
        return []


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    home = tmp_path
    for d in ("Downloads", "Documents/Okul", "Documents/Belgeler", "cfg"):
        (home / d).mkdir(parents=True)
    (home / "cfg/settings.yaml").write_text(
        f"watch_dir: {home}/Downloads\n"
        f"review_dir: {home}/Downloads/_İncele\n"
        f"journal_path: {home}/journal.sqlite3\n"
        "classifiers: []\n"
        "targets:\n"
        f"  - path: {home}/Documents/Okul\n    children_are_targets: true\n"
        f"  - path: {home}/Documents/Belgeler\n",
        encoding="utf-8")
    clf = FakeClassifier(home)
    monkeypatch.setattr(pipeline, "load_classifiers",
                        lambda s: pipeline.LoadedClassifiers(classifiers=[clf]))
    return home


class Script:
    """Sırayla cevap veren sahte input(); cevaplar bitince EOF."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str = "") -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def _main(env, *argv, runner=None, answers=(), out=None):
    payloads = [] if runner is None else runner
    lines = [] if out is None else out
    rc = cli.main(["--config-dir", str(env / "cfg"), *argv],
                  notify_runner=payloads.append, input_fn=Script(*answers),
                  output_fn=lambda *a: lines.append(" ".join(map(str, a))))
    return rc, payloads, lines


def _feedback(env):
    j = Journal(env / "journal.sqlite3")
    rows = j.db.execute("SELECT item_name, predicted, actual, source, note FROM feedback "
                        "ORDER BY id").fetchall()
    j.close()
    return rows


def test_scan_dry_run_untouched(env, capsys):
    write(env / "Downloads/move_a.pdf")
    rc, payloads, _ = _main(env, "scan")
    assert rc == 0 and payloads == []
    assert (env / "Downloads/move_a.pdf").exists()
    assert not (env / "journal.sqlite3").exists()


def test_scan_apply_moves_enqueues_and_notifies(env, capsys):
    write(env / "Downloads/move_a.pdf", b"a")
    write(env / "Downloads/sugg_b.pdf", b"bb")
    write(env / "Downloads/low_c.txt", b"ccc")
    rc, payloads, _ = _main(env, "scan", "--apply", "-y")
    assert rc == 0
    assert (env / "Documents/Belgeler/move_a.pdf").exists()
    assert (env / "Downloads/_İncele/low_c.txt").exists()
    assert (env / "Downloads/sugg_b.pdf").exists()  # öneri: dokunulmadı
    kinds = [p["kind"] for p in payloads]
    # sugg_b yeni bir klasör öneriyor: genel öneri bildirimi yerine yeni klasör bildirimi
    assert kinds == ["move", "move", "new_folder"]
    assert payloads[2]["title"] == "Yeni klasör önerisi"
    assert "Okul/ENF1180" in payloads[2]["body"] and "sugg_b.pdf" in payloads[2]["body"]
    assert [a[0] for a in payloads[2]["actions"]] == ["accept", "review"]
    with SuggestionQueue(env / "journal.sqlite3") as q:
        [s] = q.pending()
    assert s.item_name == "sugg_b.pdf" and s.target == env / "Documents/Okul/ENF1180"

    # aynı tarama tekrar: kuyruk tekilleşir, yeni öneri bildirimi yok
    rc, payloads, _ = _main(env, "scan", "--apply", "-y")
    assert [p["kind"] for p in payloads] == []
    with SuggestionQueue(env / "journal.sqlite3") as q:
        assert q.pending_count() == 1


def test_scan_apply_no_notify(env, capsys):
    write(env / "Downloads/move_a.pdf")
    rc, payloads, _ = _main(env, "scan", "--apply", "-y", "--no-notify")
    assert rc == 0 and payloads == []


def test_notification_undo_action_end_to_end(env, capsys):
    f = write(env / "Downloads/move_a.pdf", b"a")
    _, payloads, _ = _main(env, "scan", "--apply", "-y")
    [p] = payloads
    assert not f.exists()
    infos = []
    # Gerçek worker eylem işleyicisi, gerçek CLI (undo --batch) ile
    r = notify.handle_action(p, "undo", info=lambda t, b: infos.append((t, b)))
    assert r == "undone", infos
    assert f.exists() and not (env / "Documents/Belgeler/move_a.pdf").exists()
    assert _feedback(env)[-1][2] is None and _feedback(env)[-1][4] == "undo"
    # ikinci kez: zaten geri alınmış, hata yok
    assert notify.handle_action(p, "undo", info=lambda t, b: infos.append((t, b))) == "undone"


def test_new_folder_notification_accept_end_to_end(env, capsys):
    write(env / "Downloads/sugg_x.pdf", b"x")
    _, payloads, _ = _main(env, "scan", "--apply", "-y")
    [p] = payloads
    assert p["kind"] == "new_folder"
    infos = []
    r = notify.handle_action(p, "accept", info=lambda t, b: infos.append((t, b)))
    assert r == "accepted", infos
    assert (env / "Documents/Okul/ENF1180/sugg_x.pdf").exists()
    with SuggestionQueue(env / "journal.sqlite3") as q:
        assert q.pending_count() == 0
    assert _feedback(env)[-1][4] == "accepted"
    # ikinci tıklama: öneri artık bekleyen değil
    assert notify.handle_action(p, "accept", info=lambda t, b: infos.append((t, b))) == "accept-failed"


def test_review_accept_unknown_id(env, capsys):
    write(env / "Downloads/sugg_y.pdf", b"y")
    _main(env, "scan", "--apply", "-y")
    rc, _, _ = _main(env, "review", "--accept", "999")
    assert rc == 1 and "bulunamadı" in capsys.readouterr().out


def test_many_new_folder_suggestions_coalesce(env, capsys):
    for i in range(4):
        write(env / f"Downloads/sugg_{i}.pdf", str(i).encode())
    _, payloads, _ = _main(env, "scan", "--apply", "-y")
    assert [p["kind"] for p in payloads] == ["suggest"]


def test_undo_batch_prefix_last_and_history(env, capsys):
    write(env / "Downloads/move_a.pdf", b"a")
    write(env / "Downloads/move_b.pdf", b"bb")
    _, payloads, _ = _main(env, "scan", "--apply", "-y")
    batch = payloads[0]["batches"][0]
    capsys.readouterr()
    cli.main(["--config-dir", str(env / "cfg"), "history", "-v"])
    assert f"batch={batch}" in capsys.readouterr().out
    assert cli.main(["--config-dir", str(env / "cfg"), "undo", "--batch", batch[:8]]) == 0
    assert (env / "Downloads/move_a.pdf").exists()
    assert cli.main(["--config-dir", str(env / "cfg"), "undo", "--batch", "ffffffffff"]) == 1
    assert cli.main(["--config-dir", str(env / "cfg"), "undo", "--last", "1"]) == 0
    assert (env / "Downloads/move_b.pdf").exists()
    capsys.readouterr()
    cli.main(["--config-dir", str(env / "cfg"), "history"])
    out = capsys.readouterr().out
    assert out.count("(geri alındı)") == 2 and "batch=" not in out


def _enqueue(env, *names):
    for n in names:
        write(env / "Downloads" / n, n.encode())
    _main(env, "scan", "--apply", "-y", "--no-notify")


def test_review_accept(env, capsys):
    _enqueue(env, "sugg_b.pdf")
    rc, _, out = _main(env, "review", answers=["e"])
    assert rc == 0
    assert (env / "Documents/Okul/ENF1180/sugg_b.pdf").exists()
    with SuggestionQueue(env / "journal.sqlite3") as q:
        [s] = q.all()
    assert s.status == ACCEPTED
    assert _feedback(env) == [("sugg_b.pdf", str(env / "Documents/Okul/ENF1180"),
                               str(env / "Documents/Okul/ENF1180"), "fake", "accepted")]
    j = Journal(env / "journal.sqlite3")
    [mv] = j.recent_moves(1)
    assert mv.source == "user"
    j.close()
    # review'dan yapılan taşıma da geri alınabilir
    assert cli.main(["--config-dir", str(env / "cfg"), "undo"]) == 0
    assert (env / "Downloads/sugg_b.pdf").exists()


def test_review_correct_existing_and_new_subfolder(env, capsys):
    _enqueue(env, "sugg_b.pdf", "sugg_c.pdf")
    (env / "Documents/Okul/BLM2611").mkdir()
    settings = load_settings(env / "cfg")
    dirs = Context(settings).existing_target_dirs()
    idx = dirs.index(env / "Documents/Okul/BLM2611") + 1
    answers = [
        "d", "99", str(idx),           # b: geçersiz numara, sonra BLM2611
        "d", "y", "../kaçış",          # c: tek kök (Okul); geçersiz ad → tekrar sor
        "y", "ENF1180 Programlama",
    ]
    rc, _, out = _main(env, "review", answers=answers)
    assert rc == 0, out
    assert (env / "Documents/Okul/BLM2611/sugg_b.pdf").exists()
    assert (env / "Documents/Okul/ENF1180 Programlama/sugg_c.pdf").exists()
    assert any("geçersiz klasör adı" in ln for ln in out)
    fb = _feedback(env)
    assert [r[4] for r in fb] == [CORRECTED, CORRECTED]
    assert fb[1][2] == str(env / "Documents/Okul/ENF1180 Programlama")
    with SuggestionQueue(env / "journal.sqlite3") as q:
        assert {s.status for s in q.all()} == {CORRECTED}


def test_review_reject_skip_quit_review_dir(env, capsys):
    _enqueue(env, "sugg_a.pdf", "sugg_b.pdf", "sugg_c.pdf", "sugg_d.pdf")
    rc, _, out = _main(env, "review", answers=["h", "a", "i", "x", "q"])
    assert rc == 0
    assert (env / "Downloads/sugg_a.pdf").exists()                # reddedildi, yerinde
    assert (env / "Downloads/sugg_b.pdf").exists()                # atlandı
    assert (env / "Downloads/_İncele/sugg_c.pdf").exists()        # incele
    assert any("geçersiz seçim" in ln for ln in out)
    with SuggestionQueue(env / "journal.sqlite3") as q:
        st = {s.item_name: s.status for s in q.all()}
        assert st == {"sugg_a.pdf": REJECTED, "sugg_b.pdf": "pending",
                      "sugg_c.pdf": REJECTED, "sugg_d.pdf": "pending"}
    assert [(r[0], r[2], r[4]) for r in _feedback(env)] == [
        ("sugg_a.pdf", None, "rejected"), ("sugg_c.pdf", None, "review_dir")]
    # reddedilen dosya sonraki taramada tekrar önerilmez
    _main(env, "scan", "--apply", "-y", "--no-notify")
    with SuggestionQueue(env / "journal.sqlite3") as q:
        assert {s.item_name for s in q.pending()} == {"sugg_b.pdf", "sugg_d.pdf"}


def test_review_rescan_detects_stale(env, capsys):
    _enqueue(env, "sugg_a.pdf", "sugg_b.pdf")
    (env / "Downloads/sugg_a.pdf").unlink()
    b = env / "Downloads/sugg_b.pdf"
    rc, _, out = _main(env, "review", answers=[])
    assert any("eskimiş" in ln for ln in out)
    st = b.stat()
    os.utime(b, (st.st_atime, st.st_mtime + 3))
    rc, _, out = _main(env, "review", answers=["e"])
    assert b.exists()  # değişmiş dosya taşınmaz
    with SuggestionQueue(env / "journal.sqlite3") as q:
        assert {s.status for s in q.all()} == {STALE}
    assert _feedback(env) == []


def test_review_trash_duplicate_only_with_confirmation(env, capsys):
    a = write(env / "Downloads/dup.pdf", b"same")
    b = write(env / "Downloads/dup (1).pdf", b"same")
    os.utime(b, (a.stat().st_atime, a.stat().st_mtime + 5))
    _main(env, "scan", "--apply", "-y", "--no-notify")
    trashed = []
    # dup.pdf asıl: [ç] reddedilir; dup (1).pdf: önce vazgeç, sonra onayla
    with SuggestionQueue(env / "journal.sqlite3") as q:
        order = [s.item_name for s in q.pending()]
    answers = []
    for n in order:
        answers += ["ç", "a"] if n == "dup.pdf" else ["ç", "h", "ç", "e"]
    settings = load_settings(env / "cfg")
    lines = []
    j = Journal(settings.journal_path)
    q = SuggestionQueue(settings.journal_path)
    sess = cli.ReviewSession(settings, q, j, ask=Script(*answers), out=lines.append,
                             trash=lambda paths: (trashed.extend(paths) or True, ""))
    stats = sess.run()
    q.close()
    j.close()
    assert trashed == [b]
    assert stats["trashed"] == 1
    assert any("sadece duplikat" in ln for ln in lines)
    assert any("vazgeçildi" in ln for ln in lines)
    with SuggestionQueue(settings.journal_path) as q2:
        st = {s.item_name: s.status for s in q2.all()}
    assert st["dup (1).pdf"] == TRASHED and st["dup.pdf"] == "pending"


def test_review_empty(env, capsys):
    rc, _, out = _main(env, "review")
    assert rc == 0 and out == []
    assert "Bekleyen öneri yok" in capsys.readouterr().out
