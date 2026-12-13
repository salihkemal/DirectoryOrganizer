from __future__ import annotations

import os
from pathlib import Path

from organizer.core.grouping import scan
from organizer.core.journal import Journal
from organizer.core.models import Action, Candidate, Decision
from organizer.core.queue import (
    ACCEPTED,
    PENDING,
    REJECTED,
    STALE,
    SuggestionQueue,
)

from .conftest import write


def _decision(settings, path: Path, target: Path, conf=0.7) -> Decision:
    item = next(i for i in scan(path.parent, settings).items if i.path == path)
    c = Candidate(target, conf, "test", "rules")
    return Decision(item, Action.SUGGEST, target=target, chosen=c, candidates=[c])


def test_enqueue_dedup_and_update(settings, home):
    f = write(home / "Downloads/a.pdf", b"%PDF-1.4 x")
    t1 = home / "Documents/Belgeler"
    t2 = home / "Documents/Okul/ENF1180"
    q = SuggestionQueue(settings.journal_path)
    sid, new = q.enqueue(_decision(settings, f, t1), info="pdf")
    assert new
    sid2, new2 = q.enqueue(_decision(settings, f, t2, 0.8))
    assert sid2 == sid and not new2
    [s] = q.pending()
    assert s.target == t2 and s.confidence == 0.8 and s.members == [f]
    assert s.status == PENDING and s.kind == "file"
    q.close()


def test_same_file_as_journal(settings, home):
    f = write(home / "Downloads/a.pdf")
    j = Journal(settings.journal_path)
    with SuggestionQueue(settings.journal_path) as q:
        q.enqueue(_decision(settings, f, home / "Documents/Belgeler"))
    tables = {r[0] for r in j.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"moves", "feedback", "suggestions"} <= tables
    j.close()


def test_stale_missing_or_changed(settings, home):
    a = write(home / "Downloads/a.pdf", b"aaa")
    b = write(home / "Downloads/b.pdf", b"bbbb")
    c = write(home / "Downloads/c.pdf", b"ccccc")
    t = home / "Documents/Belgeler"
    q = SuggestionQueue(settings.journal_path)
    for p in (a, b, c):
        q.enqueue(_decision(settings, p, t))
    a.unlink()
    st = b.stat()
    os.utime(b, (st.st_atime, st.st_mtime + 10))
    stale = q.refresh_stale()
    assert {s.item_name for s in stale} == {"a.pdf", "b.pdf"}
    assert [s.item_name for s in q.pending()] == ["c.pdf"]
    assert q.get(stale[0].id).status == STALE
    # stale olduktan sonra tekrar önerilebilir
    _, new = q.enqueue(_decision(settings, b, t))
    assert new and q.pending_count() == 2
    q.close()


def test_rejected_not_resuggested_until_changed(settings, home):
    f = write(home / "Downloads/a.pdf", b"aaa")
    t = home / "Documents/Belgeler"
    q = SuggestionQueue(settings.journal_path)
    sid, _ = q.enqueue(_decision(settings, f, t))
    q.resolve(sid, REJECTED)
    sid2, new = q.enqueue(_decision(settings, f, t))
    assert sid2 == sid and not new and q.pending_count() == 0
    st = f.stat()
    os.utime(f, (st.st_atime, st.st_mtime + 5))
    _, new = q.enqueue(_decision(settings, f, t))
    assert new and q.pending_count() == 1
    q.close()


def test_group_members_stored(settings, home):
    png = write(home / "Downloads/frame.png", b"\x89PNG")
    write(home / "Downloads/frame.txt", b"t")
    q = SuggestionQueue(settings.journal_path)
    q.enqueue(_decision(settings, png, home / "Documents/Belgeler"))
    [s] = q.pending()
    assert s.kind == "group" and {m.name for m in s.members} == {"frame.png", "frame.txt"}
    (home / "Downloads/frame.txt").unlink()
    assert q.refresh_stale()[0].note.startswith("grup üyesi eksik")
    q.resolve(s.id, ACCEPTED, actual=home / "x")
    assert q.get(s.id).actual == home / "x"
    q.close()
