"""Öneri kuyruğu (SQLite, journal ile aynı dosya).

SUGGEST kararları buraya yazılır; kullanıcı `organizer review` ile tek tek
onaylar, düzeltir veya reddeder. Bekleyen (pending) öneriler öğe yoluna göre
tekildir: aynı dosya tekrar tarandığında yeni satır açılmaz, mevcut satır
güncellenir.

Durumlar:
    pending    onay bekliyor
    accepted   önerilen hedefe taşındı
    corrected  kullanıcının seçtiği başka bir hedefe taşındı
    rejected   reddedildi, yerinde bırakıldı (veya _İncele'ye gönderildi)
    trashed    duplikat olduğu için çöpe atıldı (gio trash, geri alınabilir)
    stale      kaynak artık yok veya önerildikten sonra değişti
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from organizer.core.models import FLAG_DUPLICATE, Decision

PENDING = "pending"
ACCEPTED = "accepted"
REJECTED = "rejected"
CORRECTED = "corrected"
TRASHED = "trashed"
STALE = "stale"
STATUSES = {PENDING, ACCEPTED, REJECTED, CORRECTED, TRASHED, STALE}

SCHEMA = """
CREATE TABLE IF NOT EXISTS suggestions (
    id           INTEGER PRIMARY KEY,
    ts           REAL NOT NULL,          -- son kuyruğa eklenme/güncellenme zamanı
    item_path    TEXT NOT NULL,          -- birincil yol
    item_name    TEXT NOT NULL,
    members      TEXT NOT NULL,          -- JSON: birlikte taşınacak tüm yollar
    kind         TEXT NOT NULL,          -- file | group | directory
    size         INTEGER NOT NULL,
    mtime        REAL NOT NULL,          -- önerildiği andaki mtime; değişirse stale
    target       TEXT,                   -- önerilen hedef klasör
    confidence   REAL,
    source       TEXT,                   -- rules | semantic | llm | ...
    reason       TEXT,
    new_folder   INTEGER NOT NULL DEFAULT 0,
    info         TEXT NOT NULL DEFAULT '',   -- kısa açıklama (mime, sayfa, exif…)
    flags        TEXT NOT NULL DEFAULT '[]', -- JSON
    duplicate_of TEXT,
    status       TEXT NOT NULL DEFAULT 'pending',
    resolved_at  REAL,
    actual       TEXT,                   -- sonuçta gidilen klasör (varsa)
    note         TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS suggestions_path ON suggestions(item_path, status);
"""

_COLS = ("id,ts,item_path,item_name,members,kind,size,mtime,target,confidence,source,reason,"
         "new_folder,info,flags,duplicate_of,status,resolved_at,actual,note")


@dataclass
class Suggestion:
    id: int
    ts: float
    item_path: Path
    item_name: str
    members: list[Path]
    kind: str
    size: int
    mtime: float
    target: Path | None
    confidence: float | None
    source: str | None
    reason: str | None
    new_folder: bool = False
    info: str = ""
    flags: list[str] = field(default_factory=list)
    duplicate_of: Path | None = None
    status: str = PENDING
    resolved_at: float | None = None
    actual: Path | None = None
    note: str = ""

    @property
    def is_dir(self) -> bool:
        return self.kind == "directory"

    @property
    def is_duplicate(self) -> bool:
        return FLAG_DUPLICATE in self.flags and self.duplicate_of is not None


def _row(r: tuple) -> Suggestion:
    return Suggestion(
        id=r[0], ts=r[1], item_path=Path(r[2]), item_name=r[3],
        members=[Path(m) for m in json.loads(r[4])], kind=r[5], size=r[6], mtime=r[7],
        target=Path(r[8]) if r[8] else None, confidence=r[9], source=r[10], reason=r[11],
        new_folder=bool(r[12]), info=r[13], flags=json.loads(r[14]),
        duplicate_of=Path(r[15]) if r[15] else None, status=r[16], resolved_at=r[17],
        actual=Path(r[18]) if r[18] else None, note=r[19],
    )


def stale_reason(s: Suggestion) -> str | None:
    """Öneri artık geçersizse nedenini döndürür (kaynak yok, üye eksik, değişti)."""
    if not os.path.lexists(s.item_path):
        return "kaynak artık yok"
    for m in s.members:
        if not os.path.lexists(m):
            return f"grup üyesi eksik: {m.name}"
    if not s.is_dir:
        try:
            st = s.item_path.stat()
        except OSError as e:
            return f"okunamadı: {e}"
        if abs(st.st_mtime - s.mtime) > 1e-3:
            return "önerildikten sonra değişti"
    return None


class SuggestionQueue:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=10)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "SuggestionQueue":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- yazma ---------------------------------------------------------------

    def enqueue(self, decision: Decision, info: str = "") -> tuple[int | None, bool]:
        """Kararı kuyruğa ekler. (id, yeni_mi) döndürür.

        Aynı yol zaten bekliyorsa satır güncellenir (yeni_mi=False). Kullanıcı aynı
        dosyayı (aynı mtime ile) daha önce reddettiyse tekrar önerilmez: (id, False).
        """
        it = decision.item
        c = decision.chosen
        target = decision.target or (c.target if c else None)
        path = str(it.path)
        rejected = self.db.execute(
            "SELECT id FROM suggestions WHERE item_path=? AND status=? AND abs(mtime-?)<1e-3"
            " ORDER BY id DESC LIMIT 1",
            (path, REJECTED, it.mtime),
        ).fetchone()
        if rejected:
            return rejected[0], False
        values = dict(
            ts=time.time(), item_name=it.name,
            members=json.dumps([str(m) for m in it.members], ensure_ascii=False),
            kind=it.kind.value, size=it.size, mtime=it.mtime,
            target=str(target) if target else None,
            confidence=c.confidence if c else None, source=c.source if c else None,
            reason=c.reason if c else None, new_folder=int(bool(c and c.new_folder)),
            info=info, flags=json.dumps(sorted(it.flags)),
            duplicate_of=str(it.duplicate_of) if it.duplicate_of else None,
        )
        existing = self.db.execute(
            "SELECT id FROM suggestions WHERE item_path=? AND status=? ORDER BY id DESC LIMIT 1",
            (path, PENDING),
        ).fetchone()
        if existing:
            sets = ",".join(f"{k}=?" for k in values)
            self.db.execute(f"UPDATE suggestions SET {sets} WHERE id=?",
                            (*values.values(), existing[0]))
            self.db.commit()
            return existing[0], False
        cols = ",".join(["item_path", *values])
        marks = ",".join("?" * (len(values) + 1))
        cur = self.db.execute(f"INSERT INTO suggestions({cols}) VALUES ({marks})",
                              (path, *values.values()))
        self.db.commit()
        return cur.lastrowid, True

    def resolve(self, sid: int, status: str, actual: Path | None = None, note: str = "") -> None:
        if status not in STATUSES or status == PENDING:
            raise ValueError(f"geçersiz durum: {status}")
        self.db.execute(
            "UPDATE suggestions SET status=?, resolved_at=?, actual=?, note=? WHERE id=?",
            (status, time.time(), str(actual) if actual else None, note, sid),
        )
        self.db.commit()

    def refresh_stale(self) -> list[Suggestion]:
        """Bekleyenlerden geçersiz olanları stale yapar; stale olanları döndürür."""
        out = []
        for s in self.pending():
            why = stale_reason(s)
            if why:
                self.resolve(s.id, STALE, note=why)
                s.status, s.note = STALE, why
                out.append(s)
        return out

    # --- okuma ---------------------------------------------------------------

    def get(self, sid: int) -> Suggestion | None:
        r = self.db.execute(f"SELECT {_COLS} FROM suggestions WHERE id=?", (sid,)).fetchone()
        return _row(r) if r else None

    def pending(self) -> list[Suggestion]:
        rows = self.db.execute(
            f"SELECT {_COLS} FROM suggestions WHERE status=? ORDER BY id", (PENDING,)
        ).fetchall()
        return [_row(r) for r in rows]

    def pending_count(self) -> int:
        return self.db.execute(
            "SELECT COUNT(*) FROM suggestions WHERE status=?", (PENDING,)
        ).fetchone()[0]

    def all(self) -> list[Suggestion]:
        return [_row(r) for r in self.db.execute(f"SELECT {_COLS} FROM suggestions ORDER BY id")]
