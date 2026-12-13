"""Taşıma günlüğü (SQLite). Undo ve öğrenme (F4) bu kayıtlara dayanır."""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY,
    started_at  REAL NOT NULL,
    mode        TEXT NOT NULL,          -- scan | watch | review | undo
    watch_dir   TEXT
);
CREATE TABLE IF NOT EXISTS moves (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER REFERENCES runs(id),
    batch       TEXT NOT NULL,          -- bir FileItem'ın tüm üyeleri aynı batch'te
    ts          REAL NOT NULL,
    src         TEXT NOT NULL,
    dst         TEXT NOT NULL,
    primary_src TEXT NOT NULL,          -- grubun ana dosyası
    source      TEXT,                   -- rules | semantic | llm | user
    confidence  REAL,
    reason      TEXT,
    undone_at   REAL
);
CREATE INDEX IF NOT EXISTS moves_batch ON moves(batch);
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    item_name   TEXT NOT NULL,
    predicted   TEXT,                   -- önerilen hedef klasör
    actual      TEXT,                   -- kullanıcının seçtiği hedef (NULL: reddedildi)
    source      TEXT,                   -- öneriyi yapan katman
    note        TEXT
);
"""


@dataclass
class MoveRecord:
    id: int
    batch: str
    ts: float
    src: Path
    dst: Path
    primary_src: Path
    source: str | None
    confidence: float | None
    reason: str | None
    undone_at: float | None


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def start_run(self, mode: str, watch_dir: Path | None = None) -> int:
        cur = self.db.execute(
            "INSERT INTO runs(started_at, mode, watch_dir) VALUES (?,?,?)",
            (time.time(), mode, str(watch_dir) if watch_dir else None),
        )
        self.db.commit()
        return cur.lastrowid

    @staticmethod
    def new_batch() -> str:
        return uuid.uuid4().hex

    def record_move(
        self, run_id: int | None, batch: str, src: Path, dst: Path, primary_src: Path,
        source: str | None, confidence: float | None, reason: str | None,
    ) -> None:
        self.db.execute(
            "INSERT INTO moves(run_id,batch,ts,src,dst,primary_src,source,confidence,reason)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, batch, time.time(), str(src), str(dst), str(primary_src),
             source, confidence, reason),
        )
        self.db.commit()

    def mark_undone(self, ids: list[int]) -> None:
        self.db.executemany(
            "UPDATE moves SET undone_at=? WHERE id=?", [(time.time(), i) for i in ids]
        )
        self.db.commit()

    def record_feedback(
        self, item_name: str, predicted: Path | None, actual: Path | None,
        source: str | None, note: str = "",
    ) -> None:
        self.db.execute(
            "INSERT INTO feedback(ts,item_name,predicted,actual,source,note) VALUES (?,?,?,?,?,?)",
            (time.time(), item_name, str(predicted) if predicted else None,
             str(actual) if actual else None, source, note),
        )
        self.db.commit()

    def _rows(self, sql: str, args: tuple = ()) -> list[MoveRecord]:
        out = []
        for r in self.db.execute(sql, args):
            out.append(MoveRecord(r[0], r[1], r[2], Path(r[3]), Path(r[4]), Path(r[5]),
                                  r[6], r[7], r[8], r[9]))
        return out

    _COLS = "id,batch,ts,src,dst,primary_src,source,confidence,reason,undone_at"

    def batch_moves(self, batch: str) -> list[MoveRecord]:
        return self._rows(f"SELECT {self._COLS} FROM moves WHERE batch=? ORDER BY id", (batch,))

    def last_batches(self, n: int, include_undone: bool = False) -> list[str]:
        cond = "" if include_undone else "WHERE undone_at IS NULL"
        rows = self.db.execute(
            f"SELECT batch, MAX(id) m FROM moves {cond} GROUP BY batch ORDER BY m DESC LIMIT ?",
            (n,),
        ).fetchall()
        return [r[0] for r in rows]

    def was_undone(self, path: Path, mtime: float) -> bool:
        """Bu yoldan yapılan bir taşıma, dosya son değiştikten SONRA geri alındıysa True.

        Geri alma dosyayı mtime'ını koruyarak eski yerine koyar, yani mtime < undone_at.
        Aynı adla yeniden indirilen dosyanın mtime'ı daha yenidir; o yeniden işlenir.
        """
        row = self.db.execute(
            "SELECT 1 FROM moves WHERE src=? AND undone_at IS NOT NULL AND undone_at >= ? LIMIT 1",
            (str(path), mtime),
        ).fetchone()
        return row is not None

    def recent_moves(self, n: int = 20) -> list[MoveRecord]:
        return self._rows(f"SELECT {self._COLS} FROM moves ORDER BY id DESC LIMIT ?", (n,))
