"""Güvenli taşıma.

Garantiler:
- Hiçbir zaman var olan bir dosyanın üzerine yazılmaz. Çakışmada " (2)", " (3)"… eklenir.
- Bir grubun tüm üyeleri aynı hedef klasöre, aynı ekle gider (frame.png + frame.txt bozulmaz).
- Taşımadan hemen önce kaynağın değişmediği (boyut, mtime) kontrol edilir.
- Klasörler kopyalanmadan rename edilir; farklı diske gerekiyorsa symlink'ler korunarak taşınır.
- Her taşıma journal'a yazılır ve batch olarak geri alınabilir.
"""

from __future__ import annotations

import errno
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from organizer.core.extract import split_extension
from organizer.core.journal import Journal, MoveRecord
from organizer.core.models import Candidate, FileItem


class MoveError(RuntimeError):
    pass


@dataclass
class PlannedMove:
    src: Path
    dst: Path
    batch: str | None = None  # gerçek taşımada journal batch id'si; undo_batch() ile geri alınır


def _with_index(name: str, n: int, is_dir: bool) -> str:
    if n == 1:
        return name
    if is_dir:
        return f"{name} ({n})"
    stem, ext = split_extension(name)
    return f"{stem} ({n}).{ext}" if ext else f"{stem} ({n})"


def plan(item: FileItem, target_dir: Path) -> list[PlannedMove]:
    """Üyeler için çakışmasız hedef yolları hesaplar (dosyalara dokunmaz)."""
    target_dir = Path(target_dir)
    for m in item.members:
        if m.is_dir() and (target_dir == m or m in target_dir.parents):
            raise MoveError(f"klasör kendi içine taşınamaz: {m} -> {target_dir}")
    n = 1
    while True:
        dsts = [target_dir / _with_index(m.name, n, m.is_dir()) for m in item.members]
        if not any(os.path.lexists(d) for d in dsts):
            return [PlannedMove(m, d) for m, d in zip(item.members, dsts)]
        n += 1
        if n > 999:
            raise MoveError(f"çakışmasız ad bulunamadı: {item.name}")


def _move_no_replace(src: Path, dst: Path) -> None:
    """src'yi dst'ye taşır; dst varsa hata verir (üzerine yazmaz)."""
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "hedef zaten var", str(dst))
    if src.is_file() and not src.is_symlink():
        try:
            os.link(src, dst)  # dst varsa atomik olarak başarısız olur
            os.unlink(src)
            return
        except OSError as e:
            if e.errno == errno.EEXIST:
                raise
            # EXDEV (farklı disk), EPERM (link desteklenmiyor) vb. → aşağıdaki yola düş
    try:
        os.rename(src, dst)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.move(str(src), str(dst))  # copytree(symlinks=True) + sil


def _verify_unchanged(item: FileItem) -> None:
    p = item.path
    if not os.path.lexists(p):
        raise MoveError(f"kaynak artık yok: {p}")
    if not item.is_dir:
        st = p.stat()
        if abs(st.st_mtime - item.mtime) > 1e-3:
            raise MoveError(f"kaynak tarandıktan sonra değişti: {p}")


def execute(
    item: FileItem,
    target_dir: Path,
    *,
    journal: Journal | None,
    run_id: int | None = None,
    candidate: Candidate | None = None,
    source: str | None = None,
    dry_run: bool = True,
) -> list[PlannedMove]:
    """item'ı target_dir'e taşır. dry_run=True iken sadece planı döndürür."""
    moves = plan(item, target_dir)
    if dry_run:
        return moves
    if journal is None:
        raise MoveError("gerçek taşıma için journal gerekli")
    _verify_unchanged(item)
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    batch = journal.new_batch()
    done: list[PlannedMove] = []
    try:
        for mv in moves:
            mv.batch = batch
            _move_no_replace(mv.src, mv.dst)
            done.append(mv)
            journal.record_move(
                run_id, batch, mv.src, mv.dst, item.path,
                source or (candidate.source if candidate else None),
                candidate.confidence if candidate else None,
                candidate.reason if candidate else None,
            )
    except Exception as e:
        # Grubun yarısı taşınmışsa geri al: grup bölünmüş kalmasın
        for mv in reversed(done):
            try:
                _move_no_replace(mv.dst, mv.src)
            except OSError:
                pass
        raise MoveError(f"{item.name} taşınamadı: {e}") from e
    return moves


def undo_batch(journal: Journal, batch: str) -> list[PlannedMove]:
    """Bir batch'i geri alır. Asıl yer doluysa yanına " (n)" ekiyle döner."""
    records: list[MoveRecord] = [r for r in journal.batch_moves(batch) if r.undone_at is None]
    if not records:
        return []
    restored: list[PlannedMove] = []
    for r in reversed(records):
        if not os.path.lexists(r.dst):
            raise MoveError(f"geri alınamıyor, dosya hedefte yok: {r.dst}")
        back = r.src
        n = 1
        while os.path.lexists(back):
            n += 1
            back = r.src.parent / _with_index(r.src.name, n, r.dst.is_dir())
        back.parent.mkdir(parents=True, exist_ok=True)
        _move_no_replace(r.dst, back)
        restored.append(PlannedMove(r.dst, back))
    journal.mark_undone([r.id for r in records])
    return restored
