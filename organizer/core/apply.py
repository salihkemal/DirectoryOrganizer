"""Kararları uygular: MOVE/REVIEW taşınır, SUGGEST öneri kuyruğuna eklenir.

`organizer scan --apply` ve watcher aynı yolu kullanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from organizer.core.config import Settings
from organizer.core.journal import Journal
from organizer.core.models import Action, Decision
from organizer.core.mover import MoveError, execute
from organizer.core.queue import SuggestionQueue


@dataclass
class Applied:
    moved: list[tuple[str, Path, str | None]] = field(default_factory=list)  # (ad, hedef, batch)
    failed: list[str] = field(default_factory=list)
    new_suggestions: int = 0
    pending: int = 0
    # yeni klasör öneren yeni öneriler: (öneri id, ad, hedef)
    new_folder: list[tuple[int, str, Path]] = field(default_factory=list)


def split(decisions: list[Decision]) -> tuple[list[Decision], list[Decision]]:
    """(taşınacaklar, önerilecekler)"""
    todo = [d for d in decisions if d.action in (Action.MOVE, Action.REVIEW) and d.target]
    suggest = [d for d in decisions if d.action == Action.SUGGEST and d.target]
    return todo, suggest


def apply_decisions(
    decisions: list[Decision],
    settings: Settings,
    *,
    mode: str,
    watch_dir: Path,
    describe: Callable[[object], str] = lambda item: "",
    on_move: Callable[[str, Path], None] | None = None,
    on_error: Callable[[str], None] | None = None,
) -> Applied:
    todo, suggest = split(decisions)
    out = Applied()
    if todo:
        journal = Journal(settings.journal_path)
        try:
            run_id = journal.start_run(mode, watch_dir)
            for d in todo:
                try:
                    moves = execute(d.item, d.target, journal=journal, run_id=run_id,
                                    candidate=d.chosen, dry_run=False)
                except MoveError as e:
                    out.failed.append(str(e))
                    if on_error:
                        on_error(str(e))
                    continue
                out.moved.append((d.item.name, moves[0].dst, moves[0].batch))
                if on_move:
                    on_move(d.item.name, moves[0].dst)
        finally:
            journal.close()
    if suggest:
        with SuggestionQueue(settings.journal_path) as q:
            for d in suggest:
                sid, is_new = q.enqueue(d, info=describe(d.item))
                out.new_suggestions += is_new
                if is_new and sid is not None and d.chosen and d.chosen.new_folder:
                    out.new_folder.append((sid, d.item.name, d.target))
            out.pending = q.pending_count()
    return out
