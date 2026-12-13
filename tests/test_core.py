from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from organizer.core import extract as ext_mod
from organizer.core.config import ConfigError, load_settings
from organizer.core.extract import extract, split_extension
from organizer.core.grouping import scan
from organizer.core.journal import Journal
from organizer.core.models import (
    FLAG_CONTAINS_VENV,
    FLAG_COPY_SUFFIX,
    FLAG_DUPLICATE,
    FLAG_MIME_MISMATCH,
    FLAG_SENSITIVE,
    Action,
    Candidate,
    DirKind,
    Extracted,
    FileItem,
    ItemKind,
)
from organizer.core.mover import MoveError, execute, plan, undo_batch
from organizer.core.pipeline import classify_item, decide
from organizer.core.textnorm import fold, name_key, strip_copy_suffix, tr_lower

from .conftest import write


# --- textnorm -------------------------------------------------------------

def test_turkish_lower_and_fold():
    assert tr_lower("İSTANBUL IŞIK") == "istanbul ışık"
    assert fold("OPTİMİZASYON TEKNİKLERİ") == "optimizasyon teknikleri"
    assert fold("DİFERANSİYEL") == fold("Diferansiyel") == "diferansiyel"
    assert fold("Çalışma Notu") == "calisma notu"


def test_copy_suffix_and_name_key():
    assert strip_copy_suffix("Vize 1 (1)") == ("Vize 1", 1)
    assert strip_copy_suffix("Vize 1") == ("Vize 1", None)
    assert strip_copy_suffix("hafta(2)") == ("hafta(2)", None)  # boşluksuz ek tarayıcı eki değil
    assert name_key("ENF1180_Questions (1)") == "enf1180 questions"


def test_split_extension():
    assert split_extension("a.tar.gz") == ("a", "tar.gz")
    assert split_extension("Vize 1.PDF") == ("Vize 1", "pdf")
    assert split_extension(".bashrc") == (".bashrc", "")
    assert split_extension("README") == ("README", "")


# --- config ---------------------------------------------------------------

def test_load_settings(tmp_path: Path):
    (tmp_path / "settings.yaml").write_text(
        "watch_dir: ~/Downloads\ntargets:\n  - path: ~/Documents/Okul\n    children_are_targets: true\n"
        "classifiers: [rules]\nllm:\n  model: x\n", encoding="utf-8")
    (tmp_path / "rules.yaml").write_text("courses: {ENF1180: {name: PL}}\n", encoding="utf-8")
    s = load_settings(tmp_path)
    assert s.watch_dir == Path.home() / "Downloads"
    assert s.review_dir == Path.home() / "Downloads" / "_İncele"
    assert s.targets[0].children_are_targets
    assert s.classifier_settings["llm"]["model"] == "x"
    assert s.rules["courses"]["ENF1180"]["name"] == "PL"


def test_load_settings_errors(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_settings(tmp_path)  # settings.yaml yok
    (tmp_path / "settings.yaml").write_text("watch_dir: ~/Downloads\ntargets: []\n")
    with pytest.raises(ConfigError):
        load_settings(tmp_path)
    (tmp_path / "settings.yaml").write_text(
        "targets: [{path: ~/x}]\nthresholds: {auto_move: 0.3, suggest: 0.6}\n")
    with pytest.raises(ConfigError):
        load_settings(tmp_path)
    (tmp_path / "settings.yaml").write_text("targets: [{path: ~/x}]\nwatcher: {bogus: 1}\n")
    with pytest.raises(ConfigError):
        load_settings(tmp_path)


# --- grouping -------------------------------------------------------------

def _by_name(result):
    return {i.name: i for i in result.items}


def test_groups_html_companion_and_sidecar(settings):
    dl = settings.watch_dir
    write(dl / "Path planning.html", "<title>PP</title>")
    write(dl / "Path planning_files/a.css", "x")
    write(dl / "frame000000.png", b"\x89PNG")
    write(dl / "frame000000.txt", "14 0.1 0.2 0.3 0.4")
    # Aynı stem, iki görsel: sidecar değil, ayrı kalmalı
    write(dl / "img.jpeg", b"a")
    write(dl / "img.png", b"bb")
    items = _by_name(scan(dl, settings))
    assert items["Path planning.html"].kind == ItemKind.GROUP
    assert [m.name for m in items["Path planning.html"].members] == ["Path planning.html", "Path planning_files"]
    assert "Path planning_files" not in items
    assert [m.name for m in items["frame000000.png"].members] == ["frame000000.png", "frame000000.txt"]
    assert "frame000000.txt" not in items
    assert items["img.jpeg"].kind == ItemKind.FILE and items["img.png"].kind == ItemKind.FILE


def test_skips_partial_hidden_symlink_review(settings):
    dl = settings.watch_dir
    write(dl / "big.iso.crdownload")
    write(dl / "big.iso")  # tarayıcı hedef adı önceden oluşturmuş olabilir
    write(dl / ".hidden")
    write(dl / "real.txt", "hi")
    os.symlink(dl / "real.txt", dl / "link.txt")
    settings.review_dir.mkdir()
    res = scan(dl, settings)
    assert [i.name for i in res.items] == ["real.txt"]
    reasons = {p.name: r for p, r in res.skipped}
    assert reasons["big.iso.crdownload"] == reasons["big.iso"] == "indirme sürüyor"
    assert reasons["link.txt"] == "symlink"
    assert reasons["_İncele"] == "inceleme klasörü"


def test_settle_skips_recent(settings):
    write(settings.watch_dir / "new.pdf")
    assert scan(settings.watch_dir, settings, settle=True).items == []
    assert len(scan(settings.watch_dir, settings, settle=False).items) == 1


def test_directory_kinds(settings):
    dl = settings.watch_dir
    write(dl / "venv/pyvenv.cfg", "home=/usr")
    write(dl / "proj/README.md", "# x")
    write(dl / "proj/.venv/pyvenv.cfg", "home=/usr")
    write(dl / "proj/.venv/lib/big.py", "x" * 1000)
    write(dl / "sdk/CMakeLists.txt")
    for i in range(3):
        write(dl / f"sdk/lib/libx{i}.so")
    write(dl / "font/__MACOSX/._a")
    write(dl / "font/a.ttf")
    write(dl / "font/b.otf")
    write(dl / "pics/a.png")
    write(dl / "pics/b.jpg")
    write(dl / "nest/nest/file.txt")
    items = _by_name(scan(dl, settings))
    assert items["venv"].dir_kind == DirKind.VENV
    assert items["proj"].dir_kind == DirKind.PROJECT
    assert FLAG_CONTAINS_VENV in items["proj"].flags
    assert items["proj"].size >= 1000  # venv içi boyuta dahil
    assert items["sdk"].dir_kind == DirKind.SDK
    assert items["font"].dir_kind == DirKind.FONT
    assert items["pics"].dir_kind == DirKind.MEDIA
    assert "nested_same_name" in items["nest"].dir_markers


def test_duplicates_and_copy_suffix(settings):
    dl = settings.watch_dir
    a = write(dl / "Vize 1.pdf", b"same-bytes")
    b = write(dl / "Vize 1 (1).pdf", b"same-bytes")
    write(dl / "other.pdf", b"diff-bytes")
    os.utime(a, (1000, 1000))
    os.utime(b, (2000, 2000))
    items = _by_name(scan(dl, settings))
    assert FLAG_DUPLICATE in items["Vize 1 (1).pdf"].flags
    assert items["Vize 1 (1).pdf"].duplicate_of == a
    assert FLAG_DUPLICATE not in items["Vize 1.pdf"].flags
    assert FLAG_COPY_SUFFIX in items["Vize 1 (1).pdf"].flags
    assert FLAG_DUPLICATE not in items["other.pdf"].flags


# --- extract --------------------------------------------------------------

def _item(path: Path) -> FileItem:
    stem, ext = split_extension(path.name)
    st = path.stat()
    return FileItem(path=path, kind=ItemKind.FILE, members=[path], size=st.st_size,
                    mtime=st.st_mtime, extension=ext, stem=stem)


def test_extract_docx_pptx(settings, tmp_path):
    import docx
    from pptx import Presentation

    d = docx.Document()
    d.add_paragraph("Diferansiyel denklemler ödev 3")
    d.core_properties.title = "Ödev"
    d.save(tmp_path / "a.docx")
    ex = extract(_item(tmp_path / "a.docx"), settings.extract)
    assert "Diferansiyel" in ex.text and ex.title == "Ödev" and ex.word_count == 4

    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Boole Cebri"
    prs.save(tmp_path / "b.pptx")
    ex = extract(_item(tmp_path / "b.pptx"), settings.extract)
    assert "Boole Cebri" in ex.text and ex.page_count == 1


def test_ooxml_mime_fix(tmp_path):
    p = tmp_path / "x.pptx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("[Content_Types].xml", "<x/>")
        z.writestr("ppt/presentation.xml", "<x/>")
    item = _item(p)
    ex = Extracted(raw_mime="application/zip", mime="application/zip")
    ext_mod._fix_ooxml_mime(p, "pptx", ex, item)
    assert ex.mime.endswith("presentationml.presentation")
    assert FLAG_MIME_MISMATCH not in item.flags

    q = tmp_path / "fake.docx"
    with zipfile.ZipFile(q, "w") as z:
        z.writestr("readme.txt", "x")
    item = _item(q)
    ex = Extracted(raw_mime="application/zip", mime="application/zip")
    ext_mod._fix_ooxml_mime(q, "docx", ex, item)
    assert FLAG_MIME_MISMATCH in item.flags


def test_extract_zip_lists_without_extracting(settings, tmp_path):
    p = tmp_path / "nyp07.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("nyp-07a/Child.java", "class Child {}")
    ex = extract(_item(p), settings.extract)
    assert ex.archive_members == ["nyp-07a/Child.java"]
    assert not (tmp_path / "nyp-07a").exists()


def test_extract_image_exif(settings, tmp_path):
    from PIL import Image

    im = Image.new("RGB", (4, 3))
    exif = Image.Exif()
    exif[271] = "samsung"
    exif[272] = "Galaxy S25"
    im.save(tmp_path / "p.jpg", exif=exif)
    ex = extract(_item(tmp_path / "p.jpg"), settings.extract)
    assert ex.exif["Model"] == "Galaxy S25" and ex.exif["Size"] == "4x3"


def test_extract_never_raises_on_garbage(settings, tmp_path):
    p = write(tmp_path / "broken.docx", b"not a zip")
    ex = extract(_item(p), settings.extract)
    assert ex.errors


# --- mover + journal ------------------------------------------------------

def test_plan_conflict_keeps_group_together(settings, home):
    dl = settings.watch_dir
    write(dl / "frame.png")
    write(dl / "frame.txt")
    target = home / "Documents/Belgeler"
    write(target / "frame.txt")  # sadece yan dosya çakışıyor
    item = _by_name(scan(dl, settings))["frame.png"]
    moves = plan(item, target)
    assert [m.dst.name for m in moves] == ["frame (2).png", "frame (2).txt"]


def test_execute_and_undo_roundtrip(settings, home):
    dl = settings.watch_dir
    write(dl / "a.html", "<p>x</p>")
    write(dl / "a_files/s.css", "x")
    existing = write(home / "Documents/Belgeler/a.html", "OLD")
    item = _by_name(scan(dl, settings))["a.html"]
    j = Journal(settings.journal_path)
    cand = Candidate(home / "Documents/Belgeler", 0.9, "test", "rules")
    moves = execute(item, cand.target, journal=j, candidate=cand, dry_run=False)
    assert existing.read_text() == "OLD"  # üzerine yazılmadı
    assert (home / "Documents/Belgeler/a (2).html").exists()
    assert (home / "Documents/Belgeler/a_files (2)/s.css").exists()
    assert not (dl / "a.html").exists()
    rec = j.recent_moves()
    assert {r.source for r in rec} == {"rules"} and len(rec) == 2

    assert moves[0].batch and moves[0].batch == j.last_batches(1)[0]
    undo_batch(j, moves[0].batch)
    assert (dl / "a.html").exists() and (dl / "a_files/s.css").exists()
    assert not (home / "Documents/Belgeler/a (2).html").exists()
    assert j.last_batches(1) == []
    j.close()


def test_dry_run_touches_nothing(settings, home):
    p = write(settings.watch_dir / "x.pdf")
    item = _by_name(scan(settings.watch_dir, settings))["x.pdf"]
    execute(item, home / "Documents/Belgeler", journal=None, dry_run=True)
    assert p.exists() and not settings.journal_path.exists()


def test_execute_refuses_changed_source_and_self_move(settings, home):
    dl = settings.watch_dir
    p = write(dl / "x.pdf")
    item = _by_name(scan(dl, settings))["x.pdf"]
    os.utime(p, (item.mtime + 10, item.mtime + 10))
    j = Journal(settings.journal_path)
    with pytest.raises(MoveError):
        execute(item, home / "Documents/Belgeler", journal=j, dry_run=False)
    assert p.exists()

    write(dl / "proj/README.md")
    d = _by_name(scan(dl, settings))["proj"]
    with pytest.raises(MoveError):
        plan(d, dl / "proj" / "sub")
    j.close()


# --- pipeline ---------------------------------------------------------------

class Fake:
    def __init__(self, name, cands, accepts_sensitive=True):
        self.name = name
        self.cands = cands
        self.accepts_sensitive = accepts_sensitive
        self.calls = 0

    def classify(self, item, ctx):
        self.calls += 1
        return self.cands


def test_decide_thresholds_and_allowed(settings, ctx, home):
    p = write(settings.watch_dir / "x.pdf")
    item = _item(p)
    okul = home / "Documents/Okul/ENF1180"  # henüz yok ama children_are_targets altında
    assert decide(item, [Candidate(okul, 0.9, "r", "rules")], ctx).action == Action.MOVE
    assert decide(item, [Candidate(okul, 0.6, "r", "rules")], ctx).action == Action.SUGGEST
    d = decide(item, [Candidate(okul, 0.2, "r", "rules")], ctx)
    assert d.action == Action.REVIEW and d.target == settings.review_dir
    d = decide(item, [Candidate(home / "Documents/Okul/ENF1180/deep", 0.99, "r", "llm")], ctx)
    assert d.action == Action.SKIP and "izinsiz" in d.note
    d = decide(item, [Candidate(Path("/etc"), 0.99, "r", "llm")], ctx)
    assert d.action == Action.SKIP


def test_decide_combines_agreeing_sources(settings, ctx, home):
    item = _item(write(settings.watch_dir / "x.pdf"))
    t = home / "Documents/Belgeler"
    d = decide(item, [Candidate(t, 0.7, "a", "semantic"), Candidate(t, 0.6, "b", "llm")], ctx)
    assert d.chosen.confidence == pytest.approx(0.88)
    assert d.action == Action.MOVE and d.chosen.source == "llm+semantic"


def test_project_dir_never_auto_moved(settings, ctx, home):
    write(settings.watch_dir / "proj/README.md")
    item = _by_name(scan(settings.watch_dir, settings))["proj"]
    d = decide(item, [Candidate(home / "Projeler/proj", 0.99, "r", "rules")], ctx)
    assert d.action == Action.SUGGEST


def test_classify_item_early_exit_and_sensitive(settings, ctx, home):
    item = _item(write(settings.watch_dir / "x.txt", "hello"))
    t = home / "Documents/Belgeler"
    rules = Fake("rules", [Candidate(t, 0.95, "r", "rules")])
    llm = Fake("llm", [Candidate(t, 0.5, "l", "llm")], accepts_sensitive=False)
    assert classify_item(item, [rules, llm], ctx).action == Action.MOVE
    assert llm.calls == 0  # emin olunca pahalı katman çağrılmaz

    item2 = _item(write(settings.watch_dir / "y.txt", "hello"))
    item2.flags.add(FLAG_SENSITIVE)
    weak = Fake("rules", [])
    classify_item(item2, [weak, llm], ctx)
    assert llm.calls == 0  # hassas dosya LLM'e gitmez


def test_classifier_exception_does_not_crash(settings, ctx):
    class Boom(Fake):
        def classify(self, item, ctx):
            raise RuntimeError("kaboom")

    item = _item(write(settings.watch_dir / "x.txt", "hello"))
    d = classify_item(item, [Boom("rules", [])], ctx)
    assert d.action == Action.SKIP and "kaboom" in d.note



def test_low_confidence_new_folder_is_suggested_not_reviewed(settings, ctx):
    from organizer.core.models import Action, Candidate, FileItem, ItemKind
    from organizer.core.pipeline import decide

    home = settings.watch_dir.parent
    it = FileItem(path=settings.watch_dir / "a.pdf", kind=ItemKind.FILE,
                  members=[settings.watch_dir / "a.pdf"], size=1, mtime=0.0, extension="pdf",
                  stem="a")
    new = Candidate(home / "Documents/Okul/Yeni Ders", 0.4, "llm", "llm", new_folder=True)
    d = decide(it, [new], ctx)
    assert d.action == Action.SUGGEST and d.target == new.target
    old = Candidate(home / "Documents/Belgeler", 0.4, "llm", "llm")
    assert decide(it, [old], ctx).action == Action.REVIEW
