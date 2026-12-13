"""semantic sınıflandırıcı testleri.

Çoğu test sahte embedder/CLIP ile çalışır (model indirmez, hızlıdır). Gerçek
modelli testler model önbellekte yoksa atlanır.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")  # semantic ekstraları kurulu değilse atla

from organizer.classifiers import semantic as sem  # noqa: E402
from organizer.classifiers.base import Context  # noqa: E402
from organizer.core.config import Settings, Target  # noqa: E402
from organizer.core.models import (  # noqa: E402
    FLAG_SCANNED,
    Candidate,
    Extracted,
    FileItem,
    ItemKind,
)
from organizer.core.textnorm import fold  # noqa: E402

from .conftest import write  # noqa: E402


# --- sahte bileşenler ---------------------------------------------------------

class FakeEmbedder:
    """Kelime torbası (hash) embedding'i. Ortak kelime oranı kosinüsü belirler."""

    model_id = "fake-bow"
    dim = 512

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def encode(self, texts, kind):
        self.calls.append((kind, len(texts)))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in fold(t).replace(".", " ").replace(",", " ").split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
                out[i, h] += 1
            out[i, 0] += 0.01  # boş metin için sıfır vektör olmasın
            out[i] /= np.linalg.norm(out[i])
        return out


class BrokenEmbedder:
    model_id = "broken"

    def encode(self, texts, kind):
        raise RuntimeError("model yok")


class FakeClip:
    def __init__(self, probs: dict[str, float]):
        self.probs = probs
        self.calls = 0

    def label_probs(self, image_path, labels):
        self.calls += 1
        return {k: self.probs.get(k, 0.0) for k in labels}


def make_settings(home: Path, **semantic) -> Settings:
    for d in ("Downloads", "Documents/Okul", "Documents/Belgeler", "Documents/İş Başvuruları",
              "Pictures/Screenshots", "Pictures/Tasarım"):
        (home / d).mkdir(parents=True, exist_ok=True)
    cfg = {"cache_path": str(home / "cache" / "sem.sqlite3"), "text_exclude": [],
           # sahte BoW skorları sıkışık değil; kalibrasyonu ona göre gevşet
           "temperature": 0.05, "margin_scale": 0.05, "min_similarity": 0.2}
    cfg.update(semantic)
    return Settings(
        watch_dir=home / "Downloads",
        review_dir=home / "Downloads" / "_İncele",
        journal_path=home / "journal.sqlite3",
        targets=[
            Target(home / "Documents/Okul", "Okul", children_are_targets=True,
                   description="Ders başına bir alt klasör"),
            Target(home / "Documents/İş Başvuruları", "İş Başvuruları",
                   description="İş ilanları, başvuru belgeleri"),
            Target(home / "Documents/Belgeler", "Belgeler", description="Genel belgeler"),
            Target(home / "Pictures/Screenshots", "Ekran görüntüleri"),
            Target(home / "Pictures/Tasarım", "Tasarım"),
        ],
        classifiers=["semantic"],
        classifier_settings={"semantic": cfg},
        rules={
            "course_root": str(home / "Documents/Okul"),
            "courses": {
                "ENF1180": {"name": "Programming Languages", "aliases": []},
                "BLM2611": {"name": "Lojik Devreler", "aliases": ["lojik", "boole", "karnaugh"]},
                "CENG222": {"name": "", "aliases": []},
            },
        },
    )


def text_item(path: Path, text: str, title: str | None = None, flags=()) -> FileItem:
    stem, ext = sem.split_extension(path.name)
    it = FileItem(path=path, kind=ItemKind.FILE, members=[path], size=len(text), mtime=0.0,
                  extension=ext, stem=stem, flags=set(flags))
    it.extracted = Extracted(mime="application/pdf", text=text, word_count=len(text.split()),
                             title=title)
    return it


@pytest.fixture
def home(tmp_path):
    return tmp_path


# --- yardımcılar ---------------------------------------------------------------

def test_informative_name():
    assert sem.informative_name("0e5a0cca-e40f-4ad4-b66d-5e257b682e3e") == ""
    assert sem.informative_name("87135") == ""
    assert sem.informative_name("1") == ""
    assert sem.informative_name("New Project") == ""
    assert sem.informative_name("Vize 1 (1)") == "vize 1"
    assert sem.informative_name("ceng222_week1") == "ceng222 week1"


def test_useful_title_drops_generic():
    assert sem.useful_title("PowerPoint Presentation") == ""
    assert sem.useful_title("Microsoft Word - Odev 3.docx") == "Odev 3"
    assert sem.useful_title("Vize 1 ") == "Vize 1"
    assert sem.useful_title(None) == ""


# --- kalibrasyon -----------------------------------------------------------------

def test_calibration_compressed_scores_are_not_confident():
    cal = sem.calibrate([0.86, 0.85, 0.84, 0.83])
    assert cal[0].index == 0
    assert cal[0].confidence < 0.5
    assert len(cal) == 3


def test_calibration_large_margin_is_confident():
    cal = sem.calibrate([0.78, 0.91, 0.79, 0.77])
    assert cal[0].index == 1
    assert cal[0].confidence >= 0.85
    assert abs(cal[0].margin - 0.12) < 1e-9


def test_calibration_monotonic_and_bounded():
    prev = 0.0
    for m in (0.0, 0.01, 0.03, 0.05, 0.07, 0.1, 0.2, 0.5):
        c = sem.calibrate([0.8 + m, 0.8, 0.79], cap=0.95)[0].confidence
        assert prev <= c <= 0.95
        prev = c
    assert sem.calibrate([0.85, 0.85])[0].confidence == 0.0
    # 0.85 sınırı ancak büyük farkta aşılır
    assert sem.calibrate([0.87, 0.80, 0.79])[0].confidence < 0.85


def test_calibration_alternatives_below_top_and_edge_cases():
    cal = sem.calibrate([0.9, 0.86, 0.80])
    assert cal[0].confidence > cal[1].confidence > cal[2].confidence
    assert sem.calibrate([]) == []
    assert len(sem.calibrate([0.9])) == 1


# --- hedefler ve indeks ---------------------------------------------------------

def test_text_targets_from_courses_and_existing(home):
    s = make_settings(home)
    (home / "Documents/Okul/BLM2611 Lojik").mkdir()
    (home / "Documents/Okul/2024").mkdir()   # yıl klasörü profil olmaz
    (home / "Documents/Okul/Robotik").mkdir()
    ctx = Context(settings=s)
    targets = {t.path: t for t in sem.build_text_targets(ctx, s.classifier_settings["semantic"])}
    okul = home / "Documents/Okul"
    assert okul not in targets                         # kök değil, çocukları yarışır
    assert targets[okul / "ENF1180 Programming Languages"].new_folder
    assert "Programming Languages" in targets[okul / "ENF1180 Programming Languages"].profile
    assert okul / "BLM2611 Lojik" in targets          # var olan klasör tercih edilir
    assert "karnaugh" in targets[okul / "BLM2611 Lojik"].profile
    assert okul / "BLM2611 Lojik Devreler" not in targets
    assert okul / "CENG222" in targets
    assert okul / "Robotik" in targets and okul / "2024" not in targets
    assert all(ctx.is_allowed(p) for p in targets)



def test_folder_of_courses_share_one_profile(home):
    s = make_settings(home)
    s.rules["courses"] = {
        "BLM2642": {"name": "Diferansiyel Denklemler", "aliases": []},
        "OPT": {"name": "Optimizasyon Teknikleri", "aliases": ["optimizasyon"],
                "folder_of": "BLM2642"},
        "BLM2011": {"name": "İstatistik ve Olasılık", "aliases": []},
        "CENG222": {"name": "", "aliases": [], "folder_of": "BLM2011"},
    }
    ctx = Context(settings=s)
    targets = {t.path: t for t in sem.build_text_targets(ctx, s.classifier_settings["semantic"])}
    okul = home / "Documents/Okul"
    dif = targets[okul / "BLM2642 Diferansiyel Denklemler"]
    assert "Optimizasyon Teknikleri" in dif.profile and "optimizasyon" in dif.profile
    assert "CENG222" in targets[okul / "BLM2011 İstatistik ve Olasılık"].profile
    assert not any(p.name.startswith(("OPT", "CENG222")) for p in targets)

def test_text_exclude(home):
    s = make_settings(home, text_exclude=[str(home / "Pictures")])
    ctx = Context(settings=s)
    paths = [t.path for t in sem.build_text_targets(ctx, s.classifier_settings["semantic"])]
    assert home / "Pictures/Screenshots" not in paths
    assert home / "Documents/Belgeler" in paths


def test_sample_documents_filters(home):
    root = home / "Documents/Belgeler"
    write(root / "a.pdf", b"%PDF")
    write(root / "notes.md", "x")
    write(root / "img.png", b"x")
    write(root / ".hidden.txt", "x")
    write(root / "sub/b.txt", "x")
    write(root / "sub/deep/c.txt", "x")
    write(root / "sub/deep/deeper/d.txt", "x")          # derinlik 3
    write(root / ".git/e.txt", "x")
    write(root / "build/f.txt", "x")
    write(root / "venv/pyvenv.cfg", "x")
    write(root / "venv/g.txt", "x")
    write(root / "big.txt", "x" * 2000)
    write(root / "empty.txt", "")
    got = sem.sample_documents(root, max_docs=30, max_depth=2, max_bytes=1000, max_walk=1000)
    names = sorted(p.name for p, _ in got)
    assert names == ["a.pdf", "b.txt", "c.txt", "notes.md"]
    assert len(sem.sample_documents(root, max_docs=2, max_depth=2, max_bytes=1000,
                                    max_walk=1000)) == 2


def test_index_centroid_and_cache(home):
    s = make_settings(home)
    folder = home / "Documents/Okul/Robotik"
    write(folder / "ders1.txt", "kinematik jakobiyen manipülatör robot kol eklem açısı")
    write(folder / "ders2.md", "ters kinematik manipülatör robot kol yörünge planlama")
    emb = FakeEmbedder()
    clf = sem.SemanticClassifier(s, embedder=emb)
    idx = clf.index(Context(settings=s))
    rob = next(t for t in idx.targets if t.path == folder)
    assert rob.n_docs == 2 and rob.centroid is not None
    assert idx.stats["docs_new"] == 2

    # yeni örnek (yeni süreç gibi): belgeler önbellekten gelir, yeniden gömülmez
    emb2 = FakeEmbedder()
    clf2 = sem.SemanticClassifier(s, embedder=emb2)
    idx2 = clf2.index(Context(settings=s))
    assert idx2.stats == {**idx2.stats, "docs_new": 0, "docs_cached": 2}
    assert all(kind == "query" for kind, _ in emb2.calls)

    # dosya değişirse (boyut/mtime) yeniden gömülür
    write(folder / "ders1.txt", "tamamen farklı içerik burada artık robot yok kinematik")
    clf3 = sem.SemanticClassifier(s, embedder=FakeEmbedder())
    assert clf3.index(Context(settings=s)).stats["docs_new"] == 1


def test_centroid_beats_profile_for_populated_folder(home):
    s = make_settings(home)
    folder = home / "Documents/Okul/Robotik"
    for i in range(6):
        write(folder / f"n{i}.txt", f"kinematik jakobiyen manipülatör robot kol eklem {i}")
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder())
    ctx = Context(settings=s)
    item = text_item(home / "Downloads/x.pdf", "manipülatör jakobiyen kinematik eklem robot kol")
    cands = clf.classify(item, ctx)
    assert cands and cands[0].target == folder
    assert cands[0].source == "semantic" and not cands[0].new_folder
    assert "içerik benzerliği: Robotik" in cands[0].reason


# --- sınıflandırma ----------------------------------------------------------------

def test_uuid_pdf_goes_to_course_by_content(home):
    s = make_settings(home)
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder())
    ctx = Context(settings=s)
    item = text_item(home / "Downloads/0e5a0cca-e40f-4ad4-b66d-5e257b682e3e.pdf",
                     "ENF1180 Programming Languages functions ENF1180 Programming Languages",
                     title="PowerPoint Presentation")
    cands = clf.classify(item, ctx)
    assert cands, "aday bekleniyordu"
    best = cands[0]
    assert best.target == home / "Documents/Okul/ENF1180 Programming Languages"
    assert best.new_folder
    assert best.reason.startswith("içerik benzerliği: ENF1180 (")
    assert 0 < best.confidence <= 0.95
    assert len(cands) <= 3
    assert all(ctx.is_allowed(c.target) for c in cands)
    assert [c.confidence for c in cands] == sorted((c.confidence for c in cands), reverse=True)


def test_ambiguous_text_returns_nothing(home):
    s = make_settings(home)
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder())
    item = text_item(home / "Downloads/x.pdf", "zzz qqq www yyy")
    assert clf.classify(item, Context(settings=s)) == []


def test_lazy_models_and_name(home):
    s = make_settings(home)
    clf = sem.CLASSIFIER(s)
    assert clf.name == "semantic" and clf.accepts_sensitive is True
    assert clf._embedder is None and clf._image_scorer is None and clf._index is None


def test_never_raises(home):
    s = make_settings(home)
    clf = sem.SemanticClassifier(s, embedder=BrokenEmbedder(), image_scorer=FakeClip({}))
    item = text_item(home / "Downloads/a.pdf", "bir iki üç dört beş altı")
    assert clf.classify(item, Context(settings=s)) == []


def test_strong_prior_skips(home):
    s = make_settings(home)
    emb = FakeEmbedder()
    clf = sem.SemanticClassifier(s, embedder=emb, image_scorer=FakeClip({"fotoğraf": 1.0}))
    ctx = Context(settings=s, prior=[Candidate(home / "Documents/Belgeler", 0.9, "x", "rules")])
    item = text_item(home / "Downloads/a.pdf", "ENF1180 Programming Languages")
    assert clf.classify(item, ctx) == []
    assert emb.calls == []


def test_directories_skipped(home):
    s = make_settings(home)
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder())
    d = home / "Downloads/proj"
    d.mkdir()
    item = FileItem(path=d, kind=ItemKind.DIRECTORY, members=[d], size=0, mtime=0,
                    extension="", stem="proj")
    assert clf.classify(item, Context(settings=s)) == []


# --- görseller ---------------------------------------------------------------------

def image_labels(home: Path):
    return {
        "ekran görüntüsü": {"prompts": ["a screenshot"], "target": str(home / "Pictures/Screenshots"),
                            "action": "target"},
        "tasarım": {"prompts": ["a logo"], "target": str(home / "Pictures/Tasarım"),
                    "action": "target"},
        "kâğıt belge": {"prompts": ["a paper"], "target": str(home / "Documents/Belgeler"),
                        "action": "ocr"},
        "fotoğraf": {"prompts": ["a photo"], "target": None, "action": "none"},
    }


def image_item(home: Path, name="1.jpg") -> FileItem:
    p = write(home / "Downloads" / name, b"x")
    stem, ext = sem.split_extension(name)
    it = FileItem(path=p, kind=ItemKind.FILE, members=[p], size=1, mtime=0, extension=ext,
                  stem=stem)
    it.extracted = Extracted(mime="image/jpeg")
    return it


def test_image_screenshot(home):
    s = make_settings(home, image_labels=image_labels(home))
    clip = FakeClip({"ekran görüntüsü": 0.8, "fotoğraf": 0.2})
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder(), image_scorer=clip)
    cands = clf.classify(image_item(home), Context(settings=s))
    assert len(cands) == 1
    assert cands[0].target == home / "Pictures/Screenshots"
    assert cands[0].reason == "CLIP: ekran görüntüsü (0.80)"
    assert cands[0].confidence == pytest.approx(0.86 * 0.8)


def test_image_plain_photo_and_low_prob_give_nothing(home):
    s = make_settings(home, image_labels=image_labels(home))
    for probs in ({"fotoğraf": 0.9, "tasarım": 0.1},
                  {"tasarım": 0.3, "ekran görüntüsü": 0.3, "fotoğraf": 0.3}):
        clf = sem.SemanticClassifier(s, embedder=FakeEmbedder(), image_scorer=FakeClip(probs))
        assert clf.classify(image_item(home), Context(settings=s)) == []


def test_image_document_ocr_then_text(home):
    s = make_settings(home, image_labels=image_labels(home))
    clip = FakeClip({"kâğıt belge": 0.9})
    ocr = lambda p: "ENF1180 Programming Languages vize soruları programming languages ENF1180"
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder(), image_scorer=clip, ocr_image=ocr)
    cands = clf.classify(image_item(home, "ata.jpeg"), Context(settings=s))
    assert cands[0].target == home / "Documents/Okul/ENF1180 Programming Languages"
    assert cands[0].reason.startswith("CLIP: kâğıt belge (0.90) → OCR; içerik benzerliği: ENF1180")
    assert cands[0].confidence <= 0.80
    fallback = [c for c in cands if c.target == home / "Documents/Belgeler"]
    assert fallback and fallback[0].confidence < cands[0].confidence


def test_image_document_without_text_falls_back(home):
    s = make_settings(home, image_labels=image_labels(home))
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder(),
                                 image_scorer=FakeClip({"kâğıt belge": 0.9}), ocr_image=lambda p: "")
    cands = clf.classify(image_item(home), Context(settings=s))
    assert [c.target for c in cands] == [home / "Documents/Belgeler"]
    assert cands[0].confidence < 0.85


def test_scanned_pdf_without_text_uses_clip_on_page(home):
    s = make_settings(home, image_labels=image_labels(home))
    rendered = []

    def render(pdf, png):
        rendered.append(pdf)
        Path(png).write_bytes(b"x")
        return True

    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder(),
                                 image_scorer=FakeClip({"tasarım": 0.7}), render_pdf_page=render)
    item = text_item(home / "Downloads/odev2.pdf", "", flags={FLAG_SCANNED})
    cands = clf.classify(item, Context(settings=s))
    assert rendered == [item.path]
    assert cands[0].target == home / "Pictures/Tasarım"
    assert cands[0].reason == "CLIP (1. sayfa): tasarım (0.70)"


def test_scanned_pdf_with_unhelpful_ocr_falls_back_to_clip(home):
    s = make_settings(home, image_labels=image_labels(home))
    clip = FakeClip({"ekran görüntüsü": 0.9})
    clf = sem.SemanticClassifier(s, embedder=FakeEmbedder(), image_scorer=clip,
                                 render_pdf_page=lambda pdf, png: Path(png).write_bytes(b"x") > 0)
    item = text_item(home / "Downloads/87135.pdf", "File Edit Draw Scopes zzz qqq www yyy kkk",
                     flags={FLAG_SCANNED})
    cands = clf.classify(item, Context(settings=s))
    assert clip.calls == 1
    assert cands[0].target == home / "Pictures/Screenshots"


# --- gerçek modeller (varsa) --------------------------------------------------------

def _model_cached(repo: str) -> bool:
    if importlib.util.find_spec("sentence_transformers") is None:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(repo, "config.json"), str)
    except Exception:
        return False


E5 = "intfloat/multilingual-e5-small"


@pytest.mark.skipif(not _model_cached(E5), reason="e5 modeli önbellekte yok")
def test_real_e5_course_profile(home):
    s = make_settings(home, device="cpu", temperature=0.02, margin_scale=0.04)
    s.rules["courses"]["OPT"] = {"name": "Optimizasyon Teknikleri",
                                 "aliases": ["optimizasyon", "optimization"]}
    clf = sem.CLASSIFIER(s)
    ctx = Context(settings=s)
    item = text_item(
        home / "Downloads/7a8833f1-060a-4c99-95df-cf06a8ffe61c.pdf",
        "ENF1180 Programming Languages | Dr. Fettah Kiran BASIC PROGRAMMING SKILLS WITH C "
        "Outline Programming Environment Test Drive Our First C programs Anatomy of a C program",
        title="PowerPoint Presentation")
    cands = clf.classify(item, ctx)
    assert cands and cands[0].target.name == "ENF1180 Programming Languages"
    assert cands[0].confidence >= 0.5
