"""Kural katmanı (classifiers/rules.py) testleri.

Tüm hedefler sahte ev dizini (tmp_path) altındadır: HOME ortam değişkeni tmp_path'e
çevrilir, böylece rules.yaml'daki "~/..." yolları gerçek ev dizinine hiç dokunmaz.
"""

from __future__ import annotations

import copy
import zipfile
from pathlib import Path

import pytest
import yaml

from organizer.classifiers.base import Context
from organizer.classifiers.rules import CLASSIFIER, RulesClassifier, clean_project_name, valid_tc_kimlik
from organizer.core.config import Settings, Target
from organizer.core.extract import extract, split_extension
from organizer.core.models import (
    FLAG_DUPLICATE,
    FLAG_SENSITIVE,
    Action,
    Candidate,
    DirKind,
    Extracted,
    FileItem,
    ItemKind,
)
from organizer.core.pipeline import classify_item

from .conftest import write

REPO_RULES = Path(__file__).resolve().parents[1] / "config" / "rules.yaml"

# config/settings.yaml'daki hedeflerle aynı tutulur
TARGETS = [
    ("Documents/Okul/2_1", True),
    ("Documents/Kisisel", False),
    ("Documents/Is_Basvurulari", True),
    ("Documents/Referans/Makaleler", True),
    ("Documents/Notlar", False),
    ("Projeler", True),
    ("Projeler/YODA", True),
    ("Projeler/YODA/docs", True),
    ("Projeler/hediye/ahsenn/ikibuddy/desk-buddy", True),
    ("Projeler/hediye/ahsenn/ikibuddy/desk-buddy/hardware", True),
    ("Pictures/Screenshots", False),
    ("Pictures/Telefon", True),
    ("Pictures/WhatsApp", True),
    ("Pictures/Webcam", False),
    ("Videos/Kayitlar", False),
    ("Videos/Webcam", False),
    ("Apps", True),
    (".local/share/fonts", False),
]


def make_tc(prefix: str = "123456789") -> str:
    """Geçerli kontrol haneli bir TC kimlik no üretir (gerçek kişiye ait değil)."""
    d = [int(c) for c in prefix]
    d10 = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    d11 = (sum(d) + d10) % 10
    return prefix + str(d10) + str(d11)


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "Downloads").mkdir()
    return tmp_path


@pytest.fixture
def rules_raw() -> dict:
    return yaml.safe_load(REPO_RULES.read_text(encoding="utf-8"))


def make_settings(home: Path, rules: dict, targets=TARGETS) -> Settings:
    return Settings(
        watch_dir=home / "Downloads",
        review_dir=home / "Downloads" / "_İncele",
        journal_path=home / "journal.sqlite3",
        targets=[Target(home / p, Path(p).name, children_are_targets=c) for p, c in targets],
        classifiers=["rules"],
        rules=rules,
    )


@pytest.fixture
def rs(fake_home: Path, rules_raw: dict) -> Settings:
    return make_settings(fake_home, rules_raw)


@pytest.fixture
def clf(rs: Settings) -> RulesClassifier:
    return CLASSIFIER(rs)


@pytest.fixture
def rctx(rs: Settings) -> Context:
    return Context(settings=rs)


def item(name: str, *, text: str = "", title: str | None = None, members=(), exif=None,
         kind: ItemKind = ItemKind.FILE, dir_kind: DirKind | None = None, home: Path | None = None,
         flags=(), markers=(), mtime: float = 0.0) -> FileItem:
    base = (home or Path("/nonexistent")) / "Downloads"
    if kind == ItemKind.DIRECTORY:
        stem, ext = name, ""
    else:
        stem, ext = split_extension(name)
    it = FileItem(path=base / name, kind=kind, members=[base / name], size=1, mtime=mtime,
                  extension=ext, stem=stem, dir_kind=dir_kind, flags=set(flags),
                  dir_markers=list(markers))
    it.extracted = Extracted(text=text, title=title, archive_members=list(members),
                             exif=dict(exif or {}), word_count=len(text.split()))
    return it


def best(clf: RulesClassifier, it: FileItem, ctx: Context) -> Candidate | None:
    cands = clf.classify(it, ctx)
    for c in cands:
        assert ctx.is_allowed(c.target), c.target
        assert c.source == "rules"
    return cands[0] if cands else None


# --- yardımcılar ------------------------------------------------------------

def test_valid_tc_kimlik():
    tc = make_tc()
    assert valid_tc_kimlik(tc)
    assert not valid_tc_kimlik("0" + tc[1:])           # ilk hane 0 olamaz
    assert not valid_tc_kimlik(tc[:-1] + str((int(tc[-1]) + 1) % 10))
    assert not valid_tc_kimlik(tc[:9] + str((int(tc[9]) + 1) % 10) + tc[10])
    assert not valid_tc_kimlik("24011115")
    assert not valid_tc_kimlik(tc + "1")


def test_clean_project_name():
    assert clean_project_name("YODA-Otonom-Path-Planning-real-vehicle_v1.0.0") == \
        "YODA-Otonom-Path-Planning-real-vehicle"
    assert clean_project_name("repo-main") == "repo"
    assert clean_project_name("proje (1)") == "proje"
    assert clean_project_name("engel_yoda-gun4") == "engel_yoda-gun4"


def test_repo_rules_yaml_loads_without_warnings(clf):
    assert clf.name == "rules" and clf.accepts_sensitive is True
    assert clf.warnings == []
    assert {c.code for c in clf.courses} >= {"ENF1180", "BLM2611", "BLM2011", "CENG222", "NYP", "OPT", "DIF",
                                             "BLM2642", "AYRIK"}


# --- dersler ----------------------------------------------------------------

@pytest.mark.parametrize("name, folder", [
    ("ceng222_week1.pdf", "BLM2011 İstatistik ve Olasılık"),
    ("BLM2611_Hafta03_Boole_Cebri_ve_Lojik_Kapilar.pptx", "BLM2611 Lojik Devreler"),
    ("ENF1180_Questions (1).pdf", "ENF1180 Programming Languages"),
    ("nyp07.zip", "NYP Nesneye Yönelik Programlama"),
    ("BLM2011_konu_başlıkları.docx", "BLM2011 İstatistik ve Olasılık"),
    ("CENG 222 hw.pdf", "BLM2011 İstatistik ve Olasılık"),
    ("BLM2642_odev1.pdf", "BLM2642 Diferansiyel Denklemler"),
])
def test_course_code_in_name(clf, rctx, fake_home, name, folder):
    c = best(clf, item(name), rctx)
    assert c is not None
    assert c.target == fake_home / "Documents/Okul/2_1" / folder
    assert c.confidence >= 0.95
    assert c.reason.startswith("ad: ders kodu")
    assert c.new_folder is True


def test_course_code_in_text_uuid_pdf(clf, rctx, fake_home):
    text = ("1 ENF1180 Programming Languages | Dr. X FUNCTIONS I ENF1180 Programming Languages "
            "2 ENF1180 Programming Languages | Previous week's main points")
    c = best(clf, item("0e5a0cca-e40f-4ad4-b66d-5e257b682e3e.pdf", text=text,
                       title="PowerPoint Presentation"), rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/ENF1180 Programming Languages"
    assert 0.85 <= c.confidence < 0.95
    assert "içerik: ders kodu ENF1180 (3 kez)" in c.reason


def test_most_frequent_code_wins(clf, rctx, fake_home):
    text = "ENF1180 ENF1180 ENF1180 ENF1180 bkz. BLM2611"
    cands = clf.classify(item("notlar.pdf", text=text), rctx)
    assert cands[0].target.name.startswith("ENF1180")
    assert cands[0].confidence >= 0.85


def test_ambiguous_codes_are_suggestions(clf, rctx):
    cands = clf.classify(item("transkript.pdf", text="ENF1180 BLM2611 CENG222 BLM2011"), rctx)
    assert cands and all(c.confidence < 0.85 for c in cands)


def test_course_code_in_archive_members(clf, rctx, fake_home):
    z = fake_home / "Downloads" / "odev.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("nyp-07a/Child.java", "class Child {}")
        zf.writestr("nyp-07a/Clothing.java", "class Clothing {}")
    it = FileItem(path=z, kind=ItemKind.FILE, members=[z], size=z.stat().st_size,
                  mtime=0, extension="zip", stem="odev")
    extract(it, rctx.settings.extract)
    c = best(clf, it, rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/NYP Nesneye Yönelik Programlama"
    assert c.confidence == pytest.approx(0.9)
    assert c.reason.startswith("arşiv: ders kodu NYP")


def test_turkish_course_name_and_alias_fold(clf, rctx, fake_home):
    opt = fake_home / "Documents/Okul/2_1/BLM2642 Diferansiyel Denklemler"  # OPT, BLM2642'nin bölümü
    c = best(clf, item("OPTİMİZASYON TEKNİKLERİ 05.05.2022.pdf"), rctx)
    assert c.target == opt and c.confidence >= 0.85

    c = best(clf, item("OPTİMİZASYON notları.pdf"), rctx)       # sadece eşanlamlı
    assert c.target == opt and 0.7 <= c.confidence <= 0.8

    c = best(clf, item("ders.pdf", text="DİFERANSİYEL DENKLEMLERE GİRİŞ, Laplace dönüşümü"), rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/BLM2642 Diferansiyel Denklemler"
    assert 0.5 <= c.confidence < 0.85


def test_alias_in_name_karnaugh(clf, rctx, fake_home):
    c = best(clf, item("karnaugh_haritalari.pdf"), rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/BLM2611 Lojik Devreler"
    assert 0.7 <= c.confidence <= 0.8


@pytest.mark.parametrize("name, text", [
    ("24011115.pdf", "24011115 Salih"),                # öğrenci numarası ders kodu değil
    ("24011115_rapor.pdf", ""),
    ("ENF11800.pdf", ""),                              # kodun sonunda fazladan rakam
    ("XENF1180.pdf", ""),                              # kelime sınırı yok
    ("adopt_policy.pdf", "you can opt out at any time; the dif file"),  # küçük harf opt/dif
    ("anyp.pdf", ""),
    ("rapor.pdf", "boolean flags and an episode of the show"),  # 'boole', 'ode' kelime değil
])
def test_no_false_positive_course(clf, rctx, name, text):
    assert not [c for c in clf.classify(item(name, text=text), rctx) if "Okul" in str(c.target)]


def test_letters_only_code_uppercase_in_text(clf, rctx, fake_home):
    c = best(clf, item("hafta7.pdf", text="NYP Hafta 7: Kalıtım"), rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/NYP Nesneye Yönelik Programlama"


def test_existing_course_folder_is_reused(clf, rctx, fake_home):
    existing = fake_home / "Documents/Okul/2_1/enf1180 - Prog"
    existing.mkdir(parents=True)
    c = best(clf, item("ENF1180_hw.pdf"), rctx)
    assert c.target == existing and c.new_folder is False


# --- uzantı ve ad kalıpları -------------------------------------------------

def test_extensions(clf, rctx, fake_home):
    c = best(clf, item("BambuStudio_ubu24-v02.09.01.70-20261103183404.AppImage"), rctx)
    assert c.target == fake_home / "Apps" and c.confidence == pytest.approx(0.95)
    c = best(clf, item("zoom_amd64.deb"), rctx)
    assert c.target == fake_home / "Apps/kurulum" and c.confidence == pytest.approx(0.95)
    c = best(clf, item("Roboto-Bold.ttf"), rctx)
    assert c.target == fake_home / ".local/share/fonts"


def test_whatsapp_pattern_year(clf, rctx, fake_home):
    for name in ("WhatsApp Image 2026-11-15 at 14.18.06.jpeg",
                 "WhatsApp Image 2026-11-16 at 20.45.50 (1).jpeg",
                 "WhatsApp Video 2025-01-02 at 10.00.00.mp4"):
        c = best(clf, item(name), rctx)
        assert c.target == fake_home / "Pictures/WhatsApp" / name.split()[2][:4]
        assert c.confidence >= 0.85
    c = best(clf, item("WhatsApp Unknown 2026-11-12 at 02.34.51.zip"), rctx)
    assert c.target == fake_home / "Pictures/WhatsApp/2026" and c.confidence < 0.85


def test_phone_camera_exif_boost(clf, rctx, fake_home):
    plain = best(clf, item("20261022_173159.jpg"), rctx)
    boosted = best(clf, item("20261022_173159.jpg", exif={"Make": "samsung", "Model": "Galaxy S25"}), rctx)
    assert plain.target == boosted.target == fake_home / "Pictures/Telefon/2026"
    assert plain.confidence < 0.85 <= boosted.confidence
    assert "EXIF" in boosted.reason
    assert best(clf, item("20261399_173159.jpg"), rctx) is None   # geçersiz ay
    assert best(clf, item("20261022_173159.pdf"), rctx) is None   # görsel değil


def test_screenshot_patterns(clf, rctx, fake_home):
    for name in ("Screenshot from 2026-12-01 10-00-00.png", "Ekran görüntüsü 2026-12-01 10-00-00.png",
                 "EKRAN GÖRÜNTÜSÜ 1.png"):
        c = best(clf, item(name), rctx)
        assert c.target == fake_home / "Pictures/Screenshots" and c.confidence >= 0.85


# --- anahtar kelimeler -------------------------------------------------------

def test_job_posting_keywords(clf, rctx, fake_home):
    wat = fake_home / "Documents/Is_Basvurulari/WorkAndTravel_2027"
    weak = best(clf, item("Gift Shop - Retail Associate.pdf"), rctx)
    assert weak.target == wat and 0.5 <= weak.confidence < 0.85
    strong = best(clf, item(
        "Alaska Collection Kenai Fjords Gift Shop - Retail Associate (Guest Service Agent) - 2027 Summer.pdf",
        text="WORK & TRAVEL USA ... HOST INFORMATION Company Description", title="CIEE | Beacon"), rctx)
    assert strong.target == wat and strong.confidence >= 0.85
    assert "\\b" not in strong.reason   # regex kalıbı değil eşleşen metin gösterilir
    # W&T dışı genel başvuru belgesi kökte kalır
    c = best(clf, item("ozgecmis_2026.pdf", text="Özgeçmiş ... cover letter"), rctx)
    assert c.target == fake_home / "Documents/Is_Basvurulari"


def test_team_competition_keywords(clf, rctx, fake_home):
    docs = fake_home / "Projeler/YODA/docs"
    c = best(clf, item("2026_SAVASAN_İHA_YARISMA_SARTNAMESİ_TR_v1.4_Q373N.pdf"), rctx)
    assert c.target == docs / "sartnameler" and c.confidence >= 0.85
    # şartname sadece içerikte: rapor şartnameye atıf yapabilir, genel docs kazanır
    c = best(clf, item("takim_notu.pdf", text="YODA takımı TEKNOFEST şartnameye göre iha"), rctx)
    assert c.target == docs
    c = best(clf, item("YODA_on_tasarim_raporu.pdf"), rctx)
    assert c.target == docs / "raporlar" and c.confidence >= 0.85
    # YODA bağlamı olmadan şartname/rapor kategorileri denenmez
    assert best(clf, item("bina_ihale_sartnamesi.pdf"), rctx) is None
    c = best(clf, item("YODA_PARSEC_Sunum_Duzenlenebilir.pptx"), rctx)
    assert c.target == docs
    c = best(clf, item("yoda-sweat-tasarim.jpeg"), rctx)
    assert c.target == fake_home / "Projeler/YODA/medya" and c.confidence >= 0.85
    # 'iha' kelime sınırı: 'ihale' eşleşmez
    assert best(clf, item("ihale_dokumani.pdf"), rctx) is None


# --- hassas veri -------------------------------------------------------------

def test_tc_in_filename_sets_sensitive(clf, rctx, fake_home):
    tc = make_tc()
    it = item(f"{tc}_Ogrenci.pdf")
    c = best(clf, it, rctx)
    assert FLAG_SENSITIVE in it.flags
    assert c.target == fake_home / "Documents/Kisisel" and c.confidence >= 0.85
    assert "TC kimlik no tespit edildi" in c.reason
    assert tc not in c.reason


def test_student_certificate_text(clf, rctx, fake_home):
    tc = make_tc("234567891")
    it = item("belge.pdf", text=f"T.C. YÜKSEKÖĞRETİM KURULU ÖĞRENCİ BELGESİ T.C. Kimlik No : {tc}")
    cands = clf.classify(it, rctx)
    assert FLAG_SENSITIVE in it.flags
    assert cands[0].target == fake_home / "Documents/Kisisel" and cands[0].confidence >= 0.85
    assert all(tc not in c.reason for c in cands)


def test_phrase_only_sensitive(clf, rctx):
    it = item("belge.pdf", text="T.C. ... ÖĞRENCİ BELGESİ ... Adı Soyadı")
    clf.classify(it, rctx)
    assert FLAG_SENSITIVE in it.flags


def test_invalid_tc_not_sensitive(clf, rctx):
    tc = make_tc()
    bad = tc[:-1] + str((int(tc[-1]) + 1) % 10)
    it = item(f"{bad}.pdf", text=f"Sipariş no {bad}")
    clf.classify(it, rctx)
    assert FLAG_SENSITIVE not in it.flags


def test_tc_in_text_without_context_is_weak(clf, rctx):
    tc = make_tc("345678912")
    it = item("tablo.pdf", text=f"ölçüm {tc} değer")
    c = clf.classify(it, rctx)[0]
    assert FLAG_SENSITIVE in it.flags
    assert c.confidence < 0.85 and tc not in c.reason


def test_sensitive_blocks_non_accepting_classifiers(rs, fake_home):
    tc = make_tc()
    p = write(fake_home / "Downloads" / f"{tc}_belge.txt", "ÖĞRENCİ BELGESİ")
    it = FileItem(path=p, kind=ItemKind.FILE, members=[p], size=p.stat().st_size, mtime=0,
                  extension="txt", stem=p.stem)
    called = []

    class Spy:
        name = "llm"
        accepts_sensitive = False

        def classify(self, item, ctx):
            called.append(item)
            return []

    ctx = Context(settings=rs)
    # rules eşik altında kalsa bile sonraki katman hassas öğeyi görmemeli
    rs.rules["sensitive"]["confidence"] = 0.6
    d = classify_item(it, [CLASSIFIER(rs), Spy()], ctx)
    assert FLAG_SENSITIVE in it.flags and called == []
    assert d.target == fake_home / "Documents/Kisisel"


# --- klasörler ---------------------------------------------------------------

def test_directories(clf, rctx, fake_home):
    c = best(clf, item("Bebas-Neue", kind=ItemKind.DIRECTORY, dir_kind=DirKind.FONT), rctx)
    assert c.target == fake_home / ".local/share/fonts" and c.confidence >= 0.85

    c = best(clf, item("my-robot_v1.2.0", kind=ItemKind.DIRECTORY, dir_kind=DirKind.PROJECT), rctx)
    assert c.target == fake_home / "Projeler/kisisel" and c.confidence == pytest.approx(0.6)
    assert "my-robot" in c.reason

    for kind in (DirKind.SDK, DirKind.VENV, DirKind.MEDIA, DirKind.GENERIC):
        assert best(clf, item("zed_ayiklanan", kind=ItemKind.DIRECTORY, dir_kind=kind), rctx) is None

    c = best(clf, item("lojik odev 1", kind=ItemKind.DIRECTORY, dir_kind=DirKind.MEDIA), rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/BLM2611 Lojik Devreler"

    for name in ("parsec_py-sensor_fuzyonu", "YODA-Otonom-Path-Planning-real-vehicle_v1.0.0",
                 "engel_yoda-gun4"):
        c = best(clf, item(name, kind=ItemKind.DIRECTORY, dir_kind=DirKind.PROJECT), rctx)
        assert c.target == fake_home / "Projeler/YODA/repos", name


def test_directory_routes(clf, rctx, fake_home):
    def d(name, kind=DirKind.PROJECT, markers=()):
        return best(clf, item(name, kind=ItemKind.DIRECTORY, dir_kind=kind, markers=markers), rctx)

    assert d("araba_ws").target == fake_home / "Projeler/YODA/ws"
    assert d("WhiteSur-icon-theme").target == fake_home / "Apps/tema-kaynak"
    assert d("agata-gtk-theme").target == fake_home / "Apps/tema-kaynak"
    c = d("benim_temam", kind=DirKind.GENERIC, markers=["index.theme"])
    assert c.target == fake_home / "Apps/tema-kaynak" and "index.theme" in c.reason
    assert d("sensor_kart", markers=["platformio.ini"]).target == fake_home / "Projeler/donanim"
    assert d("wsl-notes", kind=DirKind.GENERIC) is None


@pytest.mark.parametrize("name, target", [
    ("2026-12-02-193958.jpg", "Pictures/Webcam"),
    ("2026-12-02-193958.webm", "Videos/Webcam"),
    ("Screencast from 2026-12-01 10-00-00.webm", "Videos/Kayitlar"),
    ("Screenshot from 2026-12-01 10-00-00.png", "Pictures/Screenshots"),
    ("ros2 launch kiss icp odometry.txt", "Documents/Notlar"),
    ("2d lidar ros2 launch rplidar.txt", "Documents/Notlar"),
    ("gps.txt", "Documents/Notlar"),
    ("engel_algılama.txt", "Documents/Notlar"),
    ("install_geographiclib_datasets.sh", "Projeler/YODA/scripts"),
    ("zoom_amd64.deb", "Apps/kurulum"),
    ("ZED_SDK_Ubuntu.run", "Apps/kurulum"),
    ("stm32cubeide_2.2.0-Lin-x86_64.sh.zip", "Apps/kurulum"),
    ("WhiteSur-gtk-theme-master.zip", "Apps/tema-kaynak"),
    ("BambuStudio_ubu24-v02.09.01.70.AppImage", "Apps"),
])
def test_new_layout_file_rules(clf, rctx, fake_home, name, target):
    c = best(clf, item(name), rctx)
    assert c is not None and c.target == fake_home / target, (name, c)
    assert c.confidence >= 0.85


def test_weak_extension_fallbacks(clf, rctx, fake_home):
    c = best(clf, item("liste.txt"), rctx)
    assert c.target == fake_home / "Documents/Notlar" and 0.5 <= c.confidence < 0.85
    c = best(clf, item("klip.mp4"), rctx)
    assert c.target == fake_home / "Videos/Kayitlar" and 0.5 <= c.confidence < 0.85
    # ders kodu düz metin uzantısını ezer
    c = best(clf, item("BLM2611_notlar.txt"), rctx)
    assert c.target.name == "BLM2611 Lojik Devreler"


def test_paper_goes_to_year_folder(clf, rctx, fake_home):
    import time as _time
    mtime = _time.mktime((2025, 6, 1, 12, 0, 0, 0, 0, -1))
    text = ("Journal of Field Robotics. Abstract — We present ... Index Terms — lidar, SLAM. "
            "I. INTRODUCTION ... doi:10.1002/rob.12345")
    c = best(clf, item("e418a5bc.pdf", text=text, mtime=mtime), rctx)
    assert c.target == fake_home / "Documents/Referans/Makaleler/2025" and c.confidence >= 0.85
    # yayın izi yoksa (öğrenci raporu) makale sayılmaz
    assert best(clf, item("rapor.pdf", text="Abstract Introduction Conclusion"), rctx) is None
    # pdf dışı belge makale kategorisine girmez
    assert best(clf, item("x.docx", text=text), rctx) is None


def test_ayrik_course(clf, rctx, fake_home):
    folder = fake_home / "Documents/Okul/2_1/Ayrik Matematik"
    folder.mkdir(parents=True)
    c = best(clf, item("ayrik_odev3.pdf"), rctx)
    assert c.target == folder and c.confidence >= 0.85
    c = best(clf, item("hw.pdf", text="Discrete Mathematics graph theory"), rctx)
    assert c.target == folder


def test_keyword_config_validation(fake_home, rules_raw):
    for bad in ({"only": "both"}, {"target": "~/Documents/{month}"},
                {"only": "dirs", "extensions": ["pdf"]}):
        raw = copy.deepcopy(rules_raw)
        raw["keywords"]["tez"].update(bad)
        with pytest.raises(ValueError):
            RulesClassifier(make_settings(fake_home, raw))
    raw = copy.deepcopy(rules_raw)
    raw["directories"]["routes"].append({"name": "x", "target": "~/Apps"})
    with pytest.raises(ValueError):
        RulesClassifier(make_settings(fake_home, raw))


# --- duplikat, hata toleransı, doğrulama -------------------------------------

def test_duplicate_reason(clf, rctx):
    it = item("ceng222_week1 (1).pdf", flags={FLAG_DUPLICATE})
    it.duplicate_of = Path("/x/ceng222_week1.pdf")
    c = best(clf, it, rctx)
    assert c.target.name == "BLM2011 İstatistik ve Olasılık" and "duplikat" in c.reason


def test_classify_never_raises(clf, rctx, monkeypatch):
    it = item("ceng222.pdf")
    it.extracted = None
    assert best(clf, it, rctx).target.name.startswith("BLM2011")   # extracted yoksa sadece ad
    monkeypatch.setattr(clf, "_courses", lambda *a: 1 / 0)
    assert clf.classify(item("ceng222.pdf"), rctx) == []


def test_disallowed_targets_are_dropped(fake_home, rules_raw):
    s = make_settings(fake_home, rules_raw, targets=[("Documents/Okul/2_1", True)])
    clf = CLASSIFIER(s)
    assert any("Apps" in w for w in clf.warnings)
    ctx = Context(settings=s)
    assert clf.classify(item("x.AppImage"), ctx) == []
    assert clf.classify(item("ceng222_week1.pdf"), ctx)[0].target.name.startswith("BLM2011")


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r.update(bogus=1), "bilinmeyen"),
    (lambda r: r["courses"].update({"EN-F": {"name": "x"}}), "ders kodu"),
    (lambda r: r["courses"]["ENF1180"].update(aliases="lojik"), "liste"),
    (lambda r: r["patterns"].append({"match": "(", "target": "~/Apps"}), "regex"),
    (lambda r: r["patterns"].append({"match": "^x", "target": "~/Pictures/{yil}"}), "grup"),
    (lambda r: r["patterns"][0].update(confidence=1.5), "0..1"),
    (lambda r: r["keywords"]["yoda"].update(terms=[]), "en az bir"),
    (lambda r: r["keywords"]["yoda"]["terms"].append("re:["), "regex"),
    (lambda r: r["scores"].update(code_in_name="yüksek"), "0..1"),
    (lambda r: r["sensitive"].pop("target"), "target"),
    (lambda r: r.update(extensions=["appimage"]), "sözlüğü"),
])
def test_malformed_rules_raise_value_error(fake_home, rules_raw, mutate, msg):
    raw = copy.deepcopy(rules_raw)
    mutate(raw)
    with pytest.raises(ValueError, match=msg):
        CLASSIFIER(make_settings(fake_home, raw))


def test_empty_rules_is_valid(fake_home, rctx):
    clf = CLASSIFIER(make_settings(fake_home, {}))
    assert clf.classify(item("ceng222.pdf"), rctx) == []


def test_pipeline_end_to_end(rs, fake_home):
    dl = fake_home / "Downloads"
    write(dl / "BLM2611_Hafta01.txt", "Lojik devreler")
    write(dl / "WhatsApp Image 2026-11-15 at 14.18.06.txt", "x")
    from organizer.core.grouping import scan
    ctx = Context(settings=rs)
    clfs = [CLASSIFIER(rs)]
    decisions = {it.name: classify_item(it, clfs, ctx) for it in scan(dl, rs).items}
    d = decisions["BLM2611_Hafta01.txt"]
    assert d.action == Action.MOVE
    assert d.target == fake_home / "Documents/Okul/2_1/BLM2611 Lojik Devreler"


def test_folder_of_validation(fake_home, rules_raw):
    import copy
    for bad, msg in (({"X1": {"folder_of": "X1"}}, "kendi"),
                     ({"X1": {"folder_of": "YOK9"}}, "tanımsız"),
                     ({"A1": {"folder_of": "B1"}, "B1": {"folder_of": "C1"}, "C1": {}}, "zincir")):
        raw = copy.deepcopy(rules_raw)
        raw["courses"] = bad
        with pytest.raises(ValueError, match=msg):
            CLASSIFIER(make_settings(fake_home, raw))


def test_folder_of_reuses_existing_primary_folder(clf, rctx, fake_home):
    existing = fake_home / "Documents/Okul/2_1/BLM2011 İstatistik"
    existing.mkdir(parents=True)
    assert best(clf, item("ceng222_week3.pdf"), rctx).target == existing


@pytest.mark.parametrize("name, sub", [
    ("desk_buddy_devre_semasi.pdf", "hardware/schematic"),
    ("Desk Buddy Kablolama.html", "hardware/schematic"),
    ("desk-buddy-kutu.3mf", "hardware/enclosure"),
    ("desk buddy kullanim notlari.pdf", "docs"),
])
def test_desk_buddy_subfolders(clf, rctx, fake_home, name, sub):
    c = best(clf, item(name), rctx)
    assert c.target == fake_home / "Projeler/hediye/ahsenn/ikibuddy/desk-buddy" / sub, name


def test_course_with_explicit_folder(clf, rctx, fake_home):
    c = best(clf, item("takım kurma ve geliştirme 6_7.pdf", title="Örgütlerde Grup Kavramı"), rctx)
    assert c.target == fake_home / "Documents/Okul/2_1/Takim Kurma ve Gelistirme"
    assert c.confidence >= 0.85 and c.new_folder
    # klasör zaten varsa (farklı büyük/küçük harf) o kullanılır
    existing = fake_home / "Documents/Okul/2_1/takim kurma ve gelistirme"
    existing.mkdir(parents=True)
    c = best(clf, item("hafta8.pdf", title="TAKIM KURMA VE GELİŞTİRME"), rctx)
    assert c.target == existing


def test_course_folder_validation(fake_home, rules_raw):
    for bad in ({"folder": "a/b"}, {"folder": ".gizli"}, {"folder": "X", "folder_of": "BLM2011"}):
        raw = copy.deepcopy(rules_raw)
        raw["courses"]["TKG"].update(bad)
        with pytest.raises(ValueError):
            RulesClassifier(make_settings(fake_home, raw))
