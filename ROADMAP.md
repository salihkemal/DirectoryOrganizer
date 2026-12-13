# directoryOrganizer — Yol Haritası

Amaç: `~/Downloads` klasörüne inen dosyaları önce ismine, isim yetmezse içeriğine
göre sınıflandırıp doğru klasöre taşımak. Her şey local çalışır. Hiçbir dosya
içeriği dışarı gönderilmez.

## Ortam (2026-12-12 itibarıyla)

- Ubuntu 24.04, kernel 7.0.0-44, GNOME on X11
- i7-12700H, 31 GB RAM, RTX 4060 Mobile 8 GB (sürücü 595.112.07, CUDA 13.2, RTD3 açık)
- Python 3.12.3, Ollama kurulu ve çalışıyor (henüz model yok)
- Eksik araçlar: `tesseract`, `exiftool`, `getfattr`, `uv`/`pipx`

## Mimari

Sınıflandırma katmanlıdır. Her katman ucuzdan pahalıya doğru çalışır ve
yeterince emin bir karar çıkarsa sonraki katmana geçilmez.

```
watcher ──► stabil mi? ──► FileItem / FileGroup
                              │
                              ▼
                         extract (metin, metadata, zip listesi, EXIF)
                              │
       ┌──────────────────────┼───────────────────────┐
       ▼                      ▼                       ▼
  1. rules (YAML)     2. semantic (embedding+CLIP)   3. llm (Ollama)
       └──────────────► Candidate listesi ◄──────────┘
                              │
                              ▼
                     decide (eşikler, doğrulama)
                              │
          ┌───────────────────┼────────────────────┐
          ▼                   ▼                    ▼
   otomatik taşı         öneri kuyruğu        _İncele / dokunma
   (+ bildirim, undo)    (kullanıcı onayı)
```

### Karar eşikleri (başlangıç değerleri, F3'te ayarlanacak)

| Güven | Davranış |
|---|---|
| ≥ 0.85 | Otomatik taşı, bildirim göster, undo mümkün |
| 0.50–0.85 | Öneri kuyruğuna ekle, kullanıcı onaylar |
| < 0.50 | `~/Downloads/_İncele` klasörüne taşı veya yerinde bırak |

LLM'in kendi bildirdiği güven skoruna güvenilmez. LLM kararı ancak hedef mevcut
klasör listesinde varsa ve semantic katmanla çelişmiyorsa kabul edilir.

### Klasör yapısı

```
directoryOrganizer/
  pyproject.toml
  organizer/
    core/
      models.py       # FileItem, FileGroup, Candidate, Decision (dataclass)
      config.py       # settings.yaml + rules.yaml yükleme ve doğrulama
      extract.py      # pdftotext, docx/pptx metni, zip listesi, EXIF, MIME
      grouping.py     # png+txt çiftleri, html+_files, proje klasörü tespiti
      journal.py      # SQLite: her taşıma, sebep, güven, undo
      mover.py        # güvenli taşıma, isim çakışması, dry-run, undo
      pipeline.py     # katmanları çağırır, decide()
      watcher.py      # watchdog/inotify, indirme bitti mi kontrolü
      textnorm.py     # Türkçe casefold (İ/ı), aksan katlama
    classifiers/
      base.py         # Classifier protokolü
      rules.py        # katman 1
      semantic.py     # katman 2: embedding + CLIP
      llm.py          # katman 3: Ollama
    ui/
      cli.py          # organizer scan/watch/undo/review/eval
      notify.py       # notify-send, eylem butonları
  config/
    settings.yaml     # eşikler, hedef kök klasörler, model adları
    rules.yaml        # kullanıcının düzenlediği kurallar
  tests/
    fixtures/         # sentetik örnek dosyalar
    ground_truth.yaml # gerçek Downloads için beklenen hedefler (eval)
  deploy/
    directory-organizer.service   # systemd --user unit
```

### Ortak arayüz (F0'da sabitlenir, subagent'lar buna uyar)

```python
class Classifier(Protocol):
    name: str
    def classify(self, item: FileItem, ctx: Context) -> list[Candidate]: ...

@dataclass
class Candidate:
    target: Path          # mutlaka ctx.targets içinden bir klasör (veya yeni klasör önerisi)
    confidence: float     # 0..1
    reason: str           # loga ve bildirime yazılır
    source: str           # "rules" | "semantic" | "llm"
    new_folder: bool = False
```

## Fazlar

### F0 — Temel iskelet (ana oturum, sıralı)

Subagent'lar paralel çalışabilsin diye ortak sözleşme önce yazılır.

- [x] `git init`, `pyproject.toml`, venv (`python3 -m venv .venv`)
- [x] `core/models.py`, `classifiers/base.py`: arayüz
- [x] `core/config.py`, örnek `settings.yaml` ve `rules.yaml`
- [x] `core/extract.py`: PDF (pdftotext), docx/pptx (python-docx, python-pptx), zip listesi, EXIF (Pillow), MIME + uzantı birlikte
- [x] `core/textnorm.py`: Türkçe casefold
- [x] `core/grouping.py`: stem grupları, `X.html` + `X_files/`, proje/venv/SDK klasörü tespiti (`pyvenv.cfg`, `CMakeLists.txt`, `.so`, `package.xml`)
- [x] `core/journal.py`, `core/mover.py`: dry-run, çakışmada `(2)` ekleme, undo, symlink takip etmeme
- [x] `ui/cli.py`: `organizer scan --dry-run ~/Downloads`
- [ ] `tests/ground_truth.yaml`: şablon üretildi (`organizer ground-truth`); hedefleri kullanıcı dolduracak

**Bitti sayılır:** `organizer scan --dry-run` mevcut Downloads'ı okuyup her dosya için
"sınıflandırıcı yok" çıktısı veriyor. Klasörler ve gruplar doğru ayrılıyor.
Hiçbir dosyaya dokunulmuyor.

**Durum (2026-12-12):** tamamlandı. 24 test geçiyor. Gerçek Downloads'ta dry-run
79 öğeyi 3.5 sn'de tarıyor; klasör türleri (sdk/project+venv/font/media), html+_files ve
png+txt grupları, duplikat ve `(1)` ekleri doğru tespit ediliyor.

**F1 için sözleşme notları:**
- Modül `organizer/classifiers/<ad>.py`, dışa `CLASSIFIER(settings) -> Classifier` verir.
- `Classifier.name`, `accepts_sensitive`, `classify(item, ctx) -> list[Candidate]`; istisna fırlatmaz.
- Hedef doğrulaması pipeline'da: `ctx.is_allowed(path)`. İzinsiz hedefler reddedilir.
- Kendi ayarları `settings.classifier_settings["<ad>"]`, kurallar `settings.rules`.
- Debug: `organizer extract DOSYA` çıkarılan metni ve metadata'yı JSON olarak gösterir.
- Aynı hedefi öneren katmanların güveni birleşir: `1 - Π(1 - c)`.

### F1 — Katmanlar (paralel, 4 subagent)

Her subagent sadece kendi dosyalarına dokunur. Ortak dosyalarda değişiklik
gerekiyorsa ana oturuma bildirir.

#### A. Kurallar — `classifiers/rules.py`, `config/rules.yaml`, `tests/test_rules.py`
- Uzantı → kategori (`.AppImage`, `.deb` → Uygulamalar; font → Fontlar)
- Ders kodu regex'i (`ENF1180`, `BLM2611`, `ceng222`, `nyp07`) → ders klasörü; metin içinde de aranır
- Eşanlamlı listeleri (`dif` → diferansiyel, differential, ODE)
- WhatsApp / kamera isim kalıpları (`WhatsApp Image …`, `20261022_173159`)
- `(1)` sonek temizleme, aynı hash'li duplikat tespiti
- Hassas veri: TC kimlik no (11 hane + checksum) → `Kişisel/`, LLM'e gönderilmez
- **Bitti:** ground truth'taki isimden çözülebilen dosyaların hepsi doğru, testler geçiyor

#### B. Embedding + CLIP — `classifiers/semantic.py`, `tests/test_semantic.py`
- Metin: `intfloat/multilingual-e5-small` (sentence-transformers)
- Görsel: `open_clip` ViT-B/32, Türkçe + İngilizce etiket prompt'ları
- Hedef klasör indeksi: her klasördeki mevcut dosyaların embedding ortalaması, SQLite'ta önbellek
- Boş klasörler için klasör adı + `rules.yaml` eşanlamlıları ile yedek embedding
- CUDA varsa GPU, yoksa CPU; modeller tembel (lazy) yüklenir
- Taranmış PDF için OCR kancası (`tesseract` kurulursa)
- **Bitti:** UUID isimli ENF1180 PDF'leri ve WhatsApp görselleri makul hedefe gidiyor, CPU'da dosya başına < 1 sn

#### C. Local LLM — `classifiers/llm.py`, `tests/test_llm.py`
- Ollama HTTP istemcisi, model `qwen2.5:3b` (alternatif `gemma3:4b`), `temperature=0`
- Girdi: dosya adı + metin özeti (ilk ~1500 token) + izinli klasör listesi
- Çıktı JSON şemasıyla sınırlı (`format`), hedef listede değilse reddedilir
- `keep_alive` kısa (2 dk), zaman aşımı, Ollama kapalıysa sessizce atla
- Hassas işaretli dosyalar bu katmana hiç gelmez
- **Bitti:** düşük güvenli 10 örnekte JSON her zaman geçerli, listede olmayan hedef hiç kabul edilmiyor

#### D. Arayüz — `ui/notify.py`, `ui/cli.py` (review/undo komutları)
- `notify-send` ile "X → Y taşındı [Geri al] [Aç] [Klasörü göster]"
- `organizer review`: öneri kuyruğunu terminalde tek tek onaylama/düzeltme
- `organizer undo [--last N]`
- Grafik arayüz F4'e ertelenir; ihtiyaç ancak öneri kuyruğu büyürse doğar
- **Bitti:** bildirimden geri alma çalışıyor, review akışında düzeltme journal'a yazılıyor

**F1 durumu (2026-12-12):** dört katman tamamlandı, 192 test geçiyor.
Tüm katmanlarla Downloads dry-run (79 öğe, 45 sn, ~2.9 GB RAM):
TAŞI 47, ÖNER 14, İNCELE 6, DOKUNMA 12. Kaynak: rules 54, semantic 6, llm 6, llm+rules 1.
Hassas öğrenci belgesi Kişisel'e gidiyor ve LLM'e gönderilmiyor.

F1'den kalan açık noktalar:
- Hedef klasörler henüz boş olduğu için semantic indeks sadece profil embedding'leriyle çalışıyor.
  İlk taşımalardan sonra ENF1180 gibi klasörler dolunca "Recap Quiz" PDF'leri de yakalanmalı.
  F3'te iki geçişli değerlendirme yapılmalı.
- LLM'in önerdiği yeni klasör adları dağınık olabiliyor ("Problems on Thévenin, Norton, S…").
  Ders klasörü altında yeni ad önerisi kısıtlanmalı veya sadece mevcut ders kodlarına izin verilmeli.
- HF Hub her model yüklemesinde HEAD isteği atıyor; model önbellekteyse `HF_HUB_OFFLINE=1`.
- Watcher, kullanıcının geri aldığı dosyayı tekrar taşımamalı (journal'daki undone kayıtlarına bak).
- settings.yaml'a eklenecek: `llm.num_ctx`, `llm.max_text_chars`, `llm.prompt_language`,
  `semantic.profiles` (ders ipuçları), `extract.ocr`.

Kullanıcı kararları (2026-12-12):
- BLM2642 diferansiyel dersi iki bölümden oluşur: optimizasyon (OPT) ve diferansiyel denklemler (DIF).
  İkisi de `Okul/BLM2642 Diferansiyel Denklemler` klasörüne gider (`folder_of`).
- CENG222 ve BLM2011 aynı ders: `Okul/BLM2011 İstatistik ve Olasılık`.
- İHA şartnamesi ve YODA dosyaları otomatik `~/Projeler/YODA` klasörüne gider.
- Aday çıkmayan fotoğraflar Downloads'ta kalır (SKIP), `_İncele` klasörüne taşınmaz.
- Kararlardan sonra dry-run: TAŞI 51, ÖNER 11, İNCELE 5, DOKUNMA 12.
- Ev dizini yeni düzene taşındı (2026-12-12). Kurallar ona göre yazıldı (2026-12-13):
  Is_Basvurulari/WorkAndTravel_2027, Referans/Makaleler/<yıl> (DOI/dergi izi şart),
  Notlar (.txt/.md; ROS/GPS adlı olanlar otomatik), YODA/{docs/sartnameler, docs/raporlar,
  medya, repos, ws, scripts}, Projeler/{kisisel (varsayılan proje), donanim, hediye, Tez},
  Pictures/Webcam, Videos/{Kayitlar, Webcam}, Apps/{kurulum, tema-kaynak}, Ayrık Matematik dersi.
  Yeni kural özellikleri: anahtar kelimede `requires_any`, `extensions`, `only`, `{year}`;
  `directories.routes` (ad kalıbı veya işaret dosyası). `~/Arsiv`, `Documents/Belgeler` ve
  `Pictures/Tasarım` hedef değil. Dry-run: TAŞI 52, ÖNER 14, İNCELE 0, DOKUNMA 13.
- Açık sorun: LLM emin olmadığı belgeleri (ders programı, örgütsel davranış notu, Recap Quiz)
  BLM2011'e 0.75 ile öneriyor. Sadece öneri, ama F3 değerlendirmesinde ele alınmalı.

### F2 — Entegrasyon (ana oturum)

- [x] `pipeline.py`: katman sırası, erken çıkış, `decide()` eşikleri (F0'da yazıldı)
- [x] `watcher.py`: `.crdownload`/`.part`/`.tmp` ve yer tutucu hedef adları yok sayılır;
  imza (boyut+mtime, klasörde ağaç boyutu) `stable_seconds + settle_seconds` (5+30 sn)
  değişmezse işlenir. watchdog yerine 5 sn'lik `os.scandir` yoklaması (bağımlılık yok).
  Başlarken var olan öğeler yok sayılır (`--backlog` hariç). İşlenen öğe imzası değişmedikçe
  tekrar sınıflandırılmaz. Geri alınmış taşımanın dosyası tekrar taşınmaz
  (`Journal.was_undone`: mtime < undone_at).
- [x] Her tur ayrı alt süreçte (spawn) sınıflandırılır: boşta ~27 MB RSS, GPU belleği 0
  (ölçüldü; süreç içi bırakmada 2.6 GB kalıyordu). Öğeler seri, tek LLM çağrısı.
- [x] `nice`/`ionice`: unit'te `Nice=10`, `CPUSchedulingPolicy=batch`, `IOSchedulingClass=idle`.
- [x] `deploy/directory-organizer.service` (`systemd --user`, `HF_HUB_OFFLINE=1`,
  `MemoryHigh=4G`). Kurulum unit dosyasının başında yazıyor; henüz etkinleştirilmedi.
- [x] `core/apply.py`: `scan --apply` ve watcher aynı uygulama yolunu kullanır.
- `organizer watch [--dry-run] [--backlog] [--no-notify] [--poll SN]`. 228 test.
- [x] LLM ders klasörü seçimi belgeyle desteklenmeli (kod, ad kelimesi veya rules.yaml
  eşanlamlısı geçmeli). Değilse bir kez takip sorusu: yeni klasör öner veya 0. 3B model
  listede ders yokken var olan ders adını kopyalıyordu (takım kurma → Ayrık Matematik).
- [x] Yeni klasör önerisi (düşük güvenle de) SUGGEST olur ve "Yeni klasör önerisi"
  bildirimi gönderilir: [Oluştur ve taşı] (`organizer review --accept ID`) / [Başka klasör seç].
- [x] Ders tanımında `folder:` (açık klasör adı); TKG Takım Kurma ve Geliştirme eklendi. 250 test.

### F3 — Değerlendirme ve ilk gerçek çalışma

- [ ] `organizer eval`: ground truth'a karşı doğruluk ve katman bazında isabet raporu
- [ ] Eşik ayarı
- [ ] Mevcut Downloads için dry-run raporu → kullanıcı onayı → gerçek taşıma

### F4 — Öğrenme ve opsiyoneller

- [ ] Kullanıcı düzeltmeleri → semantic indekse örnek olarak eklenir, LLM için few-shot
- [ ] Opsiyonel grafik arayüz (GTK4 veya local web sayfası) — review kuyruğu için
- [ ] Tarayıcı kaynak URL'i (`user.xdg.origin.url`) desteği

## Açık kararlar (F0 öncesi kullanıcıdan)

1. **Hedef klasör yapısı.** Şu an ders klasörü yok. `~/Documents` neredeyse boş.
   Öneri:
   - `~/Documents/Okul/<DERS_KODU> <Ders Adı>/`
   - `~/Documents/İş Başvuruları/`
   - `~/Documents/Kişisel/` (öğrenci belgesi, kimlik vb.)
   - `~/Pictures/WhatsApp/<yıl>/`, `~/Pictures/Telefon/<yıl>/`
   - `~/Projeler/<proje>/` (mevcut klasör)
   - `~/Apps/` (AppImage)
   - `~/Arşiv/<yıl>/` (mevcut klasör; eski ve belirsiz dosyalar)
2. **Ders kodu → ders adı eşlemesi:** ENF1180, BLM2611, BLM2011, ceng222, nyp, Optimizasyon, diferansiyel…
3. **Proje klasörleri** (`zed_ayiklanan`, `YODA-…`): otomatik taşınmaz, sadece öneri. Onay?
4. **Sistem paketleri:** `sudo apt install tesseract-ocr tesseract-ocr-tur libimage-exiftool-perl attr`
