# Argon-Bilig — Yeni Klasör Düzeni, Rapor Uyumlu Çekirdek ve v1/v2 Arayüz Tasarımı

**Tarih:** 2026-12-31
**Durum:** Onay bekliyor
**Kaynak çalışma alanı:** `OLD/` (eski git deposu `OLD/Argon-Bilig/`, web prototipi `OLD/deneme/`)
**Rapor:** `Argon-Bilig_2204-A Proje Raporu.pdf` (bu çalışmada **değiştirilmez**)

## 1. Amaç ve gerekçe

Proje klasör düzeni zamanla dağılmış; rapor, uygulama kodu, eğitim verisi, harici doğrulama
görselleri, eski prototip ve çalışma notları farklı yerlerde karışmış durumda. Amaç:

1. Projeyi yarışma raporunun anlattığı yapıyla birebir örtüşen, temiz ve tekrar üretilebilir
   bir klasör düzenine taşımak.
2. `OLD/deneme/index.html`'deki güncel çıkarım mantığı düzeltmelerini Streamlit uygulamasına
   taşımak (rapor bu düzeltilmiş/deliksiz maske mantığını anlatıyor).
3. Arayüzü iki sürüm olarak sunmak:
   - **v1 (Rapor düzeni):** Mevcut sade Teşhis / Rehber / Ayarlar arayüzü; raporun tarif ettiği
     kullanıcı deneyimi. Varsayılan sürüm.
   - **v2 (Gelişmiş görünüm):** `deneme/index.html`'deki ekran özelliklerinin Streamlit'e
     uyarlanmış hâli (çoklu fotoğraf, sonuç kartı, olasılık çubukları, Boyalı/İzole görünümü,
     hassas lezyon onay kutusu, model durumu).
4. Yerelde sıfırdan yeni bir git geçmişi başlatmak; uzak repoya aktarımı işin en sonunda,
   kullanıcı onayıyla yapmak.

## 2. Hedefler, hedef dışı ve anti-hedefler

### Hedefler
- Kök klasörde rapor eksenli yeni ağaç: `src/`, `models/onnx/`, `training/`, `validation/`,
  `docs/`, `archive/`.
- Yeni git deposu (`main`), eski git geçmişi taşınmadan; `training/data/` ve `archive/` hariç
  her şey izlenir.
- `src/core/pipeline.py` çıkarım mantığı `deneme/index.html` ile aynı sonucu verecek şekilde
  düzeltilir (deliksiz birleşik maske, kesilmeyen görsel lezyon maskesi).
- v1 mevcut sade arayüz olarak korunur; v2 yeni özelliklerle ayrı modül olarak eklenir.
- Yeni/tohumlanmış testler yeşil, uygulama hatasız açılır.
- `docs/rapor/` yarışma PDF'ini ve final şekillerini içerir.

### Hedef dışı
- Yarışma raporunun içeriğini/PDF'ini değiştirmek (rapor sabit; olası küçük sayısal
  düzeltmeler en sonda kullanıcıya liste olarak verilir).
- Eski git geçmişini/uzak repo geçmişini taşımak; uzak repoyu bu aşamada değiştirmek.
- HTML sürümünü ayrı bir web uygulaması olarak ayakta tutmak (referans olarak arşivlenir).
- Yeni özellik bayrağı, yeni model, eğitim, veri toplama, yeni bağımlılık eklemek.
- Streamlit'in mevcut koyu tema stilini baştan tasarlamak.

### Anti-hedefler
- v2 yüzünden v1'in rapor uyumlu sade akışını bozmak.
- 3,5 GB veri/arşivi git'e sokmak ya da `.venv` taşımak.
- Raporun iddia ettiği güvenlik dilini (ilaç/doz yok, kültürel önlem + yönlendirme + uyarı)
  v2'de kaybetmek.

## 3. Kısıtlar

- Python 3.11+, Streamlit, onnxruntime, OpenCV headless mevcut bağımlılıklardan; yeni paket yok.
- `settings.yaml` içindeki `huggingface.local_dir: "../models/onnx"` ve `PYTHONPATH=src`
  sözleşmesi korunur: `src/` ve `models/onnx/` yeri değişmez.
- ONNX dosyaları `models/onnx/` altında izlenir (46 MB + 16 MB, GitHub dosya sınırının altında).
- `training/data/` (~3,5 GB) ve `archive/` git dışında kalır.
- Rapor sabittir; v1 raporun anlattığı arayüzdür. Raporun Tablo 5/Şekil 4 verileri
  `AI_docs/hata_analizi_docx.py` notuna göre deliksiz maske/HTML mantığıyla üretilmiştir;
  bu yüzden çekirdek düzeltmesi tüm sürümlerde ortaktır.
- `.venv` yeni kökte yeniden oluşturulur (eski `.venv` taşınmaz).

## 4. Değerlendirilen yaklaşımlar

### 4.1 Klasör düzeni
- **A — Rapor eksenli tam düzen (seçilen):** `src/`, `models/onnx/`, `training/`, `validation/`,
  `docs/`, `archive/`. Raporun akışıyla birebir; 3,5 GB veri model klasöründen ayrılır.
- **B — Koruyucu düzen:** `models/data/` ve `models/colab/` yerinde kalır; yalnızca
  `validation/`, `docs/`, `archive/` eklenir. Az yol değişikliği ama eğitim/veri ile üretim
  modeli aynı çatıda karışık kalır. Reddedildi.
- **C — Sade yarışma deposu:** Veri/arşiv yeni ağaca hiç girmez. Kullanıcının "her şey yeni
  yapıyla" isteğine aykırı. Reddedildi.

### 4.2 Arayüz sürümü
- **Tek arayüz (rapor düzeni):** HTML özellikleri eklenmez; kullanıcı v2 özelliklerini istediği
  için reddedildi.
- **Tek arayüz (HTML düzeni):** Raporun tarif ettiği sade akış değişir; "tasarımsal değişikliğe
  gitmeyelim" kararına aykırı. Reddedildi.
- **v1 (rapor düzeni) + v2 (gelişmiş görünüm), arayüzden seçilir (seçilen):** Rapor uyumu
  korunur, yeni özellikler ayrı modülde toplanır.

### 4.3 Çıkarım mantığı
- **Ortak düzeltilmiş çekirdek (seçilen):** `deneme/index.html`'in deliksiz birleşik maske ve
  kesilmeyen görsel lezyon maskesi mantığı `pipeline.py`'ye taşınır; iki arayüz de aynı
  rapor-uyumlu çekirdeği kullanır.
- Eski/buglı mantığı v1'de saklamak: raporun "delik kapatma / birleşik maske" anlatımı ve
  Tablo 5 verileriyle çelişir. Reddedildi.

## 5. Hedef klasör ağacı ve eşleme

```text
Argon-Bilig/                         (çalışma alanı kökü = yeni git deposu)
├── README.md                        # güncel kullanım (v1/v2 dahil)
├── .gitignore
├── requirements.txt
├── requirements-gpu.txt
├── run.sh
├── run.bat
├── src/                             # uygulama (yer değiştirmez)
├── models/
│   └── onnx/                        # 2 ONNX + README (raporun tek model kaynağı)
├── training/
│   ├── colab/                       # eski models/colab
│   └── data/                        # eski models/data (gitignore)
│       ├── raw/                     # eski datasets/archives kaynak arşivleri
│       ├── segmentation/            # eski data/segmentation
│       ├── classification/          # eski data/classification
│       ├── selected/                # eski datasets/selected + manifest
│       └── archives/                # kökteki 3 yardımcı zip
├── validation/
│   ├── images/                      # docs/Görseller (23 harici görsel)
│   ├── scripts/                     # hata_analizi_calistir/docx/gorsel (yollar güncel)
│   └── results/                     # hata_analizi_sonuclari.json + Hata Analizi.docx
├── docs/
│   ├── rapor/
│   │   ├── Argon-Bilig_2204-A Proje Raporu.pdf
│   │   └── figures/                 # final Şekil 1-4 (ASCII adlar)
│   ├── teknik/
│   │   └── PROJE_DETAYLI_TEKNIK_RAPOR.md   # yeni ağaca göre güncellenir
│   ├── rehber/
│   │   └── README.md                # eski docs/README.md (kullanım rehberi)
│   └── superpowers/specs/           # bu tasarım ve sonraki plan belgeleri
└── archive/                         # gitignore — yerel arşiv
    ├── ai_docs/                     # kalan AI_docs (plan/ledger/diff/brief/spike)
    ├── prototype_web/               # deneme/index.html + README (ONNX kopyaları hariç)
    ├── diagrams/                    # cizim.html
    ├── old_docs/                    # ara/alternatif şekil ve ekran görüntüleri
    └── rapor-ureticileri/           # make_sekil2.py, html_cikti_gorselleri.py
```

### Dosya eşlemesi (özet)
| Eski | Yeni |
|---|---|
| `Argon-Bilig_2204-A Proje Raporu.pdf` | `docs/rapor/Argon-Bilig_2204-A Proje Raporu.pdf` |
| `OLD/Argon-Bilig/README.md` | `README.md` (güncellenir) |
| `OLD/Argon-Bilig/{requirements*,run.sh,run.bat}` | aynı adla kök |
| `OLD/Argon-Bilig/.gitignore` | `.gitignore` (yeniden yazılır) |
| `OLD/Argon-Bilig/src/` | `src/` (yerinde) |
| `OLD/Argon-Bilig/models/onnx/` | `models/onnx/` (README yolları güncellenir) |
| `OLD/Argon-Bilig/models/colab/` | `training/colab/` (mutlak yollar düzeltilir) |
| `OLD/Argon-Bilig/models/data/datasets/archives/` | `training/data/raw/` |
| `OLD/Argon-Bilig/models/data/{segmentation,classification}/` | `training/data/{segmentation,classification}/` |
| `OLD/Argon-Bilig/models/data/datasets/selected/` | `training/data/selected/` |
| `OLD/Argon-Bilig/models/data/*.zip` | `training/data/archives/` |
| `OLD/Argon-Bilig/docs/Görseller/*` | `validation/images/` |
| `OLD/Argon-Bilig/AI_docs/hata_analizi_{calistir,docx,gorsel}.py` | `validation/scripts/` |
| `OLD/Argon-Bilig/AI_docs/hata_analizi_sonuclari.json` | `validation/results/` |
| `OLD/Argon-Bilig/docs/Argon_Bilig_Hata_Analizi.docx` | `validation/results/` |
| `OLD/Argon-Bilig/docs/PROJE_DETAYLI_TEKNIK_RAPOR.md` | `docs/teknik/` |
| `OLD/Argon-Bilig/docs/README.md` | `docs/rehber/README.md` |
| Final Şekil 1-4 PNG'leri (`docs/Şekil ...`, `docs/1_Şekil 4...`, `docs/2_Şekil 4...`) | `docs/rapor/figures/sekil_1_cikarim_hatti.png`, `sekil_2_teshis_ekrani.png`, `sekil_3_ayarlar_arayuzu.png`, `sekil_4a.png`, `sekil_4b.png` |
| Kalan `AI_docs/*`, `Argon_Bilig_Hata_Analizi_original.docx` | `archive/ai_docs/` |
| `OLD/deneme/index.html` + `README.md` | `archive/prototype_web/` (62 MB ONNX kopyaları alınmaz) |
| `OLD/Argon-Bilig/cizim.html` | `archive/diagrams/cizim.html` |
| Ara görseller (`Sekil_2*.png`, `Sekil_3_ayarlar_arayuzu.png`, `Screenshot_*`, `sonuçlar.jpg`), `make_sekil2.py`, `html_cikti_gorselleri.py` | `archive/old_docs/` ve `archive/rapor-ureticileri/` |
| `OLD/Argon-Bilig/.venv/` | taşınmaz; yeni kökte yeniden kurulur |

`archive/` ve `training/data/` gitignore'ludur; fiziksel olarak yeni ağaçta yer alır.
`OLD/` doğrulama tamamlanana kadar yerinde bırakılır; en sonda kullanıcı onayıyla kaldırılır.

## 6. Git stratejisi

- Kökte `git init -b main` yapıldı (boş depo).
- `.gitignore`: `.venv/`, `.venv-gpu/`, `__pycache__/`, `*.pyc`, `training/data/`, `archive/`.
- Eski git geçmişi taşınmaz; mantıksal commit'ler: (1) tasarım belgesi, (2) klasör taşıma +
  dokümantasyon yolu güncellemeleri, (3) çekirdek çıkarım düzeltmesi, (4) v1/v2 arayüz +
  testler, (5) son README/test düzeltmeleri.
- Uzak repo işin en sonunda eklenir. Yeni geçmiş kök commitsiz olacağı için mevcut uzak repoya
  gönderim `--force` gerektirebilir; push öncesi kullanıcıdan uzak adres ve force onayı alınır.
- `settings.yaml`: çalışma ağacındaki kullanıcı tercihi (`ui.lesion_visual_mode: sensitive`)
  korunur, ancak dosya baştaki yorumlu/okunaklı biçimine döndürülür.

## 7. Çekirdek çıkarım düzeltmesi (rapor uyumlu, ortak)

`src/core/pipeline.py` içinde `_parse_yolo_output` ve `_classify_leaves` `deneme/index.html`
mantığına getirilir:

1. Ham yaprak maskeleri, lezyon maskesi (`lesion_mask`) ve görsel lezyon maskesi
   (`lesion_visual_mask`) mevcut eşiklerle hesaplanır.
2. `lesion_visual_mask`, `leaf_mask` ile **kesilmez** (HTML'deki `visualMask` davranışı).
3. Her yaprak için `bbox` 8 px genişletilir; bu bölgede
   `leaf | lesion_mask | lesion_visual_mask` birleştirilip `fill_mask_holes()` ile delikleri
   kapatılır. Bu birleşik deliksiz maske yaprağın çalışma maskesi olur (`leaf["mask"]`).
4. Lezyon güveni çakışması bu deliksiz maskeyle hesaplanır; `leaf_mask` tüm deliksiz
   yaprak maskelerinin birleşimidir.
5. `_classify_leaves`: kırpım aynı deliksiz maskeyle siyah zemine izole edilir; yaprak alanı
   deliksiz maskeden, lezyon alanı `lesion_mask ∩ deliksiz maske` olarak hesaplanır; şiddet
   `lesion_area / leaf_area * 100` olur. Sınıflandırma yaprak başına mevcut `_execute_efficientnet`
   çağrısıyla sürer (HTML'deki toplu batch yalnızca hız optimizasyonudur; sayısal sonuç aynı;
   bu iş kapsamında eklenmez).
6. `diagnose()` dönüş sözleşmesi (anahtarlar) değişmez; `leaf_detail.render_leaf_views` deliksiz
   maske ile uyumlu kalır.
7. **Füzyon şiddet eşiği rapordaki %0.50 olarak kalır.** HTML'deki
   `severity >= fusionSeverityRatio * 100` (yani %50) ifadesi, şiddet zaten yüzde olarak
   hesaplandığı için HTML tarafındaki bir hatadır; rapor Tablo 2 ve `settings.yaml`
   (`fusion_severity_ratio: 0.50`, `calculate_severity` yüzde döndürür) esas alınır.
   `_execute_efficientnet` içindeki füzyon koşulu değiştirilmez; HTML'den yalnızca maske,
   izolasyon, şiddet/lezyon güveni hesabı ve kesilmeyen görsel lezyon maskesi davranışı alınır.
   `validation/results/hata_analizi_sonuclari.json` ile karşılaştırma testleri karar
   sütunlarını (0/12) doğrular; eşik değişikliği beklenmez.

`validation/scripts/*` ve `training/colab` içindeki eski yol referansları yeni ağaca göre
güncellenir; stale mutlak `/home/joqert/Projects/...` yolları kaldırılır.

## 8. v1 / v2 arayüz tasarımı

### 8.1 Seçici
- Sidebar'da `Gezinme` altında küçük bir `Arayüz sürümü` radyosu:
  `v1 — Rapor düzeni` (varsayılan) / `v2 — Gelişmiş görünüm`.
- Seçim `st.session_state` ile tutulur (dosyaya yazılmaz). Rehber ve Ayarlar iki sürümde de
  aynıdır; fark yalnızca Teşhis ekranındadır.

### 8.2 v1 (değişmez)
- Mevcut `src/ui/tab_diagnosis.py` akışı korunur: tek görsel, `Analiz et`, birleşik overlay,
  yaprak seçici + 3 görünüm (kırpım/overlay/izole), yaprak kartı, rehber metni, uyarı.
- Tek fark: alttaki ortak çıkarım çekirdeği düzeltilmiş olur.

### 8.3 v2 (yeni modül: `src/ui/tab_diagnosis_v2.py`)
HTML'deki Teşhis deneyiminin Streamlit karşılığı; mevcut koyu tema ve bileşen dili kullanılır.

- **Model durumu:** sayfa başında kısa durum satırı: model dosyaları/Durum `Hazır` /
  `İlk analizde yüklenecek` / `Eksik`.
- **Çoklu fotoğraf:** `st.file_uploader(..., accept_multiple_files=True)`; en fazla 5 fotoğraf.
  5'ten fazlaysa uyarı gösterilir ve analiz engellenir (kullanıcı fazlaları kaldırır).
- **Hassas mod onay kutusu:** "Lezyon gösterimini hassaslaştır (daha fazla kırmızı)";
  başlangıç değeri `cfg.config["ui"]["lesion_visual_mode"] == "sensitive"`. Bu yalnızca bu
  oturumun v2 analizini etkiler; Ayarlar'daki kalıcı tercihi değiştirmez. Değişince önbellek
  anahtarı değişir, yeniden `Analiz et` gerekir.
- **Analiz / Temizle:** `Analiz et` tüm fotoğrafları sırayla işler, ilerleme çubuğu gösterir;
  sonuçlar `(file_id, visual_mode)` anahtarıyla `st.session_state`'te önbelleğe alınır (görünüm
  değişimi/rerun yeniden çıkarım yapmaz). `Temizle` önbelleği ve yüklemeyi sıfırlar.
- **Fotoğraf kartı (her fotoğraf için):**
  - Görsel görünüm seçici: `Boyalı` (birleşik overlay; yaprak yeşil/numaralı, lezyon kırmızı)
    / `İzole` (en büyük yaprağın siyah zemin üzerinde izolasyonu). Varsayılan `Boyalı`;
    geçiş yeniden çıkarım tetiklemez. **Karar:** `Boyalı` için v1 ile aynı
    `draw_diagnosis_overlay()` kullanılır; `İzole` için en büyük yaprağın deliksiz maskesiyle
    `isolate_background(..., bg_color=(0, 0, 0))` tüm kare üzerinde uygulanır (HTML'deki tam
    kare siyah zemin davranışı; kırpım değil).
  - Tanı başlığı + güven yüzdesi (renkli), 3 sınıflı olasılık çubukları
    (Sağlıklı / Pas Akarı / Halkalı Leke), meta satırı
    `Lezyon oranı %X · Yaprak güveni %Y · Tespit edilen yaprak: N`.
  - Birden fazla yaprak varsa yaprak listesi: `Yaprak i: sınıf · %güven · lezyon %şiddet`.
  - Yaprak algılanamadıysa "Yaprak algılanamadı" kartı + kısa yönlendirme.
  - Birincil sonuç için kültürel önlem + yönlendirme ve ortak sorumluluk reddi (mevcut
    `guidance` alanları, `safe_text` ile kaçışlanmış) korunur.
- v2'nin tüm dinamik metinleri `safe_text()` ile kaçışlanır; `st.tabs` kullanılmaz.

### 8.4 Değişecek/eklenecek dosyalar
- `src/core/pipeline.py` — madde 7.
- `src/ui/tab_diagnosis_v2.py` — yeni modül (saf yardımcılar test edilebilir ayrılır).
- `src/app.py` — sürüm seçici + v2 yönlendirmesi.
- `src/ui/styles.py` — yalnızca v2 olasılık çubukları için küçük, mevcut temaya uyumlu sınıflar
  (isteğe bağlı; mevcut sınıflar yeterse eklenmez).
- `src/tests/` — mevcut testlerin güncellenmesi + v2 testleri.
- `README.md`, `docs/rehber/README.md`, `docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`,
  `models/onnx/README.md` — yeni yapı/v1-v2 anlatımı.
- `docs/rapor/Argon-Bilig_2204-A Proje Raporu.pdf` — **dokunulmaz**.

## 9. Test ve doğrulama

- Çekirdek: birleşik deliksiz maske izolasyonu, lezyon güveni çakışması, kesilmeyen
  `lesion_visual_mask`, şiddet hesabı için birim testleri (mevcut `test_pipeline_multileaf`,
  `test_leaf_detail`, `test_onnx_smoke` güncellenir/eklenir).
- v2: AppTest ile sürüm seçicinin v2'yi açması, 5 fotoğraf sınırı/uyarısı, analiz akışı ve
  önbellek, Boyalı/İzole geçişinde yeniden analiz olmaması, hassas mod değişimi, olasılık
  çubukları/yaprak listesi, algılanamayan yaprak, HTML kaçışı.
- v1 regresyon: mevcut 41 testin tamamı yeşil.
- Komutlar:
  - `.venv` yeniden kurulumu: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
  - `PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q`
  - `bash -n run.sh`
  - `PYTHONPATH=src timeout 25 .venv/bin/python -m streamlit run src/app.py --server.headless true --server.port 8501`
  - `git status --short` ile izlenen/izlenmeyen dosyaların denetimi.
- İş sonunda kullanıcıya rapor için küçük güncelleme listesi verilir (test sayısı, süre vb.);
  rapor biz değiştirmeyiz.

## 10. Yapıcıya kalan küçük kararlar

- v2 olasılık çubuklarının mevcut CSS sınıflarıyla mı yoksa `styles.py`'ye eklenecek birkaç
  satırla mı çizileceği.
- `validation/scripts` içindeki `html_cikti_gorselleri.py` gibi `/tmp` çıktısına bağlı
  yardımcıların arşivde mi kalacağı (öneri: `archive/rapor-ureticileri/`).
- Eski `OLD/` klasörünün doğrulama sonrası silinmesi (kullanıcı onayına bağlı).
