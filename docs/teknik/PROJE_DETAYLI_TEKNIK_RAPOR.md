# Argon-Bilig — Detaylı Teknik Proje Raporu (Güncel Durum)

**Tarih:** 2026-12-22  
**Repo:** yerel kök (yeni ağaç; bkz. 2026-12-31 klasör taşıma notu)  
**Son commit:** `e5a9764 Son inceleme duzeltmeleri: HTML kacisi, chilling_hours, smoke skip, README`  
**Önceki rapor:** 2026-12-20 tarihli `docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md` (eski `app/` + `seg/v2/` + `datasets/` + `external/` düzeni)

> **2026-12-31 klasör taşıma notu:** Proje rapor eksenli yeni ağaca taşındı: `src/`, `models/onnx/`,
> `training/{colab,data}/`, `validation/{images,scripts,results}/`, `docs/{rapor,teknik,rehber}/`,
> `archive/` (yerel arşiv, git dışı) ve `training/data/` (git dışı). Bu belgedeki tarihsel
> ölçüm/commit anlatımı korunmuştur; güncel kurulum ve komutlar kök `README.md` ile
> `docs/rehber/README.md` içindedir.

Bu rapor, **mevcut** repodaki her klasörü ve dosyayı tek tek ele alır; kodun ne yaptığını ve **neden böyle yazıldığını** açıklar. Eski raporla aynı bölüm numaralarını kullanır; böylece karşılaştırma yapılabilir. Ek olarak **Bölüm 3**'te “önceki rapora göre ne aynı / ne değişti” özeti verilmiştir.

> `archive/ai_docs/` (tasarım, plan, görev ledger'ı, inceleme diff'leri) yerel arşivdir, Git'e girmez. `training/data/` (3,5 GB eğitim verisi) de Git'e girmez. `docs/` ve `validation/` artık depoyla birlikte izlenir.

---

## İçindekiler

1. [Projenin amacı ve kapsamı](#1-projenin-amacı-ve-kapsamı)
2. [Klasör ağacı ve roller](#2-klasör-ağacı-ve-roller)
3. [Önceki rapora göre ne aynı, ne değişti](#3-önceki-rapora-göre-ne-aynı-ne-değişti)
4. [Kök dosyalar](#4-kök-dosyalar)
5. [`src/` — çalışan Streamlit uygulaması](#5-src--çalışan-streamlit-uygulaması)
6. [`models/onnx/` — tek model kaynağı](#6-modelsonnx--tek-model-kaynağı)
7. [`training/colab/` — eğitim notebook ve scriptleri](#7-trainingcolab--eğitim-notebook-ve-scriptleri)
8. [`training/data/` — eğitim verisi (gitignore)](#8-trainingdata--eğitim-verisi-gitignore)
9. [`archive/ai_docs/`, `docs/` ve `validation/` — çalışma alanı](#9-archiveai_docs-docs-ve-validation--çalışma-alanı)
10. [Eski `seg/v2/`, `datasets/`, `external/`, `runs/` klasörleri](#10-eski-segv2-datasets-external-runs-klasörleri)
11. [Testler ve doğrulama](#11-testler-ve-doğrulama)
12. [Özelliklerin kaynağı: nereden geldi, nasıl alındı?](#12-özelliklerin-kaynağı-nereden-geldi-nasıl-alındı)
13. [Yapabildiklerimiz (çalışanlar)](#13-yapabildiklerimiz-çalışanlar)
14. [Yapamadıklarımız / sınırlamalar / eksikler](#14-yapamadıklarımız--sınırlamalar--eksikler)
15. [Artılar ve eksiler](#15-artılar-ve-eksiler)
16. [Güvenlik, lisans ve uyum notları](#16-güvenlik-lisans-ve-uyum-notları)
17. [Çalıştırma, test ve bakım komutları](#17-çalıştırma-test-ve-bakım-komutları)
18. [Sonraki adımlar](#18-sonraki-adımlar)
- [Ek A — Hızlı “neden bu karar alındı?” listesi](#ek-a--hızlı-neden-bu-karar-alındı-listesi)
- [Ek B — Dosya envanteri](#ek-b--dosya-envanteri)

---

## 1. Projenin amacı ve kapsamı

### Amaç
Gemlik zeytini yaprağı fotoğrafından:
- yaprağı bulmak (segmentasyon),
- lezyon benzeri alanı işaretlemek,
- yaprağı **Sağlıklı / Halkalı Leke (*Spilocaea oleagina*) / Zeytin Pas Akarı (*Aceria oleae*)** sınıflarından birine yönlendirmek,
- sonucu kimyasalsız kültürel önlem ve resmi yönlendirme ile sunmak.

### Kapsam
Bu repo artık **tek bir ürün hattına** odaklanır:

1. **Çalışan uygulama (`src/`)** — Streamlit arayüzü + çift kademeli ONNX çıkarım + yapılandırma + (kapalı bayraklarla) servisler ve testler.
2. **Model artefaktları (`models/onnx/`)** — eğitimden çıkan ve üretimde kullanılan iki ONNX dosyası.
3. **Eğitim kaynakları (`training/colab/`, `training/data/`)** — Colab eğitim notebook/scriptleri ve yerel veri ağacı; uygulama bunları **import etmez**, veri ağacı Git'e girmez.

### Bilinçli kapsam dışı kararlar
- **Reçete/ilaç/doz yok.** Yalnızca kültürel önlem + yönlendirme + tek kısa sorumluluk reddi (`settings.yaml -> guidance.disclaimer`).
- **Harita ve ESP32 varsayılan kapalı:** `enable_map=false`, `enable_esp32=false`. Kapalı özelliklerin arayüz öğeleri ve ağ çağrıları çalışmaz/import edilmez.
- **Test & Simülasyon ekranı kaldırıldı.** Yerine Ayarlar içinde sade bir **Sistem durumu** özeti (2 ONNX hazır/eksik + aktif sağlayıcı) konuldu.
- **SHA256 doğrulaması eklenmedi.** Model bütünlüğü `models/onnx/README.md` içinde kayıt altında; çalışma zamanında hash kontrolü yapılmaz (onay dışı).
- **Eğitim/veri ağacı `training/` altına taşındı.** `models/` yalnızca `models/onnx/` üretim modellerini tutar; eğitim notebook/scriptleri `training/colab/`, veri `training/data/` altındadır.

---

## 2. Klasör ağacı ve roller

| Klasör / dosya | Rol | Neden var? |
|---|---|---|
| `src/` | Uygulamanın çalıştırılan kodu | Paket adı değişmeden `from config...`, `from core...`, `from services...`, `from ui...` ile çalışır; `PYTHONPATH=src` yeterli. |
| `src/config/` | `settings.yaml` + `ConfigManager` | Eşik, metin, çeşit ve bayrakları koddan ayırır; tek sefer yüklenir, UI'dan güncellenip diske yazılır. |
| `src/core/` | ONNX çıkarımı, görüntü işleme, model indirici, birincil yaprak seçimi | AI mantığını UI'dan ayırır; saf mantık (`selection.py`) test edilebilir kalır. |
| `src/services/` | Hava, risk, ESP32, tarihsel arşiv servisleri | Dış veri ve kural motorunu modüler tutar; çoğu kapalı bayrak altında kullanılmaz. |
| `src/ui/` | Streamlit ekranları ve tema | Ekranları ayrı dosyalara böler; `safe_text()` HTML kaçışını tek yerde toplar. |
| `src/tests/` | Uygulama birim + sözleşme + ONNX duman testleri | Kritik davranışları ve import yan etkisizliğini regresyona karşı korur. |
| `models/onnx/` | **Tek model kaynağı** (`yolov8_zeytin_seg.onnx`, `efficientnet_classifier.onnx`) | Yeni eğitilmiş modelleri tek yerden dağıtır; eksikse HF'den indirilir. |
| `training/colab/` | Eğitim notebook/scriptleri | ONNX modellerinin nasıl üretildiğini belgeler; uygulama bunları çalıştırmaz. |
| `training/data/` | Eğitim verisi (gitignore, ~3,5 GB) | Yerelde eğitim için gerekli; repoya/binirime girmez. |
| `archive/ai_docs/` | Tasarım, plan, görev defteri, inceleme kayıtları (gitignore) | Karar süreci ve subagent koordinasyonu; yerel arşivde kalır. |
| `validation/` | Harici saha görselleri, hata analizi scriptleri ve sonuçları | Raporun doğrulama kanıtlarını tek yerde toplar. |
| `docs/` | Yarışma raporu, final şekiller, teknik rapor ve rehber | Kullanıcıya/kazıyıcıya güncel durum belgesi; depo ile izlenir. |
| `requirements.txt` / `requirements-gpu.txt` | saf CPU / bağımsız GPU bağımlılıkları | `onnxruntime` ile `onnxruntime-gpu` aynı ortamda çakışır; iki dosya ayrı sanal ortam içindir. |
| `run.sh` / `run.bat` | Başlatıcılar | `PYTHONPATH=src` ayarlayıp `streamlit run src/app.py` çalıştırır. |
| `.gitignore` | Git'e girmeyecekler | `training/data/`, `archive/`, `.venv*/`, `__pycache__/`, `*.pyc`. |

---

## 3. Önceki rapora göre ne aynı, ne değişti

### Aynı kalanlar
- **Amaç ve sınıflar:** Sağlıklı / Halkalı Leke / Zeytin Pas Akarı; kültürel önlem + yönlendirme + tek uyarı; ilaç/doz yok.
- **Çift kademeli çıkarım mantığı:** YOLOv8-seg yaprak/lezyon maskesi → yaprak izolasyonu → EfficientNet sınıflandırma → akıllı füzyon → birincil yaprak seçimi.
- **Görüntü motoru (`cv_engine.py`):** letterbox, delik kapatma, morfoloji, arka plan izolasyonu, poligon/alan/şiddet, overlay.
- **Risk mantığı (`risk_service.py`), hava servisi (`weather_service.py`), ESP32/arşiv servisleri:** kod korundu; varsayılan olarak kapalı bayraklarla etkisiz.
- **Tema:** slate-950 + emerald koyu tema, `status-card` / `notice` / `muted` stilleri.
- **ONNX tercihi:** PyTorch son kullanıcıya kurulmaz; `onnxruntime` ile CPU/GPU çıkarım.
- **Bayrak felsefesi:** tamamlanmamış özellikler gizli (`enable_map=false`, `enable_esp32=false`).

### Değişenler
| Konu | Önceki rapor (2026-12-20) | Şimdi (2026-12-22) |
|---|---|---|
| Uygulama kökü | `app/` | **`src/`** (iç paket adları aynı) |
| Model konumu | `app/models/*.onnx` (eski kopya) | **`models/onnx/` tek kaynak**; `local_dir: "../models/onnx"`, `ConfigManager.models_dir()` CWD-bağımsız (`config_path.parent.parent / local_dir` → `<repo>/models/onnx`) |
| Sınıflandırıcı | Eski eğitim çıktısı | **Yeni eğitilmiş `efficientnet_classifier.onnx`** (16 MB, ham logits `[1,3]`, sınıf sırası `0=healthy, 1=mite, 2=peacock`, val_acc `0.9860`) |
| Segmentasyon modeli | Önceki üretim modeli | Yeni `yolov8_zeytin_seg.onnx` (46 MB); giriş/çıkış sözleşmesi eskiyle birebir aynı (`output0 (1,38,8400)`, `output1 (1,32,160,160)`) |
| Gezinme | Sekmeler + Test & Simülasyon | **Sol sidebar tek seviye `Teşhis / Rehber / Ayarlar`**; üst `st.tabs`/iç içe sekme yok; Test & Simülasyon kaldırıldı |
| Ayarlar | Dağınık teknik alanlar | Sade **Sistem durumu** + korunan tüm ayarlar (görünüm, rehber metinleri, çeşit+eşikler+`chilling_hours`, bayrak açıksa saha istasyonu) |
| Yükleme | Import anında model/singleton | **Lazy:** `get_config()`, `get_pipeline()`, servis getter'ları; `import core.pipeline` yan etkisiz |
| Bağımlılıklar | Tek `requirements.txt` + `requirements-seg.txt` | **`requirements.txt` (CPU)** + **`requirements-gpu.txt` (bağımsız GPU)** |
| Güvenlik | — | `safe_text()` (`html.escape`) tüm dinamik HTML interpolasyonlarında; `primary_index` sözleşmesi; boş disclaimer fallback |
| Repo ağacı | `seg/v2/`, `datasets/`, `external/`, `runs/`, `notebooks/`, `docs/results/` | Artık yok; eğitim `training/colab/` + `training/data/` altında; `archive/` gitignore, `docs/` ve `validation/` depoda |
| Test | `app/tests/*` + `seg/v2/tests/*` | `src/tests/` altında **57 test**; ONNX smoke asset/model yoksa temiz skip |

---

## 4. Kök dosyalar

## `README.md`
Son kullanıcıya yönelik kısa Türkçe kılavuz: kurulum (CPU), ayrı GPU sanal ortamı, `models/onnx/` tek kaynak ve HF fallback, `run.sh` / `run.bat`, elle çalıştırma (`PYTHONPATH=src streamlit run src/app.py`), test komutu, iki özellik bayrağının varsayılanı. GPU bölümünde `PYTHONPATH=src` hem Linux/macOS hem Windows PowerShell için açıkça yazılıdır; çünkü `src/` paket köküdür.

## `requirements.txt`
Saf CPU ortamı: `streamlit`, `onnxruntime`, `numpy`, `opencv-python-headless`, `pillow`, `huggingface-hub`, `pyyaml`, `requests`, `folium`, `streamlit-folium`.  
**`opencv-python-headless` kullanılır:** CachyOS/Linux terminalinde GUI/Qt kütüphanesi çakışmalarını önler. Harita paketleri listede olsa da `enable_map=false` iken import edilmez.

## `requirements-gpu.txt`
`onnxruntime-gpu` içeren **bağımsız** dosya; içinde `-r requirements.txt` **yoktur** (aksi halde `onnxruntime` ile çakışır). GPU kullanıcıları ayrı `.venv-gpu` oluşturup yalnızca bu dosyayı kurar ve uygulamayı elle `PYTHONPATH=src streamlit run src/app.py` ile başlatır.

## `run.sh`
Linux/macOS başlatıcı: repodaki `.venv` (yoksa `venv`) sanal ortamını bulur, `PYTHONPATH=src` export edip `streamlit run src/app.py` çalıştırır. `bash -n run.sh` ile sözdizimi doğrulandı.

## `run.bat`
Windows başlatıcı: aynı sanal ortam aramasını yapar, `set PYTHONPATH=src` ile uygulamayı açar. Küçük bilinen not: `src/app.py` yol ayracı `/` olarak yazılmıştır; Windows'ta çoğu ortamda çalışır, istenirse `src\app.py` yapılabilir.

## `.gitignore`
```
.venv/
.venv-gpu/
__pycache__/
*.pyc
training/data/
archive/
OLD/
```
- `training/data/`: 3,5 GB eğitim verisi repoya girmez.
- `archive/`: eski çalışma notları, web prototipi ve ara çıktılar yerel arşivde kalır.
- `OLD/`: geçiş süresince eski çalışma alanı ignore edilir (taşıma sonrası silinir).
- `__pycache__/`, `*.pyc`: çalışma sırasında oluşan Python önbellekleri.

---

## 5. `src/` — çalışan Streamlit uygulaması

## 5.1 `src/app.py`
Giriş noktası ve tek seviye gezinme.

- `st.set_page_config(page_title="Argon-Bilig | Zeytin Teşhis", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")`: geniş yerleşim ve açık sidebar.
- `apply_custom_theme()` + `cfg = get_config()`: tema ve yapılandırma ilk erişimde yüklenir; modül importunda **ONNX/HTTP yok**.
- `@st.cache_resource def _cached_pipeline(): return get_pipeline()`: Streamlit rerun'larında model oturumlarının tekrar yüklenmesini engeller.
- `@st.cache_data(ttl=15) def _station_telemetry()`: yalnızca `enable_esp32=true` ise çağrılır; her rerun'da ağ isteği atmamak için 15 sn önbellek.
- `with st.sidebar:` içinde `render_brand_header(is_esp_online=esp_online)` ve `st.radio("Gezinme", ["Teşhis", "Rehber", "Ayarlar"], label_visibility="collapsed")`. Üst yatay sekme (`st.tabs`) ve iç içe sekme **yok**; menü tek seviyedir.
- `if page == "Teşhis":` → `_cached_pipeline()` + `tab_diagnosis.render(cfg, pipeline)`. Pipeline burada yüklenir; Rehber/Ayarlar için model yükleme gerekmez (Ayarlar yalnızca dosya varlığına bakar, `pipeline` opsiyoneldir).
- `_render_rehber(active_cfg)`: `healthy`, `peacock`, `mite` için `guidance_for()` kartları + aktif çeşit profili + ortak disclaimer. Tüm dinamik metinler `safe_text()` ile kaçışlanır. `enable_map=true` ise ve yalnızca o zaman `from ui import tab_map` yapılıp harita eklenir.
- `else:` → `tab_settings.render(cfg, pipeline)`.
- ESP32 bayrağı kapalıyken `esp_online=False`, `esp_data=None`; telemetri fonksiyonu çağrılmaz, bağlantı durumu satırı gösterilmez.

## 5.2 `src/config/settings.yaml`
Master konfigürasyon ve bilgi bankası:

- `app`: ad, sürüm (`1.0.0-local`), dil `tr`, `debug: false`.
- `features`: `enable_map: false`, `enable_esp32: false` — kapalı özellik arayüzden tamamen gizlenir.
- `huggingface`: `repo_id: "JoQert/argon-bilig-olive-models"`, `yolo_filename`, `classifier_filename`, **`local_dir: "../models/onnx"`**. Bu tek yol, `ConfigManager.models_dir()` tarafından `src/` köküne göre çözülür.
- `hardware`: `prefer_cuda: true`, `providers: [CUDAExecutionProvider, CPUExecutionProvider]`.
- `model_pipeline`: `yolo_size: 640`, `proto_size: 160`, `classifier_size: 224`, `polygon_points: 84`, `max_leaves: 5`, `letterbox_color: [114,114,114]`, ImageNet norm sabitleri; eşikler: `leaf_confidence 0.30`, `lesion_confidence 0.22`, `lesion_visual_confidence 0.22`, `lesion_visual_confidence_sensitive 0.12`, `fusion_lesion_conf 35.0`, `fusion_severity_ratio 0.50`.
- `classes`: `peacock`, `mite`, `healthy` insan okunur adları.
- `guidance`: **ortak `disclaimer`** (“Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez.”) ve üç sınıf için `title / cultural / redirect`. Ayarlar ekranından düzenlenebilir.
- `cultivars`: `active: gemlik`; `gemlik`, `ayvalik`, `memecik` profilleri (`chilling_hours` + peacock/mite iklim eşikleri). Ayarlar ekranından değiştirilebilir/kaydedilebilir.
- `location`: Gemlik Zeytin Havzası koordinatları ve `default_risk_radius_km: 2.5` (harita kapalı olsa da servisler için saklı).
- `station`: `node_path: "esp32_station"`, `polling_interval_sec: 7` (ESP32 kapalı).

## 5.3 `src/config/config_manager.py`
- `ConfigManager` **singleton** (`__new__` + `_initialized`): uygulama genelinde tek ayar nesnesi. `get_config()` ilk çağrıda örnekler.
- Varsayılan `config_path`: `Path(__file__).resolve().parent.parent / "config" / "settings.yaml"` → `<repo>/src/config/settings.yaml` (CWD-bağımsız).
- `reload()` / `save()`: `yaml.safe_load` ve `yaml.safe_dump(... allow_unicode=True, sort_keys=False)` — Türkçe metinler ve bölüm sırası korunur.
- **`models_dir()` (ruling):** `app_root = config_path.resolve().parent.parent` (`src/`), ardından `(app_root / huggingface_config["local_dir"]).resolve()` → `<repo>/models/onnx`. Planda `parent` yazımı hatalıydı; gerçek uygulama `src/` köküne göre doğru çözülür.
- `feature_enabled(name)`: tanımlı değilse **kapalı** sayar (fail-closed).
- `guidance` / `guidance_for(disease)`: ortak disclaimer'ı her sınıf rehberine ekler; `update_guidance()` sınıf metinlerini güncelleyip diske yazar ve sınıf içi eski `disclaimer` anahtarını temizler (tek kaynak ortak alan olsun diye).
- `active_cultivar` / `set_active_cultivar()`: aktif çeşit profilini döndürür/değiştirir.

## 5.4 `src/core/model_downloader.py`
- `model_files_exist(models_dir, filenames)`: verilen ONNX dosyalarının varlık kontrolü; ONNX smoke testinin temiz skip kararı için eklendi.
- `check_execution_providers(cfg)`: `onnxruntime.get_available_providers()` ile CUDA uygunluğuna bakar; CUDA varsa `[CUDA, CPU]`, yoksa `[CPU]` ve Türkçe durum mesajı döndürür.
- `ensure_models_downloaded(cfg)`: `cfg.models_dir()` altında **yalnızca eksik** dosyaları `hf_hub_download` ile `repo_id`'den çeker; hata durumunda kullanıcıya aksiyon öneren `RuntimeError` fırlatır. Yerinde dosya varsa ağ çağrısı **yapmaz**.
- `if __name__ == "__main__":` elle donanım/model kurulum kontrolü için.

## 5.5 `src/core/cv_engine.py`
OpenCV tabanlı saf görüntü fonksiyonları (model oturumu gerektirmez):

- `letterbox_image(image, target_size=640, pad_color=(114,114,114))`: en-boy oranını koruyarak kareye ölçekler, ortalayarak doldurur; geri dönüşüm için `orig_w/h`, `scaled_w/h`, `pad_x/y`, `scale`, `target_size` metadata'sı döndürür.
- `fill_mask_holes(mask)`: 1 px siyah çerçeve + `(0,0)` flood-fill ile yaprak içindeki delikleri kapatır; dış sınıra dokunmaz.
- `binary_dilation(mask, radius=2, iterations=1)`: 5×5 çekirdekle kenarları sağlamlaştırır.
- `isolate_background(image, mask, bg_color=(0,0,0))`: maske dışını siyaha alır; sınıflandırıcıya yalnızca yaprak verilir.
- `preprocess_for_classifier(isolated_image, target_size=224)`: BGR→RGB, resize, `/255`, ImageNet `norm_mean/norm_std` ile normalizasyon, NCHW `[1,3,224,224]` float32 tensör.
- `extract_polygon_and_area(mask, num_points=84)`: konturdan ~84 noktalı poligon ve piksel alanı.
- `calculate_severity(leaf_area, lesion_area)`: `lesion_area / leaf_area * 100` (0–100 yüzde ölçeği; **0.50 eşiği %0,5 demektir**, 50 yazmak 100 kat hata olur).
- `draw_diagnosis_overlay(...)`: yeşil yaprak / kırmızı lezyon çizimi; `primary_index` ile birincil yaprak vurgulanır.

## 5.6 `src/core/selection.py`
`select_primary_result(leaf_results)`: model oturumu gerektirmeyen saf seçim mantığı — sırasıyla **hastalık (`type != healthy`) → şiddet (`severity`) → güven (`confidence`)** anahtarıyla `max()`. Çoklu yaprakta hangi sonucun ana kart/overlay vurgusu olacağını belirler; `core.pipeline` içinden de geriye uyumlu olarak yeniden dışa aktarılır.

## 5.7 `src/core/pipeline.py`
Çift kademeli ONNX orkestratörü.

- `non_max_suppression(candidates, box_tensor, iou_threshold=0.5)`: aynı yaprağın çoklu kutularını IoU ile tekilleştirir.
- `OliveDiagnosisPipeline`:
  - `__init__(cfg=None)`: oturumları **hemen açmaz**; `self._initialized=False`.
  - `initialize_sessions()`: `ensure_models_downloaded()` → `check_execution_providers()` → `ORT_ENABLE_ALL` ile `yolo_session` ve `classifier_session` oluşturur. **İlk `diagnose()` çağrısında** çalışır (lazy).
  - `_preprocess_yolo_tensor()`: 640×640 BGR → `[1,3,640,640]` float32 RGB.
  - `_compute_proto_mask(...)`, `_mask_160_to_original(...)`: 32 katsayı × `[32,160,160]` proto → sigmoid → bbox kırpımı → letterbox geri alma → orijinal çözünürlük.
  - `_parse_yolo_output(outputs, lbox_meta, lesion_visual_mode)`: `output0 (1,38,8400)` + `output1 (1,32,160,160)` ayrıştırır; yaprak adayları `leaf_confidence`, lezyon karar adayları `lesion_confidence`, **görsel** lezyon adayları `balanced`/`sensitive` eşiğiyle taranır. NMS → alan sıralaması → `max_leaves=5` → `index=1..N`. Her yaprak `leaf | lesion | visual` birleşik maskesinin 8 px genişletilmiş bbox'ta `fill_mask_holes()` ile doldurulmasıyla izole edilir; `lesion_visual_mask` yaprak maskesiyle kesilmez. `lesion_visual_mode` **yalnızca kırmızı gösterimi** etkiler, karar füzyonunu değiştirmez.
  - `_execute_efficientnet(isolated_leaf, yolo_res)`: **ham logits** `[1,3]` → numpy softmax → yüzde olasılıklar (`0=healthy, 1=mite, 2=peacock`). YOLO lezyonu ve füzyon eşikleri sağlanırsa `p_peacock = max(p_peacock, lesion_confidence)` ve kalan olasılıklar orantılı yeniden dağıtılır. Kazanan sınıf, güven, `guidance` ve `probabilities` döner.
  - `_no_leaf_result(image)`: yaprak bulunamadığında `type="unknown"` ve boş maskelerle güvenli sonuç.
  - `_classify_leaves(image, yolo_res)`: her yaprak kırpımını ayrı izole edip sınıflandırır; yaprak-bazlı `severity` ve `lesion_confidence` hesaplar (çapraz kirlenme yok).
  - `diagnose(image, progress_callback=None, lesion_visual_mode="balanced")`: letterbox → YOLO → (yaprak yoksa `_no_leaf_result`) → yaprak bazlı sınıflandırma → `select_primary_result()` → **sözleşme sözlüğü**. Dönüş anahtarları: `disease`, `type`, `confidence`, `guidance`, `probabilities`, `severity`, `leaf_confidence`, `lesion_confidence`, `leaf_polygon`, `lesion_polygon`, `isolated_leaf`, `leaf_mask`, `lesion_mask`, `lesion_visual_mask`, **`primary_index`** (ruling: overlay vurgusu için eklendi), `leaves`, `leaf_results`, `detected_leaf_count`.
- `get_pipeline(cfg=None)`: modül düzeyinde `_pipeline` singleton'ı; ilk çağrıda oluşturur.

## 5.8 `src/ui/styles.py`
- `safe_text(value)`: `html.escape(str(value), quote=True)`. Kullanıcı/config kaynaklı metinlerin `unsafe_allow_html=True` içine güvenli gömülmesi için **ortak kaçış fonksiyonu** (son inceleme bulgusu).
- Tema tokenları: `BG #020617`, `BG_ELEVATED #0f172a`, `BG_SOFT #1e293b`, `BORDER #334155`, `TEXT #f8fafc`, `MUTED #94a3b8`, `ACCENT #10b981`, `ACCENT_SOFT #064e3b`, `DANGER #ef4444`, `WARNING #f59e0b` — eski slate-950 + emerald paleti korunur.
- `apply_custom_theme()`: Inter fontu, `.stApp`, sidebar, `stMetric`, buton, file-uploader, `.status-card`, `.status-ok/warn/bad`, `.muted`, `.brand-title/sub`, `.notice` stilleri.
- `render_brand_header(is_esp_online=False)`: marka başlığı, alt başlık; yalnızca `True` ise “Saha istasyonu bağlı” göstergesi.

## 5.9 `src/ui/tab_diagnosis.py`
- `render(cfg, pipeline)`: yaprak görseli yükleme (`jpg/jpeg/png/webp`), `cv2.imdecode`, iki sütun (görsel + sonuç), **“Analiz et”** düğmesi.
- `cfg.config.get("ui", {}).get("lesion_visual_mode") == "sensitive"` ise `sensitive`, aksi halde `balanced` geçilir.
- `result["type"] == "unknown"` → “Yaprak algılanamadı” kartı.
- `_render_result()`: `primary_index = result.get("primary_index"); if None: 0` (geriye dönük uyumluluk) → `draw_diagnosis_overlay(..., primary_index=int(primary_index))` → yeşil/kırmızı lejant → çoklu yaprak sayısı → her yaprak için `_render_leaf_card()`.
- `_render_leaf_card()`: hastalık adı, güven yüzdesi, kültürel önlem, yönlendirme; dinamik metinler `safe_text()`.
- Tek kısa uyarı: `result.get("guidance", {}).get("disclaimer") or "Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez."` (boş disclaimer fallback'i).

## 5.10 `src/ui/tab_settings.py`
Ayarlar sayfası — sade başlık, **Sistem durumu** özeti ve korunan tüm tercihler:

1. **Sistem durumu:** `cfg.models_dir()` altında iki ONNX için Hazır/Eksik etiketi, model klasörü, aktif sağlayıcı (pipeline henüz yüklenmediyse “İlk analizde hazırlanır”). Model adları/yol/sağlayıcı `safe_text()` ile kaçışlanır.
2. **Görünüm tercihi:** `balanced` / `sensitive` radyo + kaydet (`cfg.config["ui"]["lesion_visual_mode"]`). Yalnızca kırmızı gösterimi etkiler, kararı değiştirmez.
3. **Kültürel önlemler ve yönlendirme:** `healthy/peacock/mite` seçimi; başlık, kültürel önlem, yönlendirme ve **ortak genel uyarı** formu → `cfg.update_guidance()`.
4. **Çeşit ve biyolojik eşikler:** aktif çeşit (`gemlik/ayvalik/memecik`), peacock 4 + mite 3 eşik alanı ve **`chilling_hours`** (“Yıllık Kış Soğuklama Hedefi (<7.2°C saat)”) → `cfg.save()`. Son incelemede düşmüş olan `chilling_hours` geri eklendi ve testle korunuyor.
5. **Saha istasyonu:** yalnızca `enable_esp32=true` ise görünür; düğüm adı, yoklama aralığı, isteğe bağlı Firebase URL.

## 5.11 `src/ui/tab_map.py` (kapalı bayrak)
`enable_map=true` olduğunda `app.py` tarafından **koşullu import** edilir. Folium + `streamlit_folium` ile risk haritası, Open-Meteo tahmini, `DualRiskEvaluatorService`, tarihsel arşiv ve çevrimdışı nötr telemetri kullanır. `enable_map=false` iken folium/streamlit-folium hiç import edilmez. Statik renk/HTML alanları eski koddan kalmıştır; üretim akışında kapalıdır.

## 5.12 `src/services/` (kapalı bayrak servisleri)
- `risk_service.py`: `DualRiskEvaluatorService.evaluate_dual_risk()` — çeşit eşiklerine göre Halkalı Leke (nem, 10–20 °C, yağış, yaprak ıslaklığı) ve Pas Akarı (sıcaklık, nem üst sınırı, yağış baskılama) kural motoru; risk skoru 0–100 ve `low/moderate/high/critical`. Çıktı dilinde **ilaç/doz yok**.
- `weather_service.py`: `WeatherServiceOrchestrator` — koordinat bazlı `(lat, lon)` 600 sn önbellekli Open-Meteo çağrısı; ağ hatasında güvenli fallback.
- `esp32_service.py`: `get_telemetry(simulate=False)` — Firebase REST JSON üzerinden saha istasyonu telemetrisi; `enable_esp32=false` iken çağrılmaz.
- `historical_archive_service.py`: geçmiş risk arşivi/filtreleme yardımcıları; harita kapalıyken kullanılmaz.
- `__init__.py`: boş paket işaretçisi.

---

## 5.13 v1/v2 arayüz sürümleri ve düzeltilmiş çekirdek

- Sidebar'daki **Arayüz sürümü** radyosu (`v1` varsayılan, `v2`) yalnızca Teşhis ekranını değiştirir; Rehber ve Ayarlar ortaktır.
- **v1** (`src/ui/tab_diagnosis.py`): raporun tarif ettiği sade tek-görsel akışı ve yaprak bazlı üçlü görünüm korunur.
- **v2** (`src/ui/tab_diagnosis_v2.py` + `src/ui/diagnosis_v2_helpers.py`): en fazla 5 fotoğraf, toplu analiz/ilerleme, sonuç kartı (olasılık çubukları, meta satırı, çoklu yaprak listesi), Boyalı/İzole görünüm geçişi, Teşhis'te hızlı hassas mod onay kutusu ve model durumu; `st.tabs` yok, dinamik HTML `safe_text()` ile kaçışlanır.
- **Çekirdek (`src/core/pipeline.py`)**: her yaprak `leaf | lesion | visual` birleşik maskesinin 8 px genişletilmiş bbox'ta `fill_mask_holes()` ile doldurulmasıyla izole edilir; lezyon güveni ve şiddet bu deliksiz maskeyle hesaplanır; `lesion_visual_mask` `leaf_mask` ile kesilmez. Füzyon şiddet eşiği rapordaki gibi **%0.50** olarak kalır (`_execute_efficientnet` değişmez).

## 6. `models/onnx/` — tek model kaynağı

| Dosya | Boyut | Sözleşme | SHA256 |
|---|---|---|---|
| `yolov8_zeytin_seg.onnx` | 46 MB | giriş `images (1,3,640,640)`; çıkış `output0 (1,38,8400)`, `output1 (1,32,160,160)`; sınıf `0=leaf, 1=lesion` | `2137c5d2c3be59e5df96eac11a3f93e63828c09590eaed1673e191d12dc47ad2` |
| `efficientnet_classifier.onnx` | 16 MB | giriş `input (batch,3,224,224)`; çıkış `logits (batch,3)` (**ham logits, Softmax yok**); sınıf `0=healthy, 1=mite, 2=peacock`; val_acc `0.9860` | `a0537254edd6efa7a312abe905fde6f1da54d7077f0c715d62df0268414eb870` |

`models/onnx/README.md` kaynak notebook'ları, eğitim verisi özetini (4.692 görselden 4.697 yaprak kırpımı, bbox `leaf + lesion` birleşik maskesi, siyah arka plan) ve sınıf sırasını belgeler. Çalışma zamanında SHA256 doğrulaması **yapılmaz**; hash'ler yalnızca kayıt amaçlıdır.

Yerelde bu iki dosya yoksa `ensure_models_downloaded()` bunları `JoQert/argon-bilig-olive-models` deposundan aynı adlarla `models/onnx/` içine indirir. Güncellemek için yeni ONNX'i aynı adla bu klasöre kopyalamak yeterlidir; `src/` veya `settings.yaml` değiştirilmez.

---

## 7. `training/colab/` — eğitim notebook ve scriptleri

`isolate_leaves.py`, `test_isolate_leaves.py`, `train_classification.py`, `test_train_classification.py`, `train_classification.ipynb`, `train_segmentation.ipynb`: Colab GPU eğitimi ve yaprak izolasyon yardımcıları. Uygulama tarafından **import edilmez**; yalnızca `models/onnx/` çıktılarının kökenini ve eğitim yöntemini belgeler. Eğitim ağacına dokunulmadı.

---

## 8. `training/data/` — eğitim verisi (gitignore)

~3,5 GB'lık sınıflandırma/segmentasyon veri ağacı (`classification/mite_0001_d1.jpg` gibi örnekler dahil). `.gitignore` ile dışlanır; repoya ve çalıştırılabilir dağıtıma girmez. ONNX smoke testi bu örnek görseli yalnızca **yerelde mevcutsa** kullanır, yoksa temiz skip eder.

---

## 9. `archive/ai_docs/`, `docs/` ve `validation/` — çalışma alanı

- `archive/ai_docs/`: eski tasarım (`uygulama-tasarimi.md`), uygulama planı (`uygulama-plani.md`), görev defteri/ledger (`sdd-ledger.md`), görev brief/report/diff dosyaları, spike/parite denemeleri (yerel arşiv, git dışı).
- `docs/`: yarışma raporu (`docs/rapor/`), **bu detaylı teknik rapor** (`docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`), kullanım rehberi (`docs/rehber/README.md`) ve tasarım/plan belgeleri (`docs/superpowers/`).
- `validation/`: harici görseller (`images/`), hata analizi scriptleri (`scripts/`) ve sonuçları (`results/`).

`docs/` ve `validation/` depoyla izlenir; `archive/` git dışındadır ve yerelde kalır.

---

## 10. Eski `seg/v2/`, `datasets/`, `external/`, `runs/` klasörleri

Eski rapordaki bu araştırma/veri/değerlendirme ağaçları bu repoda **yoktur**. Segmentasyon veri hazırlığı ve eğitimi Colab tarafında (`training/colab/`) yürütülür; sonuçlar `models/onnx/` içindeki iki ONNX dosyasına indirgenmiştir. Dolayısıyla eski raporun `seg/v2/`, `datasets/`, `external/`, `runs/`, `docs/results/` bölümleri güncel durumda geçersizdir.

---

## 11. Testler ve doğrulama

`src/tests/` altında **57 test** (unittest):

| Dosya | Koruduğu davranış |
|---|---|
| `test_config_manager.py` | YAML yükleme, `guidance_for()` ortak disclaimer, çeşit/ayar güncelleme |
| `test_models_dir.py` | `models_dir()` CWD-bağımsız olarak `<repo>/models/onnx` çözüyor |
| `test_import_no_side_effects.py` | `import core.pipeline` / `get_config()` import anında ONNX veya ağ çağrısı yapmıyor |
| `test_pipeline_multileaf.py` | NMS, çoklu yaprak, `select_primary_result`, füzyon, sözleşme |
| `test_risk_service.py` | İkili risk kural motoru, ilaç/doz içermeyen çıktı |
| `test_ui_contract.py` | Sidebar tek seviye menü, `st.tabs` yokluğu, bayrak gating, `safe_text()`, `chilling_hours` kalıcılığı, disclaimer fallback |
| `test_onnx_smoke.py` | Gerçek ONNX + örnek görsel varsa uçtan uca `diagnose()` sözleşmesi (`primary_index` dahil); varlık yoksa `@unittest.skipUnless` ile temiz skip |
| `test_leaf_detail.py` | Yaprak kırpımı, overlay ve siyah zemin izolasyon görünümleri |
| `test_diagnosis_session.py` | Teşhis sonucunun rerun ve yaprak değişiminde korunması (v1) |
| `test_ui_contract.py` | Sidebar/sürüm seçici sözleşmeleri, `safe_text()`, HTML kaçışı |
| `test_diagnosis_v2_helpers.py` | v2 olasılık çubukları, meta satırı, model durumu, izole/overlay görünümleri |
| `test_diagnosis_v2_app.py` | v2 sürüm seçici, 5 fotoğraf sınırı, bozuk yükleme, önbellek, hassas mod, temizleme |

**Doğrulama komutları ve sonuçları (2026-12-31):**
```bash
PYTHONPATH=src python -m unittest discover -s src/tests -q
# Ran 57 tests in ~1.8s — OK

bash -n run.sh                                   # OK
PYTHONPATH=src streamlit run src/app.py --server.headless true --server.port 8501
# Uvicorn/Streamlit hatasız başladı: http://localhost:8501
```
Gerçek ONNX duman çalıştırması (yerel `mite_0001_d1.jpg`): 1 yaprak, 1898 px lezyon, sınıf `mite` (logits argmax=1, güven ~%74).

> Not: kurulu Streamlit sürümü `use_container_width` için kullanımdan kaldırma uyarısı basıyor; çalışmayı bozmaz, ileride `width='stretch'` ile değiştirilebilir.

---

## 12. Özelliklerin kaynağı: nereden geldi, nasıl alındı?

| Özellik | Kaynak / nasıl elde edildi |
|---|---|
| Sınıflandırma sınıfları | Proje hedefi: `healthy / mite (Aceria oleae) / peacock (Spilocaea oleagina)`; ONNX sırası `0,1,2`. |
| Yeni segmentasyon modeli | Colab GPU eğitimi (`training/colab/train_segmentation.ipynb`), `yolov8_zeytin_seg.onnx`; giriş/çıkış eski üretim modeliyle birebir aynı. |
| Yeni sınıflandırıcı | Colab GPU eğitimi (`training/colab/train_classification.ipynb`), 4.692 görsel / 4.697 yaprak kırpımı, val_acc `0.9860`, ham logits. |
| ONNX runtime | PyTorch'u son kullanıcıdan kaldırmak; CPU (`onnxruntime`) ve ayrı GPU (`onnxruntime-gpu`) ortamları. |
| Model dağıtımı | Yerel `models/onnx/` tek kaynak; eksikse Hugging Face `JoQert/argon-bilig-olive-models`. |
| Hava verisi | Open-Meteo API (koordinat bazlı önbellek; harita kapalıyken çağrılmaz). |
| Harita | Folium + OSM/Esri tile (`enable_map=false`). |
| ESP32 şeması | Firebase REST JSON bekleyen telemetri katmanı (`enable_esp32=false`). |
| Kültürel önlem metinleri | `settings.yaml -> guidance`, ürün güvenlik kuralı: kimyasal yok, yönlendirme var. |
| Arayüz/UX kararları | `archive/ai_docs/uygulama-tasarimi.md` ve onaylı `uygulama-plani.md`; tek seviye sidebar, Test & Simülasyon kaldırma, sade Sistem durumu. |

---

## 13. Yapabildiklerimiz (çalışanlar)

- Sol sidebar `Teşhis / Rehber / Ayarlar` tek seviye gezinme; üst sekme yok.
- Yaprak görseli yükleme → YOLOv8-seg yaprak/lezyon maskesi → izolasyon → EfficientNet sınıflandırma → füzyon → birincil yaprak vurgulu sonuç.
- Çoklu yaprak algılama (NMS + alan sıralama + `max_leaves=5`) ve yaprak bazlı ayrı sınıflandırma.
- Görsel lezyon maskesi yaprak maskesiyle kesilmez; izolasyon/sınıflandırma deliksiz birleşik maskeyle yapılır. `balanced` / `sensitive` görsel hassasiyet tercihi kararı değiştirmez.
- Kültürel önlem + yönlendirme + **tek kısa uyarı**; ilaç/doz önerisi yok.
- Ayarlar: Sistem durumu, görünüm, düzenlenebilir rehber metinleri, çeşit ve biyolojik eşikler + `chilling_hours`, (bayrak açıksa) saha istasyonu.
- Kapalı bayraklar: harita ve ESP32 arayüzü/importu/ağ çağrıları görünmez.
- Yeni ONNX modelleri `models/onnx/` tek kaynağından, CWD-bağımsız ve lazy yüklenir.
- Dinamik HTML `safe_text()` ile kaçışlanır; `primary_index` sözleşmesi ve boş disclaimer fallback'i çalışır.
- 57 test geçiyor; Streamlit başlatılabiliyor; CPU/GPU bağımlılıkları ayrı.

---

## 14. Yapamadıklarımız / sınırlamalar / eksikler

### Model/ML sınırlamaları
- **Lezyon segmentasyonu sınırlı:** kırmızı maskeler yer yer eksik/fazla olabilir; `sensitive` modu daha çok yanlış kırmızı üretir.
- **Dal fotoğrafı / dağılım dışı veri:** tek yaprak kırpımıyla eğitim; karmaşık dal/k çoklu yaprak sahnelerinde doğruluk düşebilir.
- **Lezyon türü ayrımı segmentasyonla yapılmaz:** model “lezyon var” der; mite/peacock ayrımı sınıflandırıcı + füzyonla yapılır.
- **Yeni sınıflandırıcı saha doğrulaması:** val_acc `0.9860` eğitim/val dağılımında; bağımsız Bakanlık/dal görselleriyle yeniden ölçüm önerilir.

### Ürün/kapsam eksikleri
- Harita ve ESP32 gerçek saha entegrasyonu kapalı/doğrulanmamış.
- Kullanıcı hesabı, geçmiş kayıt DB, rapor export, mobil paketleme yok.
- SHA256 doğrulaması çalışma zamanında yok (kayıtlar `models/onnx/README.md` içinde).

### Operasyonel / kod kalitesi notları
- Lazy singleton'lar (`get_config`, `get_pipeline`, servis getter'ları) thread-safe kilit kullanmaz; Streamlit tek istek akışında sorun çıkarmaz ama çok iş parçacıklı sunucuda dikkat gerekir.
- `src/ui/tab_map.py` içindeki statik HTML renkleri `safe_text()` kapsamı dışındadır; modül kapalı bayrakla yüklenmez.
- `run.bat` içinde `src/app.py` yol ayracı `/` (Windows'ta genelde çalışır).
- Kurulu Streamlit sürümü `use_container_width` deprecation uyarısı verir.

---

## 15. Artılar ve eksiler

### Artılar
- **Tek model kaynağı** (`models/onnx/`) ve CWD-bağımsız yol çözümü: nereden çalıştırılırsa çalıştırılsın aynı modeller.
- **Lazy yükleme:** `import core.pipeline` yan etkisiz; ilk analizde model hazırlanır.
- **Sade, kararlı arayüz:** tek seviye menü, gereksiz debug/benchmark/telemetri metni yok.
- **Güvenlik:** `safe_text()` ile HTML enjeksiyonu kapandı; kapalı bayraklar fail-closed.
- **Dağıtım kolaylığı:** saf CPU / ayrı GPU requirements, başlatıcı betikler, 57 test.

### Eksiler
- Eğitim/veri ağacı (`training/colab`, `training/data`) repoda yerel kalır; model güncellemesi manuel ONNX kopyasına dayanır.
- Harita/ESP32 kodları korunmuş ama ürün dışı; bakım yükü düşük olsa da ölü kod riski var.
- Çalışma zamanı model bütünlük doğrulaması (hash) yok.

---

## 16. Güvenlik, lisans ve uyum notları

- **Kimyasal güvenlik:** hiçbir ekranda ilaç, etken madde veya doz önerisi yok; yalnızca kültürel önlem + tarım müdürlüğü/ziraat mühendisi yönlendirmesi + tek disclaimer.
- **HTML güvenliği:** `settings.yaml` üzerinden kullanıcı düzenlenebilir başlık/önlem/yönlendirme/uyarı metinleri `safe_text()` ile kaçışlanır.
- **Gizli bilgi:** GitHub erişim token'ı koda, config'e veya commit'e **yazılmamalıdır**; yalnızca push sırasında kimlik doğrulama için kullanılır (paylaşıldıysa sonrasında iptal/rotasyon önerilir).
- **Veri:** `training/data/` ve `archive/` gitignore ile repodan dışlanır; büyük binary ve yerel çalışma notları sızmaz. `docs/` ve `validation/` rapor kanıtı olarak depoda izlenir.

---

## 17. Çalıştırma, test ve bakım komutları

```bash
cd /path/to/Argon-Bilig

# CPU ortamı
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Çalıştırma (run.sh PYTHONPATH=src ayarlar)
./run.sh
# veya elle:
PYTHONPATH=src streamlit run src/app.py

# Testler
PYTHONPATH=src python -m unittest discover -s src/tests -q

# Ayrı GPU ortamı
python -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install -r requirements-gpu.txt
PYTHONPATH=src streamlit run src/app.py

# Model kayıtlarını görmek
cat models/onnx/README.md
```

Streamlit için kısa günlük kullanım notları: [`docs/rehber/README.md`](../rehber/README.md).

---

## 18. Sonraki adımlar

1. Yeni sınıflandırıcıyı bağımsız saha/dal görselleriyle değerlendirip `fusion_lesion_conf` / `fusion_severity_ratio` eşiklerini gerekiyorsa yeniden kalibre et.
2. `use_container_width` → `width='stretch'` geçişini planla (Streamlit güncel sürümleri).
3. İstersen `run.bat` yol ayracını `src\app.py` yap, lazy singleton'lara kilitleme ekle.
4. Harita/ESP32 ürüne alınacaksa önce bayrakları açıp gerçek saha verisiyle uçtan uca doğrula; aksi halde `tab_map.py` ve ilgili servisleri zamanla sadeleştir.
5. Model güncellemelerinde `models/onnx/README.md` SHA256 kayıtlarını yenile; çalışma zamanı doğrulaması istenirse ayrıca değerlendir.

---

## Ek A — Hızlı “neden bu karar alındı?” listesi

- **`src/` kökü:** eski paket adları korunur; tek satır `PYTHONPATH=src` yeterli.
- **`models/onnx` tek kaynak:** eski `app/models/` kopyalarıyla karışıklık olmasın; `models_dir()` CWD'den bağımsız.
- **Lazy yükleme:** sayfa açılışı hızlı, import testi yan etkisiz.
- **Ham logits → softmax uygulamada:** ONNX sözleşmesi eğitim çıktısıyla birebir; füzyon yüzde olasılıklar üzerinden yapılır.
- **`primary_index`:** çoklu yaprakta overlay vurgusu en riskli yaprak olsun.
- **`safe_text()`:** ayarlardan düzenlenebilir metinler HTML enjeksiyonu üretmesin.
- **Tek seviye sidebar / `st.tabs` yok:** kullanıcı kararıyla sade menü.
- **Test & Simülasyon kaldırıldı:** ürün akışında yerine sade Sistem durumu özeti.
- **Ayrı CPU/GPU requirements:** `onnxruntime` ve `onnxruntime-gpu` çakışmaz.
- **`archive/`, `training/data/` gitignore:** yerel arşiv ve büyük veri repoya gitmesin; `docs/` ve `validation/` raporla birlikte izlenir.

## Ek B — Dosya envanteri

### Çalışan uygulama (Git'e girer)
- `src/app.py` — giriş, sidebar gezinme, lazy cache, bayrak gating.
- `src/config/settings.yaml`, `src/config/config_manager.py` — ayarlar, bilgi bankası, `models_dir()`.
- `src/core/pipeline.py`, `src/core/cv_engine.py`, `src/core/selection.py`, `src/core/model_downloader.py` — çıkarım hattı.
- `src/services/risk_service.py`, `weather_service.py`, `esp32_service.py`, `historical_archive_service.py`, `__init__.py` — dış veri/kural servisleri.
- `src/ui/styles.py`, `tab_diagnosis.py`, `tab_settings.py`, `tab_map.py` (kapalı), `__init__.py` — arayüz.
- `src/tests/*.py` — 57 test.
- `models/onnx/yolov8_zeytin_seg.onnx`, `efficientnet_classifier.onnx`, `README.md` — tek model kaynağı.
- `README.md`, `requirements.txt`, `requirements-gpu.txt`, `run.sh`, `run.bat`, `.gitignore`.

### Kaynak / çalışma alanı (Git'e girmez veya uygulama import etmez)
- `training/colab/*` — eğitim notebook/scriptleri (depoda, import edilmez).
- `training/data/*` — eğitim verisi (gitignore).
- `archive/*` — eski tasarım/plan/ledger/inceleme, web prototipi ve ara çıktılar (gitignore).
- `docs/rapor/*`, `docs/teknik/*`, `docs/rehber/*`, `validation/*` — rapor, şekiller, doğrulama kanıtları (depoda izlenir).
