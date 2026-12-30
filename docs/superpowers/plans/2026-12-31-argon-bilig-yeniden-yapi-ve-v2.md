# Argon-Bilig Yeniden Yapı ve v1/v2 Arayüz Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dağınık `OLD/` çalışma alanını rapor eksenli yeni klasör ağacına taşımak, çıkarım hattını `deneme/index.html`'deki deliksiz/birleşik maske mantığıyla rapor uyumlu hâle getirmek ve Streamlit uygulamasına seçilebilir `v1` (rapor düzeni) + `v2` (gelişmiş görünüm) arayüzleri eklemek.

**Architecture:** Yeni kök bir git deposudur (`main`); `src/` ve `models/onnx/` yerinde kalır, veri `training/`, doğrulama `validation/`, belgeler `docs/`, tarihsel dosyalar `archive/` altına gider. Çıkarım çekirdeği tek ve ortaktır; v1 mevcut `tab_diagnosis.py`, v2 yeni `tab_diagnosis_v2.py` + `diagnosis_v2_helpers.py` modülleridir. Sidebar'daki `Arayüz sürümü` radyosu v1/v2'yi seçer.

**Tech Stack:** Python 3.11+ (mevcut `.venv` 3.14), Streamlit, onnxruntime, OpenCV (`opencv-python-headless`), numpy, PyYAML, unittest + `streamlit.testing.v1.AppTest`.

**Spec:** `docs/superpowers/specs/2026-12-31-argon-bilig-yeniden-yapi-ve-v2-design.md`

## Global Constraints

- Rapor PDF'i (`docs/rapor/Argon-Bilig_2204-A Proje Raporu.pdf`) asla değiştirilmez.
- Yeni bağımlılık eklenmez; `requirements.txt` / `requirements-gpu.txt` aynı kalır.
- `src/` ve `models/onnx/` konumu değişmez; `PYTHONPATH=src` ve `settings.yaml` içindeki `local_dir: "../models/onnx"` korunur.
- `training/data/` (~3,5 GB), `archive/` ve `.venv*` git'e girmez; `.gitignore` bunları dışlar. `OLD/` geçiş süresince ignore'da kalır.
- `training/data/` ve `archive/` fiziksel olarak yeni ağaçta yer alır (taşınır, kopyalanmaz).
- Füzyon şiddet eşiği `fusion_severity_ratio: 0.50` (yüzde) olarak kalır; `_execute_efficientnet` içindeki füzyon koşulu değiştirilmez. HTML'deki `* 100` (%50) hatası taşınmaz.
- v1 (`src/ui/tab_diagnosis.py`) davranışı ve tasarımı değişmez; sadece ortak çekirdek düzelir.
- v2 en fazla 5 fotoğraf; `st.tabs` yok; tüm dinamik HTML `safe_text()` ile kaçışlanır; ortak sorumluluk reddi metni korunur.
- Arayüz sürümü varsayılanı `v1`; seçici etiketi `"Arayüz sürümü"`, seçenekler `"v1"` / `"v2"`, görünen adlar `"v1 — Rapor düzeni"` / `"v2 — Gelişmiş görünüm"`.
- Her commit öncesi `git status --short` kontrol edilir; yalnızca o görevin dosyaları commit edilir.

## Review Focus

1. **Yaprak maskesi içindeki lezyon deliği:** Birleşik maske + `fill_mask_holes` deliği kapatmalı, lezyon güveni ve şiddet bu deliksiz maskeyle hesaplanmalı (Task 3 testleri).
2. **Yaprak dışına taşan görsel lezyon maskesi:** `lesion_visual_mask` `leaf_mask` ile kesilmemeli (Task 3 testi).
3. **5'ten fazla / bozuk fotoğraf yükleme (v2):** Uyarı verilip analiz engellenmeli, çökme olmamalı (Task 5 testi).
4. **v2'de görünüm/hassas mod değişimi ve rerun:** Görünüm değişimi yeniden çıkarım tetiklememeli; hassas mod değişimi yeni anahtarla yeniden analiz istemeli; önbellek dosya+moda göre çalışmalı (Task 5 testleri).
5. **Yol bağımlılıkları:** Yeni ağaçta testler `training/data/...` ve `validation/images/...` yollarını CWD'den bağımsız bulmalı; kalan stale `models/data`, `docs/Görseller`, `/home/joqert/Projects` referansı olmamalı (Task 1-2 doğrulamaları).

---

### Task 1: Yeni klasör ağacını kur, dosyaları taşı, git tabanını oluştur

**Files:**
- Create: `models/onnx/`, `training/colab/`, `training/data/{raw,segmentation,classification,selected,archives}/`, `validation/{images,scripts,results}/`, `docs/{rapor/figures,teknik,rehber}/`, `archive/{ai_docs,prototype_web,diagrams,old_docs,rapor-ureticileri}/`
- Move: `OLD/Argon-Bilig/*` ve `OLD/deneme/*` → hedef ağaç (aşağıdaki komutlar)
- Modify: `.gitignore`, `src/tests/test_onnx_smoke.py`, `src/config/settings.yaml`

**Interfaces:**
- Consumes: yok (ilk görev).
- Produces: yeni ağaç; `.venv`; `src/tests/test_onnx_smoke.py` içindeki `SAMPLE = Path(__file__).resolve().parents[2] / "training/data/classification/mite_0001_d1.jpg"`; `src/config/settings.yaml` yorumlu hâl + `ui.lesion_visual_mode: sensitive`.

- [ ] **Step 1: Dizinleri oluştur ve dosyaları taşı**

```bash
mkdir -p models/onnx training/colab training/data/{raw,segmentation,classification,selected,archives} \
  validation/{images,scripts,results} docs/{rapor/figures,teknik,rehber} \
  archive/{ai_docs,prototype_web,diagrams,old_docs,rapor-ureticileri}

mv "Argon-Bilig_2204-A Proje Raporu.pdf" docs/rapor/
mv OLD/Argon-Bilig/README.md OLD/Argon-Bilig/requirements.txt OLD/Argon-Bilig/requirements-gpu.txt \
   OLD/Argon-Bilig/run.sh OLD/Argon-Bilig/run.bat .
mv OLD/Argon-Bilig/src ./src
mv OLD/Argon-Bilig/models/onnx/* models/onnx/
mv OLD/Argon-Bilig/models/colab/* training/colab/
mv OLD/Argon-Bilig/models/data/datasets/archives/* training/data/raw/
mv OLD/Argon-Bilig/models/data/segmentation training/data/
mv OLD/Argon-Bilig/models/data/classification training/data/
mv OLD/Argon-Bilig/models/data/datasets/selected/* training/data/selected/
mv OLD/Argon-Bilig/models/data/*.zip training/data/archives/

mv OLD/Argon-Bilig/docs/Görseller/*.jpeg validation/images/
mv OLD/Argon-Bilig/AI_docs/hata_analizi_calistir.py OLD/Argon-Bilig/AI_docs/hata_analizi_docx.py \
   OLD/Argon-Bilig/AI_docs/hata_analizi_gorsel.py validation/scripts/
mv OLD/Argon-Bilig/AI_docs/hata_analizi_sonuclari.json validation/results/
mv OLD/Argon-Bilig/docs/Argon_Bilig_Hata_Analizi.docx validation/results/
mv OLD/Argon-Bilig/docs/PROJE_DETAYLI_TEKNIK_RAPOR.md docs/teknik/
mv OLD/Argon-Bilig/docs/README.md docs/rehber/README.md

mv OLD/Argon-Bilig/docs/Şekil\ 1* docs/rapor/figures/sekil_1_cikarim_hatti.png
mv OLD/Argon-Bilig/docs/Şekil\ 2* docs/rapor/figures/sekil_2_teshis_ekrani.png
mv OLD/Argon-Bilig/docs/Şekil\ 3* docs/rapor/figures/sekil_3_ayarlar_arayuzu.png
mv OLD/Argon-Bilig/docs/1_Şekil\ 4* docs/rapor/figures/sekil_4a.png
mv OLD/Argon-Bilig/docs/2_Şekil\ 4* docs/rapor/figures/sekil_4b.png
mv OLD/Argon-Bilig/docs/Sekil_2.png OLD/Argon-Bilig/docs/Sekil_2_teşhis.png \
   OLD/Argon-Bilig/docs/Sekil_3_ayarlar_arayuzu.png OLD/Argon-Bilig/docs/Screenshot_*.png \
   OLD/Argon-Bilig/docs/sonuçlar.jpg archive/old_docs/

mv OLD/Argon-Bilig/cizim.html archive/diagrams/
mv OLD/Argon-Bilig/AI_docs/make_sekil2.py OLD/Argon-Bilig/AI_docs/html_cikti_gorselleri.py archive/rapor-ureticileri/
mv OLD/Argon-Bilig/AI_docs/* archive/ai_docs/
mv OLD/deneme/index.html OLD/deneme/README.md archive/prototype_web/

find src training validation -name __pycache__ -type d -prune -exec rm -rf {} +
rm -rf archive/ai_docs/__pycache__
```

- [ ] **Step 2: `.gitignore` yaz**

```gitignore
.venv/
.venv-gpu/
__pycache__/
*.pyc
training/data/
archive/
OLD/
```

- [ ] **Step 3: `settings.yaml`'ı yorumlu sürüme döndür, kullanıcı tercihini koru**

```bash
git -C OLD/Argon-Bilig show HEAD:src/config/settings.yaml > src/config/settings.yaml
cat >> src/config/settings.yaml <<'EOF'

# Arayüz tercihleri
ui:
  lesion_visual_mode: sensitive
EOF
```

- [ ] **Step 4: Smoke örnek yolunu yeni ağaca güncelle**

`src/tests/test_onnx_smoke.py` içinde:

```python
SAMPLE = Path(__file__).resolve().parents[2] / "training/data/classification/mite_0001_d1.jpg"
```

- [ ] **Step 5: Yeni `.venv` kur ve testleri çalıştır**

Run:
```bash
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q
```
Expected: `Ran 41 tests ... OK`; `test_onnx_smoke` skip edilmemiş olmalı (`.venv/bin/python -m unittest src.tests.test_onnx_smoke -v` → `ok`).

- [ ] **Step 6: Commit**

```bash
git add -A
git status --short
git commit -m "Proje dosyalarini rapor eksenli yeni klasor agacina tasi"
```
Expected: `training/data/`, `archive/`, `OLD/`, `.venv/` commit'e girmez; `git status --short` commit sonrası boş.

---

### Task 2: Doküman ve yardımcı script yollarını yeni ağaca uyarla

**Files:**
- Modify: `README.md`, `docs/rehber/README.md`, `docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`, `models/onnx/README.md`
- Modify: `training/colab/isolate_leaves.py`, `training/colab/train_segmentation.ipynb`, `training/colab/train_classification.ipynb`
- Modify: `validation/scripts/hata_analizi_calistir.py`, `validation/scripts/hata_analizi_docx.py`, `validation/scripts/hata_analizi_gorsel.py`

**Interfaces:**
- Consumes: Task 1 ağacı (`training/data/...`, `validation/images/...`, `docs/rapor/figures/...`, `archive/ai_docs/...`).
- Produces: stale yol referansı kalmamış belgeler; `validation/scripts` içinde `ROOT = Path(__file__).resolve().parents[2]`; `isolate_leaves.py` sabitleri.

- [ ] **Step 1: `training/colab/isolate_leaves.py` sabitlerini güncelle**

```python
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP_ROOT = ROOT
DEFAULT_ONNX = ROOT / "models/onnx/yolov8_zeytin_seg.onnx"
DEFAULT_MANIFEST = ROOT / "training/data/selected/classification/classification_manifest.csv"
DEFAULT_OUT = ROOT / "training/data/classification"
```

- [ ] **Step 2: Notebook ve README yollarını değiştir**

- `training/colab/train_segmentation.ipynb`, `training/colab/train_classification.ipynb`: tüm `models/data/` metinlerini `training/data/` yap.
- `models/onnx/README.md`: `../colab/` → `../../training/colab/`; `models/data/classification` → `training/data/classification`.
- `README.md`: `models/data` → `training/data`, `models/colab` → `training/colab`; `docs/` bağlantılarını yeni yollara çevir.
- `docs/rehber/README.md`: `cd /home/joqert/Projects/Argon-Bilig` → `cd /path/to/Argon-Bilig`; `docs/PROJE_DETAYLI_TEKNIK_RAPOR.md` linki `../teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`; `models/data` / `docs/Görseller` geçen yerleri `training/data` / `validation/images` yap; "bu klasör Git'e girmez" ifadesini kaldır (belgeler artık izleniyor).
- `docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`: klasör ağacı ve dosya tablosunu yeni ağaca göre güncelle (`models/data` → `training/data`, `models/colab` → `training/colab`, `docs/Görseller` → `validation/images`, `AI_docs/` → `archive/ai_docs/`); raporun tarihsel commit/ölçüm anlatımı korunur, başa "2026-12-31 klasör taşıma notu" eklenir.

- [ ] **Step 3: `validation/scripts` yol sabitlerini güncelle**

`hata_analizi_calistir.py`:
```python
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation" / "results" / "hata_analizi_sonuclari.json"
```
ve `sys.path.insert(0, str(ROOT / "src"))`; görsel globu `ROOT / "validation" / "images"`.

`hata_analizi_docx.py`:
```python
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "validation" / "results" / "Argon_Bilig_Hata_Analizi.docx"
BACKUP = ROOT / "archive" / "ai_docs" / "Argon_Bilig_Hata_Analizi_original.docx"
RESULTS = ROOT / "validation" / "results" / "hata_analizi_sonuclari.json"
IMAGES = [
    (ROOT / "validation" / "results" / "Hata_Analizi_Ornek_1.png", "Örnek 1 — saglikli_01.jpeg: gölge/kenar lezyon işareti, füzyon P → H"),
    (ROOT / "validation" / "results" / "Hata_Analizi_Ornek_2.png", "Örnek 2 — saglikli_10.jpeg: füzyondan önce de yanlış (P), füzyon sonrası H"),
]
```

`hata_analizi_gorsel.py`:
```python
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    ("saglikli_01.jpeg", ROOT / "validation" / "results" / "Hata_Analizi_Ornek_1.png", "Örnek 1 — Füzyonda P→H değişen yaprak (saglikli_01.jpeg)"),
    ("saglikli_10.jpeg", ROOT / "validation" / "results" / "Hata_Analizi_Ornek_2.png", "Örnek 2 — Füzyon öncesinde de yanlış (saglikli_10.jpeg)"),
]
```
ve görsel okuma yolu `ROOT / "validation" / "images" / filename`.

- [ ] **Step 4: Stale yol kalmadığını doğrula**

Run:
```bash
grep -rnE "/home/joqert/Projects|AI_docs|docs/Görseller|models/(data|colab)" \
  README.md docs/rehber docs/teknik models/onnx/README.md training/colab validation/scripts src || true
PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q
```
Expected: grep çıktısı boş; `Ran 41 tests ... OK`. (Rapor PDF'i taranmaz.)

- [ ] **Step 5: Commit**

```bash
git add README.md docs/rehber docs/teknik models/onnx/README.md training/colab validation/scripts
git commit -m "Dokuman ve script yollarini yeni klasor agacina uyarla"
```

---

### Task 3: Çekirdek çıkarımı HTML paritesine getir (deliksiz birleşik maske, kesilmeyen görsel lezyon)

**Files:**
- Modify: `src/core/pipeline.py`
- Test: `src/tests/test_pipeline_multileaf.py`

**Interfaces:**
- Consumes: `core.cv_engine.fill_mask_holes`, mevcut `_parse_yolo_output`, `_classify_leaves`.
- Produces: `_parse_yolo_output` çıktısında her `leaf["mask"]` deliksiz birleşik maskedir; `leaf_mask` bunların birleşimidir; `leaf["lesion_confidence"]` deliksiz maske çakışmasıyla hesaplanır; `lesion_visual_mask` `leaf_mask` ile kesilmez; `_classify_leaves` aynı `leaf["mask"]` ile izole eder ve şiddeti yüzde döndürür. `diagnose()` anahtarları değişmez.

- [ ] **Step 1: Mevcut kesme testini yeni davranışa çevir ve yeni testleri yaz**

`src/tests/test_pipeline_multileaf.py` içinde:

1) `test_visual_lesion_mask_is_clipped_to_leaf_area` adını `test_visual_lesion_mask_is_not_clipped_by_leaf_mask` yap; son iki satırı şu beklentiyle değiştir:
```python
outside_leaf = cv2.bitwise_and(
    out["lesion_visual_mask"], cv2.bitwise_not(out["leaf_mask"])
)
self.assertEqual(int(out["lesion_visual_mask"].max()), 255)
self.assertGreater(int(outside_leaf.max()), 0)
```

2) Aynı sınıfa iki test ekle (mevcut `meta` sözlüğünü kullan):
```python
def test_leaf_mask_fills_lesion_hole_and_lesion_confidence(self):
    proto = np.zeros((32, 160, 160), np.float32)
    box = np.zeros((38, 2), np.float32)
    proto[0, 20:60, 20:60] = 10.0
    proto[0, 35:45, 35:45] = 0.0          # yaprak maskesinde delik
    proto[1, 35:45, 35:45] = 10.0         # delik lezyon maskesiyle dolu
    box[4, 0] = 0.9                        # yaprak adayı
    box[0:4, 0] = (160, 160, 160, 160)
    box[6, 0] = 10.0
    box[5, 1] = 0.9                        # lezyon adayı
    box[0:4, 1] = (160, 160, 160, 160)
    box[7, 1] = 10.0
    p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
    meta = {
        "orig_w": 160, "orig_h": 160, "scaled_w": 640, "scaled_h": 640,
        "pad_x": 0, "pad_y": 0, "scale": 4.0, "target_size": 640,
    }
    out = p._parse_yolo_output([box[None], proto[None]], meta)
    leaf = out["leaves"][0]
    self.assertEqual(int(leaf["mask"][40, 40]), 255)
    self.assertEqual(int(out["lesion_mask"][40, 40]), 255)
    self.assertEqual(leaf["lesion_confidence"], 90.0)
```

3) Yeni bir `TestClassifyFilledMask(unittest.TestCase)` sınıfı ekle:
```python
class TestClassifyFilledMask(unittest.TestCase):
    def test_isolated_crop_keeps_lesion_and_severity_uses_filled_mask(self):
        image = np.full((20, 20, 3), (40, 160, 40), np.uint8)
        image[8:12, 8:12] = (30, 30, 220)
        mask = np.zeros((20, 20), np.uint8)
        mask[2:18, 2:18] = 255
        lesion = np.zeros((20, 20), np.uint8)
        lesion[8:12, 8:12] = 255
        yolo_res = {
            "leaves": [{"index": 1, "bbox": (0, 0, 20, 20), "mask": mask,
                        "lesion_confidence": 90.0}],
            "lesion_mask": lesion,
        }
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        captured = {}
        def fake_eff(isolated, leaf_yolo):
            captured["isolated"] = isolated
            captured["yolo"] = leaf_yolo
            return {"type": "peacock", "confidence": 99.0, "disease": "H",
                    "guidance": {}, "probabilities": {}}
        p._execute_efficientnet = fake_eff
        results = p._classify_leaves(image, yolo_res)
        self.assertEqual(results[0]["severity"], 4.0)  # 16 / 400 * 100
        self.assertTrue(np.array_equal(captured["isolated"][10, 10], image[10, 10]))
        self.assertTrue(np.all(captured["isolated"][0, 0] == 0))
        self.assertEqual(captured["yolo"]["lesion_confidence"], 90.0)
```

- [ ] **Step 2: Testleri çalıştır, kırmızıyı gör**

Run: `PYTHONPATH=src .venv/bin/python -m unittest src.tests.test_pipeline_multileaf -v`
Expected: yeni testler FAIL (delik kapanmıyor / dış lezyon kesiliyor).

- [ ] **Step 3: `pipeline.py` uygula**

- Import satırına `fill_mask_holes` ekle (`from core.cv_engine import (..., fill_mask_holes, ...)`).
- `_parse_yolo_output` akışını şu sıraya getir:
  1. `leaves` ham maskelerle oluşturulur (mevcut kod).
  2. `lesion_mask` (adaylar `> lesion_th`) ve `lesion_visual_mask` (adaylar `> lesion_scan_th`) ayrı ayrı birleştirilir; `lesion_visual_mask = cv2.bitwise_and(lesion_visual_mask, leaf_mask)` satırı **silinir**.
  3. Her yaprak için deliksiz birleşik maske (pad = 8):
     ```python
     leaf_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
     for leaf in leaves:
         lx, ly, lw, lh = leaf["bbox"]
         x0, y0 = max(0, lx - 8), max(0, ly - 8)
         x1, y1 = min(orig_w, lx + lw + 8), min(orig_h, ly + lh + 8)
         local = np.zeros((orig_h, orig_w), dtype=np.uint8)
         local[y0:y1, x0:x1] = (
             leaf["mask"][y0:y1, x0:x1]
             | lesion_mask[y0:y1, x0:x1]
             | lesion_visual_mask[y0:y1, x0:x1]
         )
         filled = fill_mask_holes(local)
         leaf["mask"] = filled
         leaf["area"] = float(cv2.countNonZero(filled))
         leaf_mask = cv2.bitwise_or(leaf_mask, filled)
     ```
  4. Lezyon güveni döngüsü bu deliksiz maskelerle (yukarıdaki bloktan **sonra**) çalışır; eşik karşılaştırması `round(score * 100, 1)` olarak kalır.
  5. Üst düzey şiddet için:
     ```python
     lesion_in_leaf = cv2.bitwise_and(lesion_mask, leaf_mask)
     lesion_poly, lesion_area = (
         extract_polygon_and_area(lesion_in_leaf) if has_lesion else ([], 0.0)
     )
     ```
     `leaf_poly, leaf_area = extract_polygon_and_area(leaf_mask)` aynı kalır.
  6. `_classify_leaves` mevcut hâliyle `leaf["mask"]` kullanmaya devam eder (artık deliksiz); docstring'ine "deliksiz birleşik maske" notu eklenir. `_execute_efficientnet` **değiştirilmez** (füzyon eşiği 0.50).

- [ ] **Step 4: Testleri doğrula**

Run:
```bash
PYTHONPATH=src .venv/bin/python -m unittest src.tests.test_pipeline_multileaf -v
PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q
```
Expected: hepsi PASS (`Ran 43 tests ... OK`).

- [ ] **Step 5: Commit**

```bash
git add src/core/pipeline.py src/tests/test_pipeline_multileaf.py
git commit -m "Cikarim hattini deliksiz birlesik maske ve kesilmeyen lezyon maskesiyle rapora uyarla"
```

---

### Task 4: v2 saf yardımcı modülü

**Files:**
- Create: `src/ui/diagnosis_v2_helpers.py`, `src/tests/test_diagnosis_v2_helpers.py`

**Interfaces:**
- Consumes: `core.cv_engine.draw_diagnosis_overlay`, `core.cv_engine.isolate_background`, `ui.styles.safe_text`, `ConfigManager`.
- Produces:
  - `MAX_PHOTOS: int = 5`
  - `MAX_PHOTOS_WARNING = "En fazla 5 fotoğraf analiz edilebilir. Lütfen fazla fotoğrafları kaldırın."`
  - `def default_visual_mode(cfg) -> str` → `"sensitive"` veya `"balanced"`
  - `def model_status_label(cfg, pipeline) -> str`
  - `def render_probability_bars(probabilities: dict[str, float]) -> str`
  - `def render_meta_line(result: dict) -> str`
  - `def render_isolated_view(image_bgr: np.ndarray, leaves: list[dict]) -> np.ndarray`
  - `def render_overlay_view(image_bgr: np.ndarray, result: dict) -> np.ndarray`

- [ ] **Step 1: Testleri yaz**

`src/tests/test_diagnosis_v2_helpers.py`:
```python
import unittest
import numpy as np
from config.config_manager import get_config
from core.pipeline import OliveDiagnosisPipeline
from ui.diagnosis_v2_helpers import (
    MAX_PHOTOS, MAX_PHOTOS_WARNING, default_visual_mode, model_status_label,
    render_isolated_view, render_meta_line, render_overlay_view, render_probability_bars,
)


class TestDiagnosisV2Helpers(unittest.TestCase):
    def test_constants_and_default_visual_mode(self):
        self.assertEqual(MAX_PHOTOS, 5)
        self.assertIn("En fazla 5 fotoğraf", MAX_PHOTOS_WARNING)
        cfg = get_config()
        self.assertEqual(default_visual_mode(cfg),
                         "sensitive" if cfg.config.get("ui", {}).get("lesion_visual_mode") == "sensitive" else "balanced")

    def test_model_status_label(self):
        cfg = get_config()
        p = OliveDiagnosisPipeline.__new__(OliveDiagnosisPipeline)
        p.yolo_session = None
        p.classifier_session = None
        self.assertEqual(model_status_label(cfg, p), "Modeller ilk analizde yüklenecek")
        p.yolo_session = object()
        p.classifier_session = object()
        self.assertEqual(model_status_label(cfg, p), "Modeller hazır")

    def test_probability_bars_content_and_clamping(self):
        html = render_probability_bars({"healthy": 0.1, "mite": 0.2, "peacock": 99.7})
        for text in ("Sağlıklı", "Pas Akarı", "Halkalı Leke", "%0.1", "%0.2", "%99.7"):
            self.assertIn(text, html)
        clamped = render_probability_bars({"healthy": -5, "mite": 150, "peacock": 0})
        self.assertIn("%0.0", clamped)
        self.assertIn("%100.0", clamped)

    def test_meta_line(self):
        result = {"severity": 0.5, "leaf_confidence": 90.0, "detected_leaf_count": 2}
        line = render_meta_line(result)
        self.assertIn("Lezyon oranı: %0.5", line)
        self.assertIn("Yaprak güveni: %90.0", line)
        self.assertIn("Tespit edilen yaprak: 2", line)

    def test_isolated_view_full_frame_black_background(self):
        img = np.full((20, 20, 3), (40, 160, 40), np.uint8)
        img[9:11, 9:11] = (30, 30, 220)
        mask = np.zeros((20, 20), np.uint8)
        mask[5:15, 5:15] = 255
        out = render_isolated_view(img, [{"index": 1, "mask": mask}])
        self.assertTrue(np.all(out[0, 0] == 0))
        self.assertTrue(np.array_equal(out[10, 10], img[10, 10]))
        self.assertTrue(np.all(render_isolated_view(img, []) == 0))

    def test_overlay_view_uses_visual_lesion_mask(self):
        img = np.full((20, 20, 3), 255, np.uint8)
        mask = np.zeros((20, 20), np.uint8)
        mask[2:18, 2:18] = 255
        lesion = np.zeros((20, 20), np.uint8)
        lesion[8:12, 8:12] = 255
        result = {
            "leaves": [{"index": 1, "bbox": (2, 2, 16, 16), "mask": mask}],
            "lesion_visual_mask": lesion, "lesion_mask": np.zeros((20, 20), np.uint8),
            "primary_index": 1,
        }
        out = render_overlay_view(img, result)
        self.assertEqual(out.shape, img.shape)
        self.assertFalse(np.array_equal(out, img))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Testleri çalıştır, kırmızıyı gör**

Run: `PYTHONPATH=src .venv/bin/python -m unittest src.tests.test_diagnosis_v2_helpers -v`
Expected: FAIL / ImportError (`ui.diagnosis_v2_helpers` yok).

- [ ] **Step 3: `src/ui/diagnosis_v2_helpers.py` yaz**

```python
"""v2 teşhis ekranının saf yardımcıları (HTML özelliklerinin Streamlit karşılığı)."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.cv_engine import draw_diagnosis_overlay, isolate_background
from ui.styles import safe_text

MAX_PHOTOS = 5
MAX_PHOTOS_WARNING = "En fazla 5 fotoğraf analiz edilebilir. Lütfen fazla fotoğrafları kaldırın."
_LABELS = {"healthy": "Sağlıklı", "mite": "Pas Akarı", "peacock": "Halkalı Leke"}
_COLORS = {"healthy": "#22c55e", "mite": "#f59e0b", "peacock": "#ef4444"}


def default_visual_mode(cfg) -> str:
    mode = (cfg.config.get("ui", {}) or {}).get("lesion_visual_mode", "balanced")
    return "sensitive" if mode == "sensitive" else "balanced"


def model_status_label(cfg, pipeline) -> str:
    if pipeline is not None and getattr(pipeline, "yolo_session", None) is not None and getattr(pipeline, "classifier_session", None) is not None:
        return "Modeller hazır"
    hf = cfg.huggingface_config
    models_dir = cfg.models_dir()
    yolo = models_dir / hf.get("yolo_filename", "yolov8_zeytin_seg.onnx")
    clf = models_dir / hf.get("classifier_filename", "efficientnet_classifier.onnx")
    if not (yolo.exists() and clf.exists()):
        return "Model dosyaları eksik"
    return "Modeller ilk analizde yüklenecek"


def render_probability_bars(probabilities: dict[str, float]) -> str:
    rows = []
    for key in ("healthy", "mite", "peacock"):
        try:
            value = max(0.0, min(100.0, float(probabilities.get(key, 0.0))))
        except (TypeError, ValueError):
            value = 0.0
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">'
            f'<span class="muted" style="width:90px;">{safe_text(_LABELS[key])}</span>'
            f'<div style="flex:1;background:#1e293b;border-radius:4px;height:10px;overflow:hidden;">'
            f'<div style="width:{value:.1f}%;background:{_COLORS[key]};height:100%;"></div></div>'
            f'<span class="muted" style="width:52px;text-align:right;">%{value:.1f}</span></div>'
        )
    return "".join(rows)


def render_meta_line(result: dict) -> str:
    severity = float(result.get("severity", 0.0))
    leaf_conf = float(result.get("leaf_confidence", 0.0))
    count = int(result.get("detected_leaf_count", len(result.get("leaves", []) or [])))
    return (
        f"Lezyon oranı: %{severity:.1f} · Yaprak güveni: %{leaf_conf:.1f} · "
        f"Tespit edilen yaprak: {count}"
    )


def render_isolated_view(image_bgr: np.ndarray, leaves: list[dict[str, Any]]) -> np.ndarray:
    black = np.zeros_like(image_bgr)
    if not leaves:
        return black
    mask = leaves[0].get("mask")
    if mask is None:
        return black
    return isolate_background(image_bgr, mask, bg_color=(0, 0, 0))


def render_overlay_view(image_bgr: np.ndarray, result: dict[str, Any]) -> np.ndarray:
    lesion = result.get("lesion_visual_mask")
    if lesion is None:
        lesion = result.get("lesion_mask")
    return draw_diagnosis_overlay(
        image_bgr,
        result.get("leaves", []) or [],
        lesion,
        primary_index=int(result.get("primary_index", 0)),
    )
```

- [ ] **Step 4: Testleri doğrula**

Run: `PYTHONPATH=src .venv/bin/python -m unittest src.tests.test_diagnosis_v2_helpers -v`
Expected: hepsi PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ui/diagnosis_v2_helpers.py src/tests/test_diagnosis_v2_helpers.py
git commit -m "v2 teshis ekrani icin saf yardimci modul ve testlerini ekle"
```

---

### Task 5: v2 arayüzü, sürüm seçici ve uygulama testleri

**Files:**
- Create: `src/ui/tab_diagnosis_v2.py`, `src/tests/test_diagnosis_v2_app.py`
- Modify: `src/app.py`, `src/tests/test_ui_contract.py`, `src/tests/test_diagnosis_session.py`

**Interfaces:**
- Consumes: Task 4 yardımcıları; `ui.tab_diagnosis` (v1, değişmez); `pipeline.diagnose(image, lesion_visual_mode=...)`.
- Produces: `tab_diagnosis_v2.render(cfg, pipeline) -> None`; sidebar radyosu `key="ui_version"` (`"v1"`/`"v2"`, varsayılan `"v1"`); session state `"v2_results"` sözlüğü `(file_id, visual_mode) -> result`; `"v2_uploader_nonce"`.

- [ ] **Step 1: `src/tests/test_diagnosis_v2_app.py` yaz (kırmızı testler)**

Testler `_fake_image_bytes()`, `_fake_diagnose(image, *args, **kwargs)` (2 yapraklı, `severity: 0.5`, `leaf_confidence: 90.0`, `detected_leaf_count: 2`, `probabilities: {"healthy": 0.1, "mite": 0.2, "peacock": 99.7}`, `guidance` dolu; kwargs içinde `lesion_visual_mode` kaydedilebilir) kullanır. Test sınıfı `patch("core.pipeline.OliveDiagnosisPipeline.diagnose", side_effect=...)` ile çalışır.

```python
class DiagnosisV2AppTests(unittest.TestCase):
    def _app(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        return at

    def _v2(self, at):
        version = [r for r in at.radio if r.label == "Arayüz sürümü"][0]
        version.set_value("v2").run()
        return at
```
Testler:
1. `test_selector_defaults_v1_and_switches_v2` — varsayılan `"Arayüz sürümü"` değeri `"v1"`; Teşhis'te `"Yaprak görselini yükleyin"` var, `"Lezyon gösterimini hassaslaştır"` yok. v2'ye geçince checkbox `"Lezyon gösterimini hassaslaştır (daha fazla kırmızı)"` ve `"Analiz et"` / `"Temizle"` düğmeleri var; v1'e dönünce v2 öğeleri yok, exception yok.
2. `test_multi_photo_analysis_rows_bars_and_view_cache` — v2'de 2 fotoğraf yükle, `"Analiz et"`e bas: `mocked.call_count == 2`, `len(at.image) == 2`, markdown içinde `"Sağlıklı"`, `"Halkalı Leke"`, `"Lezyon oranı: %0.5"`, `"Yaprak 1"`, `"Yaprak 2"` geçer. `"Görünüm"` radyosunu `"İzole"` yap: `mocked.call_count == 2` kalır, exception yok, `len(at.image) == 2`.
3. `test_more_than_five_photos_warns_and_blocks` — 6 dosya yükle: `any("En fazla 5 fotoğraf" in w.value for w in at.warning)` doğru; `self.assertFalse(any(b.label == "Analiz et" for b in at.button))` ve `mocked.call_count == 0`.
4. `test_sensitivity_toggle_requests_new_mode` — 1 fotoğraf yükle, analiz et (ilk mod `default_visual_mode(cfg)`); checkbox değerini tersine çevir, tekrar analiz et: `mocked.call_count == 2`; son çağrının `lesion_visual_mode` değeri yeni mod (`"balanced"`/`"sensitive"`).
5. `test_clear_resets_results_and_uploader` — analiz sonrası `"Temizle"`ye bas: `len(at.image) == 0`, `at.session_state["v2_results"] == {}` ve uploader boş.
6. `test_unknown_leaf_card` — `diagnose` `{"type": "unknown", ...}` döndürünce v2 kartında `"Yaprak algılanamadı"` geçer.
7. `test_v2_source_contracts` — `tab_diagnosis_v2.py` kaynağında `st.tabs(` yok, `safe_text(` var; `diagnosis_v2_helpers.py` içinde `safe_text(` var; `app.py` içinde `"Arayüz sürümü"`, `"v2 — Gelişmiş görünüm"`, `tab_diagnosis_v2` var.

- [ ] **Step 2: Testleri çalıştır, kırmızıyı gör**

Run: `PYTHONPATH=src .venv/bin/python -m unittest src.tests.test_diagnosis_v2_app -v`
Expected: FAIL (`Arayüz sürümü` bulunamaz / modül yok).

- [ ] **Step 3: `src/ui/tab_diagnosis_v2.py` yaz**

```python
"""v2 Teşhis ekranı: HTML prototipindeki çoklu fotoğraf ve sonuç kartı özellikleri."""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from ui.diagnosis_v2_helpers import (
    MAX_PHOTOS, MAX_PHOTOS_WARNING, default_visual_mode, model_status_label,
    render_isolated_view, render_meta_line, render_overlay_view, render_probability_bars,
)
from ui.styles import safe_text

_DEFAULT_DISCLAIMER = "Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez."


def _file_id(uploaded_file) -> str:
    fid = getattr(uploaded_file, "file_id", None)
    return str(fid) if fid is not None else f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"


def _decode_uploaded(uploaded_file) -> np.ndarray | None:
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def render(cfg, pipeline) -> None:
    # Akış: model durumu → uploader (accept_multiple_files) → >5 uyarı/return →
    # hassas checkbox (value=default_visual_mode(cfg)=="sensitive", key="v2_sensitive") →
    # Analiz et (key="v2_analyze", disabled=not files) / Temizle (key="v2_clear") →
    # Temizle: v2_results={}, v2_uploader_nonce += 1, st.rerun() →
    # Analiz et: her dosya için (file_id, visual_mode) anahtarı yoksa _decode_uploaded +
    #   pipeline.diagnose(img, lesion_visual_mode=visual_mode) ile önbelleğe yaz,
    #   st.progress((i+1)/len(files)) güncelle →
    # Her önbellekli dosya için: "Görünüm" radyosu ["Boyalı", "İzole"] (key=f"v2_view_{fid}") →
    #   Boyalı: render_overlay_view, İzole: render_isolated_view (st.image) →
    #   type=="unknown": "Yaprak algılanamadı" status-card →
    #   değilse: başlık+güven, render_probability_bars, render_meta_line,
    #   len(leaf_results)>1 ise "Yaprak i: ..." listesi, guidance cultural/redirect +
    #   disclaimer (safe_text ile), tüm dinamik HTML unsafe_allow_html=True.
    ...
```
Implementasyon ayrıntıları (yukarıdaki yorumların bağlayıcı olduğu noktalar):
- Başlık: `st.markdown("## Teşhis")`; alt metin `"Yaprak fotoğraflarını yükleyin (en fazla 5), toplu analiz edin ve sonuç kartlarını inceleyin."`; model durumu `f'<div class="muted">{safe_text(model_status_label(cfg, pipeline))}</div>'`.
- Uploader: `st.file_uploader("Yaprak fotoğrafları", type=["jpg","jpeg","png","webp"], accept_multiple_files=True, label_visibility="collapsed", key=f"v2_uploader_{st.session_state.get('v2_uploader_nonce', 0)}")`; `files = list(uploaded or [])`.
- `len(files) > MAX_PHOTOS` ise `st.warning(MAX_PHOTOS_WARNING)` ve `return`.
- `st.session_state.setdefault("v2_results", {})`; checkbox `st.checkbox("Lezyon gösterimini hassaslaştır (daha fazla kırmızı)", value=default_visual_mode(cfg) == "sensitive", key="v2_sensitive")`.
- Düğmeler `use_container_width=True`; "Analiz et" `disabled=not files`; "Temizle" `disabled=not files and not results`.
- Kart başlığı `st.markdown(f"#### {safe_text(uploaded.name)}")`; görünüm radyosu `st.radio("Görünüm", ["Boyalı", "İzole"], horizontal=True, key=f"v2_view_{fid}")`; görsel `st.image(cv2.cvtColor(view_img, cv2.COLOR_BGR2RGB), caption="Boyalı görünüm" if view=="Boyalı" else "İzole görünüm", use_container_width=True)`.
- Sonuç başlığı: `st.markdown(f'<div class="status-card"><div style="font-weight:600;">{safe_text(result.get("disease", ""))}</div><div style="font-weight:600;margin-bottom:8px;">Güven: %{float(result.get("confidence", 0.0)):.1f}</div>' + render_probability_bars(result.get("probabilities", {})) + f'<div class="muted" style="margin-top:8px;">{safe_text(render_meta_line(result))}</div></div>', unsafe_allow_html=True)`.
- Çoklu yaprak listesi: `leaf_results` üzerinden `f'<div class="muted"><strong>Yaprak {int(r.get("index", 0))}</strong> · {safe_text(r.get("disease", ""))} · %{float(r.get("confidence", 0.0)):.1f} · lezyon %{float(r.get("severity", 0.0)):.1f}</div>'`.
- Rehber: `guidance = result.get("guidance", {}) or {}`; cultural/redirect boş değilse `status-card`; altta `st.markdown(f'<div class="notice">{safe_text(guidance.get("disclaimer") or _DEFAULT_DISCLAIMER)}</div>', unsafe_allow_html=True)`.
- Analiz sonrası önbellekte olmayan dosya varsa `st.markdown('<div class="notice">Analiz için "Analiz et" düğmesine basın.</div>', unsafe_allow_html=True)`.
- `st.tabs(` kullanılmaz.

- [ ] **Step 4: `src/app.py` sürüm seçici ve yönlendirme**

Sidebar içinde `page = st.radio(...)` altına:
```python
    version = st.radio(
        "Arayüz sürümü",
        ["v1", "v2"],
        format_func=lambda v: "v1 — Rapor düzeni" if v == "v1" else "v2 — Gelişmiş görünüm",
        key="ui_version",
        horizontal=True,
    )
```
ve sayfa yönlendirmesi:
```python
if page == "Teşhis":
    pipeline = _cached_pipeline()
    if version == "v2":
        from ui import tab_diagnosis_v2

        tab_diagnosis_v2.render(cfg, pipeline)
    else:
        tab_diagnosis.render(cfg, pipeline)
```
Diğer sayfalar değişmez.

- [ ] **Step 5: Mevcut testleri yeni seçiciye uyarla**

- `src/tests/test_diagnosis_session.py`: `at.radio[0].set_value(2)` yerine yaprak radyosunu etikete göre bul:
  `leaf_radio = [r for r in at.radio if r.label == "Detaylı incelemek için yaprak"][0]` ve `leaf_radio.set_value(2).run()`.
- `src/tests/test_ui_contract.py`: `test_dynamic_html_uses_safe_text` listesine `UI / "tab_diagnosis_v2.py"` ve `UI / "diagnosis_v2_helpers.py"` ekle; `test_single_level_sidebar_navigation` kaynağında `"Arayüz sürümü"` geçtiğini doğrula.

- [ ] **Step 6: Tüm testleri çalıştır**

Run: `PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q`
Expected: tüm testler PASS (Task 3 sonrası 43 + Task 4'te 6 yeni + Task 5'te 7 yeni = 56 test).

- [ ] **Step 7: Commit**

```bash
git add src/app.py src/ui/tab_diagnosis_v2.py src/tests/test_diagnosis_v2_app.py \
        src/tests/test_ui_contract.py src/tests/test_diagnosis_session.py
git commit -m "v1/v2 arayuz secici ve gelismis v2 teshis ekranini ekle"
```

---

### Task 6: Son belge güncellemeleri, tam doğrulama ve teslim

**Files:**
- Modify: `README.md`, `docs/rehber/README.md`, `docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`

**Interfaces:**
- Consumes: Task 1-5 çıktıları.
- Produces: v1/v2 kullanımı ve yeni yapı için güncel README/rehber/teknik rapor; doğrulanmış çalışma ağacı; kullanıcıya rapor güncelleme listesi.

- [ ] **Step 1: README ve rehberi v1/v2 için güncelle**

- `README.md`: "Arayüz sürümleri" bölümü ekle: varsayılan `v1 — Rapor düzeni` (raporun tarif ettiği sade akış), `v2 — Gelişmiş görünüm` (en fazla 5 fotoğraf, sonuç kartı, olasılık çubukları, Boyalı/İzole, hassas mod onay kutusu). Yeni klasör ağacını kısaca göster (`src/`, `models/onnx/`, `training/`, `validation/`, `docs/`, `archive/`). Test komutu aynı kalır.
- `docs/rehber/README.md`: Ekranlar bölümüne v2 Teşhis açıklaması ve sürüm seçici notu ekle; `docs/teknik` linki doğru olsun.
- `docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md`: v1/v2 ayrımını ve düzeltilmiş çekirdeği (deliksiz birleşik maske, kesilmeyen görsel lezyon maskesi, füzyon eşiği %0.50) kısaca ekle.

- [ ] **Step 2: Son doğrulamaları çalıştır**

Run:
```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q
bash -n run.sh
PYTHONPATH=src timeout 25 .venv/bin/python -m streamlit run src/app.py --server.headless true --server.port 8501
git status --short
git log --oneline
```
Expected: testler PASS (gerçek test sayısını kaydet); `bash -n` 0; Streamlit hatasız açılır ve timeout ile kapanır; `git status --short` temiz; commit geçmişi mantıksal sırada.

- [ ] **Step 3: Commit**

```bash
git add README.md docs/rehber/README.md docs/teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md
git commit -m "README ve rehberi v1/v2 arayuzu ve yeni klasor duzeniyle guncelle"
```

- [ ] **Step 4: Kullanıcıya teslim notu (dosyaya yazma, sohbette ver)**

- Toplam test sayısı ve çalışma süresi (rapor 32 test / 0,928 sn diyor).
- Raporda değişmesi gereken küçük sayılar: test sayısı; istenirse daha önce tespit edilen "24 görsel (11+13)" ↔ Tablo 3 "23 (11+12)" tutarsızlığı.
- `OLD/` klasörü hâlâ duruyor (`.git`, `.venv`, `deneme/*.onnx` kopyaları); silme kullanıcı onayına bağlı.
- Uzak repoya push yapılmadı; kullanıcı uzak adres + force onayı verince aktarılacak.

---

## Self-Review Notları

- Spec §5 (klasör eşlemesi) → Task 1; §6 (git) → Task 1/6; §7 (çekirdek) → Task 3; §8 (v1/v2) → Task 4-5; §9 (test/doğrulama) → Task 1-6.
- Spec §10 (küçük kararlar): olasılık çubukları inline CSS ile (Task 4); `/tmp`'ye bağlı rapor üreticileri `archive/rapor-ureticileri/` (Task 1); `OLD/` silme kullanıcı onayında (Task 6).
- Tip tutarlılığı: `render_probability_bars`, `render_meta_line`, `render_isolated_view`, `render_overlay_view`, `model_status_label`, `default_visual_mode` Task 4'te tanımlanır, Task 5 aynı adlarla tüketir.
- Review Focus maddelerinin testleri: (1) Task 3 `test_leaf_mask_fills_lesion_hole_and_lesion_confidence`, (2) Task 3 `test_visual_lesion_mask_is_not_clipped_by_leaf_mask`, (3) Task 5 `test_more_than_five_photos_warns_and_blocks`, (4) Task 5 `test_multi_photo_analysis_rows_bars_and_view_cache` + `test_sensitivity_toggle_requests_new_mode`, (5) Task 1-2 smoke + grep doğrulamaları.
