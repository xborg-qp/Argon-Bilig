# Yeni Model Değerlendirme Raporu Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Yeni ONNX modellerini test setleri üzerinde değerlendirip `validation/results/model_evaluation/` altında eski rapora benzer görseller + kısa bir Markdown rapor üretmek.

**Architecture:** Saf metrik hesapları `src/core/model_eval.py` içinde (birim testli); tek üretici script `validation/scripts/model_evaluation.py`; çıktılar `validation/results/model_evaluation/{classifier,segmentation}/` + `README.md`. Grafikler Pillow ile çizilir (matplotlib yok).

**Tech Stack:** Python 3.14 `.venv`, numpy, OpenCV, onnxruntime, Pillow, unittest.

**Spec:** `docs/superpowers/specs/2026-12-31-yeni-model-raporu-design.md`

## Global Constraints
- Yeni bağımlılık yok; rapor PDF'i değiştirilmez; mevcut 57 test korunur.
- ONNX modelleri: `models/onnx/efficientnet_classifier.onnx`, `models/onnx/yolov8_zeytin_seg.onnx`.
- Sınıf sırası: sınıflandırıcı `healthy, mite, peacock`; segmentasyon `leaf, lesion` (0,1).
- Test splitleri: classification manifest `split == "test"` (718), segmentation `test/` (191).
- `eski_model_çıktıları/` → `archive/eski_model_çıktıları/` (git dışı).
- Çıktılar tek komutla yeniden üretilebilir: `PYTHONPATH=src .venv/bin/python validation/scripts/model_evaluation.py`.
- Grafiklerde Türkçe karakterler DejaVuSans ile; metinlerde `safe_text` gerekmez (statik rapor).

## Review Focus
1. Boş/yok görsel veya etiket: script anlaşılır `FileNotFoundError`/`ValueError` verir, sessizce yanlış metrik üretmez.
2. Sıfır bölme / pozitif örnek yokluğu: P/R/F1/AP 0.0 döner, NaN üretmez (Task 1 testleri).
3. Sınıf sırası karışması: `healthy/mite/peacock` ve `leaf/lesion` eşlemeleri doğru (Task 1-2).
4. IoU eşleştirme ve AP matematiği: toy örneklerle doğrulanır (Task 1 testleri).
5. Mevcut testler + rapor PDF değişmezliği (Task 3 doğrulaması).

---

### Task 1: Saf metrik yardımcıları

**Files:** Create `src/core/model_eval.py`, `src/tests/test_model_eval.py`

**Interfaces (Produces):**
- `confusion_matrix(y_true, y_pred, num_classes) -> np.ndarray` (int, satır=true)
- `classification_metrics(y_true, y_pred, num_classes) -> dict` (`accuracy`, `per_class` list `{index, precision, recall, f1, support}`, `macro_precision/recall/f1`, `weighted_precision/recall/f1`)
- `box_iou_matrix(boxes_a, boxes_b) -> np.ndarray` (Nx4 xyxy)
- `mask_iou_matrix(masks_a, masks_b) -> np.ndarray` (bool/uint8 mask list)
- `match_predictions(scores, iou_matrix, iou_threshold) -> np.ndarray` (bool TP, orijinal tahmin sırasında)
- `compute_ap(tp_flags, scores, num_gt) -> float` (101-nokta interpolasyon)
- `curve_metrics(scores, tp_flags, num_gt, thresholds) -> (precision, recall, f1)`

- [ ] **Step 1: Testleri yaz** (`test_model_eval.py`): confusion `y_true=[0,1,1,2]`, `y_pred=[0,2,1,2]` → beklenen matris; `classification_metrics` aynı veri için `accuracy == 0.75`, sınıf 1 `precision=recall=f1=1.0`, support `[1,2,1]`; `box_iou_matrix` iki özdeş kutu → 1.0, ayrık → 0.0; `mask_iou_matrix` iki özdeş maske → 1.0, boş liste → `(0,0)`; `match_predictions` toy `scores=[0.9,0.8,0.7]`, `iou=[[0.9,0.1],[0.4,0.8],[0.95,0.0]]` → thr 0.5 `[True,True,False]`; `compute_ap([True,True],[.9,.8],2) == 1.0` ve `compute_ap([False],[.9],1) == 0.0`; `curve_metrics([.9,.5,.2],[True,False,True],2,[.8,.4,.1])` → p≈`[1,.5,.6667]`, r≈`[.5,.5,1]`, f1≈`[.6667,.5,.8]`.
- [ ] **Step 2: Kırmızıyı gör:** `PYTHONPATH=src .venv/bin/python -m unittest src.tests.test_model_eval -v` → ImportError.
- [ ] **Step 3: `src/core/model_eval.py` yaz** (formüller yukarıdaki tanımlarla; sıfır bölmede 0.0; `compute_ap` standart 101 nokta `np.linspace(0,1,101)`).
- [ ] **Step 4: Yeşili gör:** aynı komut PASS; `PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q` → OK (57 + yeni testler).
- [ ] **Step 5: Commit:** `git add src/core/model_eval.py src/tests/test_model_eval.py && git commit -m "Model degerlendirme metrik yardimcilari ve testleri"`

---

### Task 2: Değerlendirme + grafik + rapor scripti

**Files:** Create `validation/scripts/model_evaluation.py`; Move `eski_model_çıktıları/` → `archive/eski_model_çıktıları/`; Generate `validation/results/model_evaluation/**`

**Interfaces:**
- Consumes: Task 1 helpers; `core.cv_engine.preprocess_for_classifier`; `core.cv_engine.letterbox_image`.
- Produces: `validation/results/model_evaluation/README.md`, `classifier/{classification_report.csv,metrics.json,confusion_matrix.png,confusion_matrix_normalized.png,pr_curve.png,f1_curve.png}`, `segmentation/{segmentation_metrics.csv,metrics.json,box_pr_curve.png,mask_pr_curve.png,box_f1_curve.png,mask_f1_curve.png,box_p_curve.png,box_r_curve.png,mask_p_curve.png,mask_r_curve.png,confusion_matrix.png,confusion_matrix_normalized.png}`.

- [ ] **Step 1: Eski klasörü arşive taşı:** `mkdir -p archive && mv eski_model_çıktıları archive/eski_model_çıktıları` (git dışı).
- [ ] **Step 2: Script iskeleti + veri yükleme:** repo kökü `Path(__file__).resolve().parents[2]`; CLI `--out` (varsayılan `validation/results/model_evaluation`); `--models-dir` (varsayılan `models/onnx`). Veri yoksa `FileNotFoundError` ile net mesaj.
- [ ] **Step 3: Sınıflandırma değerlendirmesi:** manifest `split=="test"` (718) satırları; görsel `isolated_filename or new_filename`; preprocessing `preprocess_for_classifier`; ONNX batch 16; `softmax`; confusion matrix + `classification_metrics`; `classification_report.csv` (eski format: `,precision,recall,f1-score,support` + accuracy/macro/weighted satırları); `metrics.json`; görseller `confusion_matrix*.png`, `pr_curve.png` (sınıf başına one-vs-rest + ortalama), `f1_curve.png`.
- [ ] **Step 4: Segmentasyon değerlendirmesi:** test 191 görsel/etiket; `letterbox_image(..., 640)` → ONNX `images` çıkışları; tüm adaylar için skor `max(leaf, lesion) > 0.001`, sınıf başına kutu NMS IoU `0.70`, max 300; proto maske `sigmoid(coeffs·proto)>0.5` + kutu bbox → orijinal boyut; GT poligonlarından maske+bbox. Box ve mask IoU eşleştirme, IoU eşikleri `0.50:0.05:0.95`, sınıf bazlı AP → `mAP50`, `mAP50-95`; conf `0.25`/IoU `0.50`'de P/R/F1; piksel düzeyinde 3×3 confusion matrix (arka plan/leaf/lesion); eğriler (box/mask × PR, F1, P, R); `segmentation_metrics.csv` + `metrics.json`.
- [ ] **Step 5: Grafik çizimi (Pillow):** `plot_curves(series, xlabel, ylabel, title, path)` ve `plot_confusion_matrix(cm, labels, title, path, normalize)`; `ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", size)` (yoksa `load_default`); 1200×720 grafik, beyaz zemin, grid, renkli çizgiler + lejant; DejaVuSans Türkçe destekler.
- [ ] **Step 6: `README.md` raporu üret:** başlık/tarih; model dosya adları; test kümesi sayıları; özet tablolar (sınıflandırma accuracy/macro F1 + sınıf P/R/F1; segmentasyon box/mask mAP50/mAP50-95 + sınıf P/R/F1); gömülü görseller (`![...](classifier/confusion_matrix.png)` vb.); eski rapor referans tablosu (accuracy 0.9928 / 691; son epoch mAP50 0.900/0.901, mAP50-95 0.730/0.727 — farklı kümeler, birebir kıyas değil notu); yöntem (conf 0.001/NMS 0.7, confusion conf 0.25, CPU ONNX) ve yeniden üretme komutu.
- [ ] **Step 7: Scripti çalıştır:** `PYTHONPATH=src .venv/bin/python validation/scripts/model_evaluation.py` → tüm dosyalar oluşur; `README.md` ve `metrics.json` değerleri kontrol edilir (NaN yok, makul aralık 0–1); görsel dosyalarının boyutları > 5 KB.
- [ ] **Step 8: Commit:** `git add validation/scripts/model_evaluation.py validation/results/model_evaluation && git commit -m "Yeni modeller icin test degerlendirme raporu ve gorselleri"`

---

### Task 3: Bağlantılar ve son doğrulama

**Files:** Modify `README.md`, `docs/rehber/README.md` (kısa bağlantı)

- [ ] **Step 1:** Kök `README.md` ve `docs/rehber/README.md`'ye "Yeni model değerlendirme raporu: `validation/results/model_evaluation/README.md`" bağlantısı ekle.
- [ ] **Step 2:** `PYTHONPATH=src .venv/bin/python -m unittest discover -s src/tests -q` → tüm testler OK (gerçek sayıyı kaydet); `bash -n run.sh`; `git status --short` temiz; rapor PDF değişmemiş (`git log --oneline -- docs/rapor/` sadece taşıma commit'i).
- [ ] **Step 3: Commit:** `git add README.md docs/rehber/README.md && git commit -m "Yeni model degerlendirme raporu baglantisini ekle"`
