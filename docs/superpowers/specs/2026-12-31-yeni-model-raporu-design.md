# Yeni Model Değerlendirme Raporu Tasarımı

**Tarih:** 2026-12-31
**Durum:** Onaylandı (kullanıcı: "ikisini de birlikte yap, eğitim çıktılarına gerek yok")

## Amaç
Eski modelin `eski_model_çıktıları/` klasöründeki rapor görsellerine benzer görselleri ve kısa bir
raporu, `models/onnx/` içindeki yeni ONNX modelleri için test setleri üzerinde üretmek.

## Kapsam
- **Çıktı klasörü:** `validation/results/model_evaluation/`
  - `README.md` — kısa Türkçe rapor (özet tablolar + gömülü görseller + yöntem + yeniden üretme komutu)
  - `classifier/` — `classification_report.csv`, `metrics.json`, `confusion_matrix.png`,
    `confusion_matrix_normalized.png`, `pr_curve.png`, `f1_curve.png`
  - `segmentation/` — `segmentation_metrics.csv`, `metrics.json`, `box_*`/`mask_*` PR-F1-P-R eğrileri
    (8 PNG), `confusion_matrix.png`, `confusion_matrix_normalized.png`
- **Üretici script:** `validation/scripts/model_evaluation.py` (tek komutla tüm çıktıları üretir)
- **Saf metrik yardımcıları:** `src/core/model_eval.py` + `src/tests/test_model_eval.py`
- **Referans:** `eski_model_çıktıları/` → `archive/eski_model_çıktıları/` (git dışı arşiv; yeni çıktılar depoda izlenir)
- Eski rapordaki sayısal özet (sınıflandırıcı accuracy 0.9928 / 691 örnek; segmentasyon son epoch
  mAP50 0.900–0.901) raporda "farklı değerlendirme kümeleri, birebir kıyas değil" notuyla referans olarak verilir.

## Veri ve yöntem
- **Sınıflandırıcı:** `training/data/classification/classification_manifest.csv` içindeki `split == "test"`
  satırları (718 görsel: 222 healthy, 257 mite, 239 peacock). Görsel: `training/data/classification/`.
  Ön işleme uygulamadaki `preprocess_for_classifier` ile aynı (BGR→RGB, 224, ImageNet norm); 
  `efficientnet_classifier.onnx` batch çıkarımı, softmax; sınıf sırası `healthy, mite, peacock`.
- **Segmentasyon:** `training/data/segmentation/test/images` + `labels` (191 görsel; leaf/lesion
  YOLO-seg poligon etiketleri). `yolov8_zeytin_seg.onnx` 640 letterbox ile çalıştırılır; düşük güven
  (0.001) + sınıf başına kutu NMS (0.70) ile adaylar; proto maske çözümü mevcut pipeline mantığıyla aynı.
  Box ve mask IoU ile 0.50:0.05:0.95 eşiklerinde greedy eşleştirme, 101-nokta interpolasyonlu AP;
  `mAP50`, `mAP50-95`, sınıf bazlı P/R/F1 (conf 0.25, IoU 0.5). Karışıklık matrisi piksel düzeyinde
  (arka plan / leaf / lesion; conf 0.25).
- **Görseller:** Ek paket yok; Pillow + OpenCV + DejaVuSans ile çizilir (matplotlib kurulu değil).
- **Eğitim eğrileri yok:** Kullanıcı kararı; yalnızca test değerlendirme görselleri üretilir.

## Kısıtlar
- Yeni bağımlılık yok, rapor PDF'i değişmez, mevcut 57 test korunur.
- Data git dışı; script veri yoksa anlaşılır hata verir. Üretilen çıktılar (görsel/metin) depoya eklenir.
- Değerlendirme çıktıları deterministik ve tek komutla yeniden üretilebilir.

## Yaklaşım
- **Seçilen:** ONNX modellerini mevcut bağımlılıklarla doğrudan değerlendirip eski klasöre benzer
  görselleri üretmek. Alternatifler: Ultralytics/PyTorch kurmak (ağır bağımlılık, reddedildi) veya
  sadece yazılı rapor (görsel isteği karşılamaz, reddedildi).
