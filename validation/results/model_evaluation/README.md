# Model Değerlendirme Raporu

**Tarih:** 2026-12-31  
**Değerlendirilen modeller:** `models/onnx/efficientnet_classifier.onnx` (EfficientNet-B0),
`models/onnx/yolov8_zeytin_seg.onnx` (YOLOv8s-seg)  
**Kapsam:** Yalnızca test kümeleri; eğitim eğrileri yoktur.

## Özet

| Model | Test kümesi | Ana sonuç |
|---|---|---|
| Sınıflandırıcı | 718 izole yaprak kırpımı | Accuracy 0.9694 · Macro F1 0.9696 |
| Segmentasyon (box) | 191 görsel | mAP50 0.9137 · mAP50-95 0.8187 |
| Segmentasyon (mask) | 191 görsel | mAP50 0.8804 · mAP50-95 0.5430 |

## Sınıflandırıcı — EfficientNet-B0

Test split: 718 görsel. Sınıf sırası: `healthy, mite, peacock`.
Weighted precision 0.9697 · weighted recall 0.9694 · weighted F1 0.9693.

| Sınıf | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Sağlıklı | 0.965 | 0.995 | 0.980 | 222 |
| Pas Akarı | 0.988 | 0.949 | 0.968 | 257 |
| Halkalı Leke | 0.955 | 0.967 | 0.960 | 239 |

![Sınıflandırıcı karışıklık matrisi](classifier/confusion_matrix.png)
![Sınıflandırıcı normalize karışıklık matrisi](classifier/confusion_matrix_normalized.png)
![Sınıflandırıcı PR eğrisi](classifier/pr_curve.png)
![Sınıflandırıcı F1 eğrisi](classifier/f1_curve.png)

Örnek yaprak ızgaraları (`train_batch0.jpg`, `val_batch0_pred.jpg`, `test_batch0_pred.jpg`):

![Sınıflandırıcı eğitim örnekleri](classifier/train_batch0.jpg)
![Sınıflandırıcı doğrulama tahminleri](classifier/val_batch0_pred.jpg)
![Sınıflandırıcı test tahminleri](classifier/test_batch0_pred.jpg)

Ayrıntı: [`classifier/classification_report.csv`](classifier/classification_report.csv), [`classifier/metrics.json`](classifier/metrics.json)

## Segmentasyon — YOLOv8s-seg

Test split: 191 görsel. Sınıflar: `0=leaf`, `1=lesion`.
Güven eşiği: 0.25 (P/R/F1), NMS IoU: 0.7; AP için güven alt sınırı 0.001, IoU eşikleri 0.50:0.05:0.95.

| Modalite | Sınıf | Precision | Recall | F1 | AP50 | AP50-95 | Support |
|---|---|---|---|---|---|---|---|
| box | Yaprak | 0.990 | 1.000 | 0.995 | 0.999 | 0.991 | 191 |
| box | Lezyon | 0.741 | 0.798 | 0.769 | 0.829 | 0.646 | 485 |
| mask | Yaprak | 0.912 | 0.921 | 0.917 | 0.941 | 0.556 | 191 |
| mask | Lezyon | 0.736 | 0.792 | 0.763 | 0.820 | 0.530 | 485 |

![Segmentasyon box PR](segmentation/box_pr_curve.png)
![Segmentasyon mask PR](segmentation/mask_pr_curve.png)
![Segmentasyon box F1](segmentation/box_f1_curve.png)
![Segmentasyon mask F1](segmentation/mask_f1_curve.png)
![Segmentasyon box P](segmentation/box_p_curve.png)
![Segmentasyon box R](segmentation/box_r_curve.png)
![Segmentasyon mask P](segmentation/mask_p_curve.png)
![Segmentasyon mask R](segmentation/mask_r_curve.png)
![Segmentasyon karışıklık matrisi](segmentation/confusion_matrix.png)
![Segmentasyon normalize karışıklık matrisi](segmentation/confusion_matrix_normalized.png)

Örnek yaprak ızgaraları (`train_batch0_labels.jpg`, `test_batch0-1_labels/pred.jpg`):

![Segmentasyon eğitim etiketleri](segmentation/train_batch0_labels.jpg)
![Segmentasyon test batch 0 etiketler](segmentation/test_batch0_labels.jpg)
![Segmentasyon test batch 0 tahminler](segmentation/test_batch0_pred.jpg)
![Segmentasyon test batch 1 etiketler](segmentation/test_batch1_labels.jpg)
![Segmentasyon test batch 1 tahminler](segmentation/test_batch1_pred.jpg)

Ayrıntı: [`segmentation/segmentation_metrics.csv`](segmentation/segmentation_metrics.csv), [`segmentation/metrics.json`](segmentation/metrics.json)

## Eski model raporu (referans)

Eski model çıktılarındaki özet (farklı değerlendirme kümeleri; birebir kıyas değildir):

| Eski model | Özet |
|---|---|
| Sınıflandırıcı | Accuracy 0.9928 (691 örnek; Healthy / acerculus_olearius / olive_peacock_spot) |
| Segmentasyon (son epoch) | Box mAP50 ~0.900 · Box mAP50-95 ~0.730; Mask mAP50 ~0.901 · Mask mAP50-95 ~0.727 |

## Yöntem

- ONNX Runtime CPU üzerinde çalıştırıldı; yeni bağımlılık eklenmedi.
- Sınıflandırma: `classification_manifest.csv` içindeki `split == "test"` satırları; uygulamadaki
  `preprocess_for_classifier` (224×224, ImageNet normalizasyonu) ve softmax.
- Segmentasyon: 640 px letterbox; tüm adaylarda skor > 0.001, sınıf başına kutu NMS
  (IoU 0.7); proto maskeler mevcut pipeline mantığıyla orijinal boyuta taşındı. Box ve mask
  IoU ile greedy eşleştirme, 101 noktalı interpolasyonlu AP. Karışıklık matrisi güven ≥ 0.25
  tahminlerle piksel düzeyinde (arka plan / yaprak / lezyon).
- Görseller Pillow + OpenCV ile çizildi (matplotlib kullanılmadı).

## Yeniden üretme

```bash
PYTHONPATH=src .venv/bin/python validation/scripts/model_evaluation.py
```
