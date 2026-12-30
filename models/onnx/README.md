# Eğitim çıktıları

Hugging Face deposu: https://huggingface.co/xborg-qp/argon-bilig-olive-models

Bu klasör Colab eğitimlerinden gelecek ONNX dosyalarını tutar:

- `yolov8_zeytin_seg.onnx` — kaynak: `../../training/colab/train_segmentation.ipynb`
  - **Hazır** (46 MB). SHA256: `2137c5d2c3be59e5df96eac11a3f93e63828c09590eaed1673e191d12dc47ad2`
  - onnxruntime ile doğrulandı: giriş `images (1,3,640,640)`, çıkışlar
    `output0 (1,38,8400)` ve `output1 (1,32,160,160)`; eski üretim modeliyle birebir aynı.
- `efficientnet_classifier.onnx` — kaynak: `../../training/colab/train_classification.ipynb`
  - **Hazır** (16 MB). SHA256: `a0537254edd6efa7a312abe905fde6f1da54d7077f0c715d62df0268414eb870`
  - onnxruntime ile doğrulandı: giriş `input (batch,3,224,224)`, çıkış
    `logits (batch,3)` (ham logits, Softmax yok); en iyi val_acc `0.9860`.
  - Eğitim verisi `training/data/classification`: 4.692 görselden 4.697 yaprak
    kırpımı, 0 atlanan; bbox `leaf + lesion` birleşik maskesine göre genişletilir,
    arka plan siyah. Kaynak: `../../training/colab/train_classification.ipynb`.

Sınıf sırası:

- Segmentasyon: `0=leaf`, `1=lesion`
- Sınıflandırma: `0=healthy`, `1=mite`, `2=peacock`
