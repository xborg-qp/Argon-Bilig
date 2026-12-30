# 🌿 Argon-Bilig — Gemlik Zeytini Yapay Zekâ Teşhis Sistemi

Zeytin yaprağı fotoğrafından **Halkalı Leke** (*Spilocaea oleagina*), **Zeytin Pas Akarı**
(*Aceria oleae*) ve **Sağlıklı** sınıflarını ayıran, çift kademeli ONNX çıkarımına dayalı yerel
karar destek uygulaması.

> Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez. Kültürel önlem ve yetkili
> uzmana yönlendirme sunar.

## Özellikler

- **Çift kademeli çıkarım:** YOLOv8s-seg ile yaprak/lezyon segmentasyonu → deliksiz birleşik
  maske ve siyah zemin izolasyonu → EfficientNet-B0 ile 3 sınıflı sınıflandırma → karar füzyonu.
- **Çoklu yaprak:** En fazla 5 yaprak ayrı ayrı değerlendirilir; ana sonuç en riskli yaprak
  üzerinden seçilir.
- **İki arayüz sürümü:**
  - **v1 — Rapor düzeni (varsayılan):** sade Teşhis / Rehber / Ayarlar akışı, yaprak bazlı üçlü görünüm.
  - **v2 — Gelişmiş görünüm:** en fazla 5 fotoğrafı birlikte yükleme, toplu analiz, olasılık
    çubukları, Boyalı/İzole geçişi ve Teşhis ekranında hızlı hassas mod.
- **Yapılandırılabilir:** kültürel önlem/yönlendirme metinleri, çeşit profilleri ve eşikler
  `src/config/settings.yaml` üzerinden yönetilir.
- **Güvenli dil:** hiçbir ekranda ticari ilaç, etken madde veya doz önerisi yoktur.
- **Çevrimdışına uygun:** modeller ONNX olarak paketlenmiştir; yoksa Hugging Face deposundan
  otomatik indirilir.

## Çalışma akışı

![Çift kademeli çıkarım hattı ve karar akış şeması](assets/figures/sekil_1_cikarim_hatti.png)

*Şekil 1. Argon Bilig çift kademeli çıkarım hattı ve karar akış şeması.*

## Hızlı başlangıç (CPU)

Python 3.11+ önerilir (3.14 ile test edildi). Proje kökünde:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run.sh                         # Linux/macOS  |  Windows: run.bat
```

`run.sh` / `run.bat` `PYTHONPATH=src` ayarlayıp `streamlit run src/app.py` başlatır; uygulama
`http://localhost:8501` adresinde açılır. Elle çalıştırmak için:

```bash
PYTHONPATH=src streamlit run src/app.py
```

### GPU kurulumu (ayrı sanal ortam)

`onnxruntime` ve `onnxruntime-gpu` aynı ortamda çakışır. GPU için ayrı bir ortam kurun:

```bash
python -m venv .venv-gpu
source .venv-gpu/bin/activate      # Windows PowerShell: .venv-gpu\Scripts\Activate.ps1
pip install -r requirements-gpu.txt
PYTHONPATH=src streamlit run src/app.py
```

## Modeller

| Model | Dosya | Görev |
|---|---|---|
| YOLOv8s-seg | `models/onnx/yolov8_zeytin_seg.onnx` | leaf/lesion segmentasyonu |
| EfficientNet-B0 | `models/onnx/efficientnet_classifier.onnx` | healthy / mite / peacock sınıflandırması |

Model sözleşmeleri, SHA256 kayıtları ve eğitim verisi özeti: [`models/onnx/README.md`](models/onnx/README.md).
Model dosyaları yerelde yoksa uygulama bunları `xborg-qp/argon-bilig-olive-models` Hugging Face
deposundan indirir.

## Arayüz

| Teşhis örneği | Ayarlar ekranı |
|---|---|
| ![Teşhis ekranı: yaprak/lezyon segmentasyonu ve RGB(0, 0, 0) zemin izolasyonu](assets/figures/sekil_2_teshis_ekrani.png) | ![Ayarlar ekranı: tek seviye gezinme, sistem durumu ve yapılandırılabilir ayarlar](assets/figures/sekil_3_ayarlar_arayuzu.png) |
| *Şekil 2. Uygulama teşhis ekranında yaprak/lezyon segmentasyonu ve RGB(0, 0, 0) zemin izolasyonu.* | *Şekil 3. Tek seviye gezinme, sistem durumu ve yapılandırılabilir ayarlar arayüzü.* |

## Değerlendirme raporu

Yeni modellerin test seti metrikleri, karışıklık matrisleri, PR/F1 eğrileri ve örnek yaprak
ızgaraları: [`validation/results/model_evaluation/README.md`](validation/results/model_evaluation/README.md)

| Model | Test kümesi | Özet sonuç |
|---|---|---|
| EfficientNet-B0 | 718 izole yaprak kırpımı | Accuracy 0.9694 · Macro F1 0.9696 |
| YOLOv8s-seg (box) | 191 görsel | mAP50 0.9137 · mAP50-95 0.8187 |
| YOLOv8s-seg (mask) | 191 görsel | mAP50 0.8804 · mAP50-95 0.5430 |

Üretici script: `PYTHONPATH=src .venv/bin/python validation/scripts/model_evaluation.py`


### Saha hata analizi

| Örnek 1 | Örnek 2 |
|---|---|
| ![Sağlıklı saha örneği 1: gölge/kenar lezyon işaretlemesi ve izole kırpım](assets/figures/sekil_4a.png) | ![Sağlıklı saha örneği 2: gölge/kenar lezyon işaretlemesi ve izole kırpım](assets/figures/sekil_4b.png) |

*Şekil 4. Sağlıklı saha örneklerinde (sağlıklı_01 ve sağlıklı_10) gölge/kenar lezyon işaretlemesi ve izole kırpım görüntüleri.*
Rapor bulgularına göre saha koşullarındaki gölge ve yaprak kenarları yanlış lezyon olarak işaretlenebilir; bu nedenle karmaşık dal ve arka plan içeren görsellerde bağımsız saha doğrulaması gerekir.

## Testler

```bash
PYTHONPATH=src python -m unittest discover -s src/tests -q
# 63 test — unittest + Streamlit AppTest + gerçek ONNX duman testi
```

## Özellik bayrakları

`src/config/settings.yaml` içindeki `features` bölümü:

```yaml
features:
  enable_map: false    # Harita görünümü kapalı
  enable_esp32: false  # Saha istasyonu / ESP32 kapalı
```

Kapalı bayraklara ait arayüz öğeleri ve ağ çağrıları çalışmaz.

## Bağlantılar

- [Model değerlendirme raporu](validation/results/model_evaluation/README.md)
- [Model kartı / sözleşmeler](models/onnx/README.md)
