# 🌿 Argon-Bilig — Gemlik Zeytini Yapay Zekâ Teşhis Sistemi

Yaprak görselinden halkalı leke (*Spilocaea oleagina*) ve zeytin pas akarı
(*Aceria oleae*) belirtilerini teşhis eden yerel karar destek uygulaması.
Bu uygulama teşhis amaçlıdır; ilaç veya doz önerisi vermez.

## Kurulum

Python 3.11 önerilir. Proje kökünde CPU ortamı için:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### GPU kurulumu (ayrı sanal ortam)

`onnxruntime` ve `onnxruntime-gpu` aynı ortamda çakışır. GPU kullanmak için
CPU ortamından **ayrı** bir sanal ortam oluşturun ve yalnızca GPU dosyasını kurun
(`requirements-gpu.txt` içinde `-r requirements.txt` yoktur, tüm paketleri kendisi içerir):

```bash
python -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install -r requirements-gpu.txt
```

`run.sh` / `run.bat` varsayılan olarak `.venv` (yoksa `venv`) arar; GPU ortamını
kullanmak için ilgili sanal ortamı elle aktif edip şu komutu çalıştırın:

```bash
# Linux / macOS
source .venv-gpu/bin/activate
PYTHONPATH=src streamlit run src/app.py

# Windows (PowerShell)
.venv-gpu\Scripts\Activate.ps1
$env:PYTHONPATH="src"; streamlit run src/app.py
```

## Model dosyaları

ONNX modellerinin tek kaynağı `models/onnx/` klasörüdür (ayrıntı:
`models/onnx/README.md`):

- `yolov8_zeytin_seg.onnx`
- `efficientnet_classifier.onnx`

Bu dosyalar yerelde yoksa uygulama bunları Hugging Face deposundan
(`JoQert/argon-bilig-olive-models`) otomatik indirir. Model güncellemek için
yeni ONNX dosyalarını aynı adlarla `models/onnx/` içine kopyalayın.

## Çalıştırma

```bash
./run.sh          # Linux/macOS
run.bat           # Windows
```

Betik `PYTHONPATH=src` ayarlayıp `streamlit run src/app.py` başlatır; uygulama
`http://localhost:8501` adresinde açılır. Elle çalıştırmak için:

```bash
PYTHONPATH=src streamlit run src/app.py
```

## Arayüz sürümleri

Sol kenar çubuğundaki **Arayüz sürümü** seçicisiyle iki görünüm arasında geçilir (varsayılan `v1`):

- **v1 — Rapor düzeni:** Raporun tarif ettiği sade Teşhis / Rehber / Ayarlar akışı (tek görsel, yaprak bazlı detay).
- **v2 — Gelişmiş görünüm:** En fazla 5 fotoğrafı birlikte yükleme, toplu analiz ve ilerleme, sonuç kartı (olasılık çubukları, lezyon oranı, yaprak listesi), Boyalı/İzole görünüm geçişi ve Teşhis ekranında hızlı hassas mod onay kutusu.

## Klasör düzeni

```text
src/        Streamlit uygulaması, çıkarım hattı, servisler, testler
models/     onnx/ (üretim modelleri) — tek model kaynağı
training/   colab/ (eğitim) + data/ (yerel veri, git dışı)
validation/ images/, scripts/, results/ (harici saha doğrulama ve hata analizi)
docs/       rapor/, teknik/, rehber/, superpowers/
archive/    eski çalışma notları, web prototipi, ara çıktılar (yerel, git dışı)
```

## Değerlendirme raporu

Yeni ONNX modellerinin test seti sonuçları, eski rapora benzer görseller ve özet:
[`validation/results/model_evaluation/README.md`](validation/results/model_evaluation/README.md)

## Testler

```bash
PYTHONPATH=src python -m unittest discover -s src/tests -q
```

## Özellik bayrakları

`src/config/settings.yaml` içindeki `features` bölümü:

```yaml
features:
  enable_map: false    # Harita görünümü kapalı
  enable_esp32: false  # Saha istasyonu / ESP32 kapalı
```

Kapalı bayraklara ait arayüz öğeleri gösterilmez.
