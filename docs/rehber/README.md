# 🌿 Argon-Bilig — Streamlit Kullanım Rehberi (`docs/rehber/`)

Bu rehber depoyla birlikte izlenir. Detaylı mimari/kod açıklaması için:
[`PROJE_DETAYLI_TEKNIK_RAPOR.md`](../teknik/PROJE_DETAYLI_TEKNIK_RAPOR.md).

## Hızlı başlatma (CPU)

```bash
cd /path/to/Argon-Bilig
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run.sh                           # Windows: run.bat
```

`run.sh` / `run.bat` `PYTHONPATH=src` ayarlayıp `streamlit run src/app.py` başlatır.
Elle çalıştırmak istersen:

```bash
PYTHONPATH=src streamlit run src/app.py
```

Uygulama `http://localhost:8501` adresinde açılır.

## Ayrı GPU ortamı

`onnxruntime` ve `onnxruntime-gpu` aynı sanal ortamda çakışır; bu yüzden ayrı ortam kurulur:

```bash
python -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install -r requirements-gpu.txt
PYTHONPATH=src streamlit run src/app.py
```

Windows PowerShell:

```powershell
.venv-gpu\Scripts\Activate.ps1
$env:PYTHONPATH="src"; streamlit run src/app.py
```

## Ekranlar

Sol sidebar tek seviyedir: **Teşhis / Rehber / Ayarlar**. Altındaki **Arayüz sürümü** seçicisiyle `v1 — Rapor düzeni` (varsayılan) veya `v2 — Gelişmiş görünüm` seçilir.

- **Teşhis (v1 — Rapor düzeni):** yaprak görseli yükle → *Analiz et* → yaprak (yeşil) / lezyon (kırmızı) overlay'i, hastalık adı, güven, kültürel önlem, yönlendirme ve tek kısa uyarı. İlk analizde ONNX modelleri yüklenir.
- **Teşhis (v2 — Gelişmiş görünüm):** en fazla 5 fotoğrafı birlikte yükle → *Analiz et* → fotoğraf başına sonuç kartı (güven, üç sınıflı olasılık çubukları, lezyon oranı, yaprak güveni, çoklu yaprak listesi), `Boyalı / İzole` görünüm geçişi, Teşhis ekranında hassas lezyon gösterimi onay kutusu ve *Temizle*. Sonuçlar dosya+mod anahtarıyla önbelleğe alınır; görünüm değişimi yeniden analiz tetiklemez.
- **Rehber:** üç durum için kültürel önlem/yönlendirme kartları, aktif çeşit profili ve ortak uyarı. (`enable_map=true` ise harita buraya eklenir; varsayılan kapalı.)
- **Ayarlar:**
  - *Sistem durumu:* iki ONNX hazır/eksik + aktif sağlayıcı.
  - *Görünüm tercihi:* lezyon gösterim hassasiyeti (`balanced` / `sensitive`; kararı değiştirmez).
  - *Kültürel önlemler ve yönlendirme:* metinler ve ortak uyarı düzenlenebilir.
  - *Çeşit ve biyolojik eşikler:* çeşit seçimi, peacock/mite eşikleri, `chilling_hours`.
  - *Saha istasyonu:* yalnızca `enable_esp32=true` ise görünür.

## Modeller

Tek kaynak `models/onnx/`: `yolov8_zeytin_seg.onnx` (46 MB) ve `efficientnet_classifier.onnx` (16 MB). Yerelde yoksa uygulama bunları `JoQert/argon-bilig-olive-models` deposundan indirir. Sözleşme ve SHA256 kayıtları: `models/onnx/README.md`.

## Değerlendirme raporu

Yeni modellerin test seti metrikleri, karışıklık matrisleri ve PR/F1 eğrileri:
[`validation/results/model_evaluation/README.md`](../../validation/results/model_evaluation/README.md)

## Test

```bash
PYTHONPATH=src python -m unittest discover -s src/tests -q
# 63 test; gerçek örnek/ONNX yoksa smoke testi temiz skip eder
```

## Bayraklar

`src/config/settings.yaml`: `enable_map: false`, `enable_esp32: false`. Kapalı bayraklara ait menü/servis/ağ çağrıları çalışmaz.
