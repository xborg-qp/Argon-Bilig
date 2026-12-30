"""Yeni segmentasyon ONNX'i ile sınıflandırma görsellerini izole eder.

Uygulamanın kendi letterbox / YOLO çözümleme / arka plan izolasyonu
fonksiyonlarını kullanır; böylece eğitim girdisi üretim girdisiyle aynı olur.
Her yaprak ayrı kırpılır; lezyon maskesi yaprak maskesine eklenir.
Ham veri değişmez, sonuçlar ayrı bir klasöre yazılır.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).parent.parent
DEFAULT_APP_ROOT = Path("/home/joqert/Projects/argon-bilig-aktarım2/Argon-Bilig-repo")
DEFAULT_ONNX = ROOT / "onnx/yolov8_zeytin_seg.onnx"
DEFAULT_MANIFEST = (
    ROOT / "data/datasets/selected/classification/classification_manifest.csv"
)
DEFAULT_OUT = ROOT / "data/classification"


def load_manifest_rows(csv_path: str | Path) -> list[dict[str, str]]:
    """Manifest satırlarını koruyarak oku (dosya adı, sınıf, split ...)."""
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def combine_masks(
    leaf_mask: np.ndarray | None, lesion_mask: np.ndarray | None
) -> np.ndarray | None:
    """Yaprak ve lezyon maskelerini birleştir; ikisi de yoksa None döner."""
    if leaf_mask is None and lesion_mask is None:
        return None
    if leaf_mask is None:
        return lesion_mask
    if lesion_mask is None:
        return leaf_mask
    return cv2_bitwise_or(leaf_mask, lesion_mask)


def cv2_bitwise_or(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """İki ikili maskeyi OR'lar (boyutlar aynı olmalı)."""
    if a.shape != b.shape:
        raise ValueError(f"Maske boyutları farklı: {a.shape} != {b.shape}")
    return np.where((a == 255) | (b == 255), 255, 0).astype(np.uint8)


def crop_for_leaf(image, leaf_mask, lesion_mask):
    """Birleşik maskeyi kapsayan bbox ile görseli kırpar.

    Yaprak bbox'ı dışına taşan lezyon piksellerinin kaybolmasını önler.
    """
    import cv2

    combined = combine_masks(leaf_mask, lesion_mask)
    if combined is None or not np.any(combined == 255):
        return None, None
    x, y, w, h = cv2.boundingRect(combined)
    if w < 2 or h < 2:
        return None, None
    return image[y : y + h, x : x + w], combined[y : y + h, x : x + w]


def leaf_filename(name: str, number: int, total: int) -> str:
    """Tek yaprakta orijinal adı, çoklu yaprakta _leafN eki kullanır."""
    if total <= 1:
        return name
    stem = Path(name).stem
    return f"{stem}_leaf{number}{Path(name).suffix}"


def should_process(name: str, image_dir: Path, out_dir: Path, resume: bool) -> bool:
    """Resume modunda önceden üretilmiş dosyaları yeniden işlemez."""
    if not (image_dir / name).is_file():
        return False
    return not (resume and (out_dir / name).is_file())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Yaprak izolasyonu (eğitim verisi)")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--app-root", type=Path, default=DEFAULT_APP_ROOT)
    parser.add_argument("--limit", type=int, default=0, help="ilk N görsel (test için)")
    parser.add_argument(
        "--resume", action="store_true", help="var olan çıktıları yeniden işleme"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    import cv2
    import onnxruntime as ort

    args = build_parser().parse_args(argv)
    image_dir = args.image_dir or args.manifest.parent
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.app_root))
    import app.config as _config_pkg
    import app.core as _core_pkg

    sys.modules["config"] = _config_pkg
    sys.modules["core"] = _core_pkg
    from app.core.cv_engine import isolate_background, letterbox_image
    from app.core.pipeline import OliveDiagnosisPipeline

    session = ort.InferenceSession(
        str(args.onnx), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    # Eski modelleri yüklemeden yalnızca maske çözümleme metodlarını kullan.
    pipeline = object.__new__(OliveDiagnosisPipeline)
    pipeline._initialized = True
    pipeline.yolo_session = session

    rows = load_manifest_rows(args.manifest)
    if args.limit:
        rows = rows[: args.limit]

    fieldnames = list(rows[0].keys()) + ["isolated_filename"]
    processed: list[dict[str, str]] = []
    skipped: list[str] = []
    multi_leaf = 0

    for index, row in enumerate(rows, 1):
        name = row["new_filename"]
        if not should_process(name, image_dir, out_dir, args.resume):
            if args.resume:
                stem = Path(name).stem
                suffix = Path(name).suffix
                candidates = [out_dir / name]
                candidates += sorted(out_dir.glob(f"{stem}_leaf*{suffix}"))
                for candidate in candidates:
                    new_row = dict(row)
                    new_row["isolated_filename"] = candidate.name
                    processed.append(new_row)
            continue

        image = cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR)
        if image is None:
            skipped.append(name)
            continue

        letterboxed, meta = letterbox_image(image, target_size=640)
        tensor = pipeline._preprocess_yolo_tensor(letterboxed)
        outputs = session.run(None, {input_name: tensor})
        result: dict[str, Any] = pipeline._parse_yolo_output(outputs, meta)

        leaves = [
            leaf
            for leaf in result.get("leaves", [])
            if np.any(leaf.get("mask", 0) == 255)
        ]
        if not leaves:
            skipped.append(name)
            continue
        if len(leaves) > 1:
            multi_leaf += 1

        lesion_mask = result.get("lesion_mask")
        for number, leaf in enumerate(leaves, 1):
            crop, combined = crop_for_leaf(image, leaf["mask"], lesion_mask)
            if crop is None:
                continue

            isolated = isolate_background(crop, combined)
            output_name = leaf_filename(name, number, len(leaves))
            cv2.imwrite(
                str(out_dir / output_name),
                isolated,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            new_row = dict(row)
            new_row["isolated_filename"] = output_name
            processed.append(new_row)

        if index % 250 == 0:
            print(f"{index}/{len(rows)} işlendi", flush=True)

    # Yalnızca gerçekten üretilen görseller için manifest yaz.
    manifest_out = out_dir / args.manifest.name
    with manifest_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(processed)

    report = {
        "manifest": str(args.manifest),
        "onnx": str(args.onnx),
        "girdi_gorsel": len(rows),
        "uretilen_yaprak": len(processed),
        "yaprak_bulunamadi": len(skipped),
        "cok_yaprakli_gorsel": multi_leaf,
        "cikti": str(out_dir),
    }
    print(report)
    (out_dir / "isolation_report.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in report.items())
        + "\n"
        + "atlananlar:\n"
        + "\n".join(skipped)
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
