"""EfficientNet-B0 sınıflandırıcı eğitimi (Colab).

Uygulamanın beklediği sınıf sırası sabittir: 0=healthy, 1=mite, 2=peacock.
ONNX çıktısı ham logits'tir; softmax uygulama tarafında uygulanır.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

CLASS_TO_INDEX: dict[str, int] = {"healthy": 0, "mite": 1, "peacock": 2}
SPLITS: tuple[str, ...] = ("train", "val", "test")

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224

_LOCAL_DATA_DIR = Path(__file__).parent.parent / "data/classification"
DEFAULT_DATA_DIR = (
    _LOCAL_DATA_DIR
    if (_LOCAL_DATA_DIR / "classification_manifest.csv").exists()
    else Path("/content/clf_data/classification")
)
DEFAULT_OUT = Path("/content/efficientnet_classifier.onnx")


def load_rows(csv_path: str | Path) -> list[dict]:
    """Manifest'i oku; tüm alanları (dosya adı, sınıf, split, crc32 ...) koru."""
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def resolve_image_name(row: dict, image_dir: str | Path) -> str:
    """Yeni manifestteki izole dosya adını tercih et, yoksa eski adı kullanır."""
    image_dir = Path(image_dir)
    isolated = row.get("isolated_filename")
    if isolated and (image_dir / isolated).is_file():
        return isolated
    return row["new_filename"]


class _ClassificationDataset:
    """Manifest satırlarından 224x224 normalize görsel + sınıf indeksi üretir."""

    def __init__(self, rows: list[dict], image_dir: str | Path, transform) -> None:
        self.rows = rows
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        import cv2

        row = self.rows[index]
        path = self.image_dir / resolve_image_name(row, self.image_dir)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"görsel okunamadı: {path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb)
        label = CLASS_TO_INDEX[row["class"]]
        return tensor, label


def build_datasets(rows: list[dict], image_dir: str | Path):
    """Split başına torch Dataset döndür (train/val/test)."""
    from torchvision import transforms

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )
    return {
        split: _ClassificationDataset(
            [row for row in rows if row["split"] == split], image_dir, transform
        )
        for split in SPLITS
    }


def build_model(num_classes: int = 3):
    """ImageNet ağırlıklı EfficientNet-B0; classifier başlığı 3 sınıfa çevrilir."""
    import torch
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    return model


def export_onnx(model, out_path: str | Path, opset: int = 13) -> None:
    """Dummy girişle tek dosyalık ONNX yaz; Softmax eklenmez (çıktı ham logits)."""
    import onnx
    import torch

    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    # Yeni PyTorch exporter ağırlıkları .onnx.data dosyasına ayırabilir;
    # uygulama ve Colab indirmesi tek dosya beklediği için inline kaydet.
    proto = onnx.load(str(out_path), load_external_data=True)
    onnx.save(proto, str(out_path), save_as_external_data=False)
    out_path.with_suffix(out_path.suffix + ".data").unlink(missing_ok=True)


def _evaluate(model, loader, criterion, device) -> tuple[float, float]:
    import torch

    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += float(criterion(logits, labels)) * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum())
            total += len(labels)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main(argv: list[str] | None = None) -> int:
    import copy

    import torch
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="EfficientNet-B0 sınıflandırıcı eğitimi")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--opset", type=int, default=13)
    args = parser.parse_args(argv)

    if importlib.util.find_spec("onnxscript") is None:
        raise RuntimeError(
            "ONNX export için 'onnxscript' eksik; eğitime başlamadan önce "
            "'pip install onnxscript' çalıştırın."
        )

    manifest = args.data / "classification_manifest.csv"
    rows = load_rows(manifest)
    datasets = build_datasets(rows, args.data)
    print("satır sayıları:", {name: len(ds) for name, ds in datasets.items()})
    if not datasets["train"] or not datasets["val"]:
        raise RuntimeError(
            f"train/val boş olamaz: {[name for name, ds in datasets.items() if not ds]}"
        )

    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch, shuffle=True, num_workers=2),
        "val": DataLoader(datasets["val"], batch_size=args.batch, shuffle=False, num_workers=2),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("cihaz:", device)

    model = build_model(num_classes=len(CLASS_TO_INDEX)).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_accuracy = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in loaders["train"]:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss) * len(labels)
            seen += len(labels)

        val_loss, val_accuracy = _evaluate(model, loaders["val"], criterion, device)
        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={running_loss / max(seen, 1):.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    print(f"en iyi val_acc={best_accuracy:.4f}")
    export_onnx(model, args.out, opset=args.opset)
    print(f"ONNX: {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
