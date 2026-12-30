"""Hata analizi için iki örnek görsel üretir.

Her örnekte: ham fotoğraf, lezyon maskesi, RGB(0,0,0) siyah zemindeki yaprak
yan yana; yanlış lezyon olarak işaretlenen bölgeye ok çizilir.
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np

from config.config_manager import get_config
from core.cv_engine import fill_mask_holes, isolate_background
from core.pipeline import get_pipeline
from hata_analizi_calistir import pre_fusion_probs

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    ("saglikli_01.jpeg", ROOT / "validation" / "results" / "Hata_Analizi_Ornek_1.png",
     "Örnek 1 — Füzyonda P→H değişen yaprak (saglikli_01.jpeg)"),
    ("saglikli_10.jpeg", ROOT / "validation" / "results" / "Hata_Analizi_Ornek_2.png",
     "Örnek 2 — Füzyon öncesinde de yanlış (saglikli_10.jpeg)"),
]


def largest_lesion_point(result, primary_index):
    lesion = result.get("lesion_visual_mask")
    if lesion is None or not np.any(lesion):
        lesion = result.get("lesion_mask")
    leaf = next((l for l in result["leaves"] if int(l["index"]) == primary_index), None)
    if lesion is None or leaf is None:
        return None, 0
    x, y, bw, bh = leaf["bbox"]
    crop = lesion[y:y + bh, x:x + bw]
    n, labels, stats, cents = cv2.connectedComponentsWithStats(crop)
    if n <= 1:
        return None, 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = cents[best]
    return (int(x + cx), int(y + cy)), int(stats[best, cv2.CC_STAT_AREA])


def main():
    cfg = get_config()
    pipeline = get_pipeline()
    plt.rcParams["font.family"] = "DejaVu Sans"

    for filename, out, title in EXAMPLES:
        path = ROOT / "validation" / "images" / filename
        image = cv2.imread(str(path))
        result = pipeline.diagnose(image)
        primary = int(result["primary_index"])
        leaf = next(l for l in result["leaves"] if int(l["index"]) == primary)
        leaf_result = next(r for r in result["leaf_results"] if int(r["index"]) == primary)
        x, y, bw, bh = leaf["bbox"]
        pad = 12
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(image.shape[1], x + bw + pad), min(image.shape[0], y + bh + pad)

        raw = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        lesion_mask = result["lesion_visual_mask"][y1:y2, x1:x2]
        lesion_rgb = np.zeros_like(raw)
        lesion_rgb[lesion_mask > 0] = (239, 68, 68)
        # Bağlam için yaprak silüetini koyu gri göster
        silhouette = fill_mask_holes(leaf["mask"][y1:y2, x1:x2])
        ctx = np.full_like(raw, (24, 28, 34))
        ctx[silhouette > 0] = (70, 82, 88)
        ctx[lesion_mask > 0] = (239, 68, 68)

        isolated_bgr = isolate_background(
            image[y1:y2, x1:x2], silhouette, bg_color=(0, 0, 0)
        )
        isolated = cv2.cvtColor(isolated_bgr, cv2.COLOR_BGR2RGB)

        point, area = largest_lesion_point(result, primary)
        local = (point[0] - x1, point[1] - y1) if point else None

        fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), dpi=180)
        panels = [
            (raw, "(a) Ham fotoğraf (yanlış lezyon oku)"),
            (ctx, "(b) Lezyon maskesi (kırmızı)"),
            (isolated, "(c) Siyah zemindeki yaprak"),
        ]
        for ax, (im, label) in zip(axes, panels):
            ax.imshow(im)
            ax.set_title(label, fontsize=10)
            ax.axis("off")

        if local:
            px, py = local
            axes[0].add_patch(FancyArrowPatch(
                (max(0, px - 55), max(0, py - 55)), (px, py),
                arrowstyle="-|>", mutation_scale=16, linewidth=2.2,
                color="#facc15", connectionstyle="arc3,rad=-0.15",
            ))
            axes[0].text(
                min(px + 8, raw.shape[1] - 120), max(py - 50, 8),
                "Yanlış lezyon", color="#facc15", fontsize=8,
                bbox=dict(facecolor="#111827", edgecolor="none", alpha=0.85, pad=2),
            )
            axes[1].add_patch(FancyArrowPatch(
                (max(0, px - 55), max(0, py - 55)), (px, py),
                arrowstyle="-|>", mutation_scale=14, linewidth=1.8,
                color="#facc15",
            ))

        pre = max(pre_fusion_probs(pipeline, leaf_result["isolated_leaf"]),
                  key=pre_fusion_probs(pipeline, leaf_result["isolated_leaf"]).get)
        fig.suptitle(
            f"{title}\nFüzyon öncesi: {pre} → Füzyon sonrası: {result['type']} "
            f"(% {result['confidence']:.1f}) · Lezyon güveni % {leaf['lesion_confidence']:.1f} "
            f"· En büyük yanlış odak {area} px",
            fontsize=10, y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.89])
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(out.name, "primary", primary, "arrow", local, "area", area,
              "pre", pre, "post", result["type"])


if __name__ == "__main__":
    main()
