"""13 sağlıklı saha fotoğrafında füzyon öncesi/sonrası kararları analiz eder.

Eşikler ve modeller değiştirilmez: mevcut `get_pipeline()` / `diagnose()` çıktısı
üzerinde, her yaprağın sınıflandırıcı ham olasılıkları yeniden hesaplanarak
füzyonun kararı değiştirip değiştirmediği belirlenir.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config.config_manager import get_config  # noqa: E402
from core.pipeline import get_pipeline  # noqa: E402
from core.selection import select_primary_result  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "AI_docs" / "hata_analizi_sonuclari.json"

CODE = {"healthy": "S", "peacock": "H", "mite": "P"}
IDX_TO_TYPE = {0: "healthy", 1: "mite", 2: "peacock"}


def pre_fusion_probs(pipeline, isolated_leaf: np.ndarray) -> dict[str, float]:
    tensor = None
    from core.cv_engine import preprocess_for_classifier

    tensor = preprocess_for_classifier(isolated_leaf, target_size=224)
    input_name = pipeline.classifier_session.get_inputs()[0].name
    logits = pipeline.classifier_session.run(None, {input_name: tensor})[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probs = (exp_logits / np.sum(exp_logits)) * 100.0
    return {t: round(float(probs[i]), 1) for i, t in IDX_TO_TYPE.items()}


def analyze_photo(pipeline, cfg, path: Path) -> dict:
    image = cv2.imread(str(path))
    result = pipeline.diagnose(image)
    th = cfg.thresholds
    fusion_lesion_th = float(th.get("fusion_lesion_conf", 35.0))
    fusion_sev_th = float(th.get("fusion_severity_ratio", 0.50))

    leaves = {int(l["index"]): l for l in result.get("leaves", [])}
    leaf_results = result.get("leaf_results", []) or []
    lesion_mask = result.get("lesion_mask")

    leaf_rows = []
    pre_results = []
    for lr in leaf_results:
        idx = int(lr["index"])
        leaf = leaves.get(idx, {})
        mask = leaf.get("mask")
        x, y, bw, bh = lr["bbox"]
        lesion_area = 0.0
        if lesion_mask is not None and mask is not None:
            lesion_area = float(
                cv2.countNonZero(
                    cv2.bitwise_and(
                        lesion_mask[y:y + bh, x:x + bw], mask[y:y + bh, x:x + bw]
                    )
                )
            )
        raw = pre_fusion_probs(pipeline, lr["isolated_leaf"])
        raw_type = max(raw, key=raw.get)
        fused_type = lr["type"]
        has_lesion = bool(lr.get("has_lesion"))
        lesion_conf = float(leaf.get("lesion_confidence", 0.0))
        severity = float(lr.get("severity", 0.0))
        triggered = (raw_type != fused_type) and has_lesion and (
            severity >= fusion_sev_th or lesion_conf >= fusion_lesion_th
        )
        leaf_rows.append({
            "index": idx,
            "bbox": list(lr["bbox"]),
            "raw_probs": raw,
            "raw_type": raw_type,
            "fused_type": fused_type,
            "fused_confidence": float(lr["confidence"]),
            "severity": severity,
            "lesion_area": int(lesion_area),
            "lesion_confidence": lesion_conf,
            "fusion_changed": triggered,
        })
        pre_results.append({
            "index": idx,
            "type": raw_type,
            "confidence": raw[raw_type],
            "severity": severity,
        })

    pre_primary = select_primary_result(pre_results) if pre_results else None
    primary_index = int(result.get("primary_index", 0))
    primary_leaf = next((r for r in leaf_rows if r["index"] == primary_index), None)

    return {
        "file": path.name,
        "path": str(path),
        "current_type": result.get("type"),
        "current_confidence": float(result.get("confidence", 0.0)),
        "primary_index": primary_index,
        "primary_pre_type": primary_leaf["raw_type"] if primary_leaf else None,
        "primary_post_type": primary_leaf["fused_type"] if primary_leaf else None,
        "primary_lesion_area": primary_leaf["lesion_area"] if primary_leaf else 0,
        "primary_lesion_conf": primary_leaf["lesion_confidence"] if primary_leaf else 0.0,
        "primary_severity": primary_leaf["severity"] if primary_leaf else 0.0,
        "primary_raw_probs": primary_leaf["raw_probs"] if primary_leaf else {},
        "pre_primary_index": int(pre_primary["index"]) if pre_primary else None,
        "pre_primary_type": pre_primary["type"] if pre_primary else None,
        "pre_primary_confidence": float(pre_primary["confidence"]) if pre_primary else 0.0,
        "leaf_rows": leaf_rows,
    }


def main():
    cfg = get_config()
    pipeline = get_pipeline()
    paths = sorted((ROOT / "docs" / "Görseller").glob("saglikli_*.jpeg"))
    rows = [analyze_photo(pipeline, cfg, p) for p in paths]
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Analiz edilen: {len(rows)}")
    for i, r in enumerate(rows, 1):
        print(
            f"{i:02d} {r['file']:22s} ana={r['primary_index']} "
            f"onc={CODE.get(r['primary_pre_type'], '?'):1s} son={CODE.get(r['primary_post_type'], '?'):1s} "
            f"lez={r['primary_lesion_area']:6d}px/%{r['primary_lesion_conf']:5.1f} "
            f"fuzsuz={r['pre_primary_index']}/{CODE.get(r['pre_primary_type'], '?')} "
            f"({r['current_type']} %{r['current_confidence']:.1f})"
        )
    correct = sum(1 for r in rows if r["current_type"] == "healthy")
    pre_correct = sum(1 for r in rows if r["pre_primary_type"] == "healthy")
    flipped = sum(1 for r in rows if r["primary_pre_type"] == "healthy" and r["primary_post_type"] != "healthy")
    diff_primary = sum(1 for r in rows if r["primary_index"] != r["pre_primary_index"])
    print(f"Mevcut dogru: {correct}/{len(rows)} | Fuzsuz dogru: {pre_correct}/{len(rows)} | "
          f"Fuz-oncesi S -> sonrasi H/P: {flipped} | Farkli ana yaprak: {diff_primary}")


if __name__ == "__main__":
    main()
