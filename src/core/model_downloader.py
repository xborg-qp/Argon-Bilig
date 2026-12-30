"""
Argon-bilig — Model İndirici ve Donanım Yöneticisi
Sorumluluk: ONNX modellerini yalnızca yerelde yoksa Hugging Face Hub üzerinden indirir,
GPU (CUDA) / CPU donanım kontrolünü gerçekleştirir.
"""

import logging
from pathlib import Path

from huggingface_hub import hf_hub_download

from config.config_manager import ConfigManager, get_config

logger = logging.getLogger(__name__)


def model_files_exist(models_dir: Path, filenames: tuple[str, ...] | list[str]) -> bool:
    """Verilen model dosyalarının klasörde mevcut olup olmadığını döndürür."""
    return all((models_dir / name).exists() for name in filenames)


def check_execution_providers(
    cfg: ConfigManager | None = None,
) -> tuple[list[str], str]:
    """Kullanılabilir ONNX sağlayıcılarını denetler; CUDA varsa GPU, değilse CPU döndürür."""
    import onnxruntime as ort

    cfg = cfg or get_config()
    available = ort.get_available_providers()
    configured = cfg.execution_providers

    if "CUDAExecutionProvider" in available and "CUDAExecutionProvider" in configured:
        active_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        status_msg = "GPU Aktif: CUDAExecutionProvider devrede."
    else:
        active_providers = ["CPUExecutionProvider"]
        status_msg = "CPU Modu: CPUExecutionProvider devrede."

    return active_providers, status_msg


def ensure_models_downloaded(cfg: ConfigManager | None = None) -> None:
    """YOLOv8-seg ve sınıflandırıcı modellerinin cfg.models_dir() altında var olduğunu doğrular;

    yalnızca eksik dosyalar Hugging Face Hub üzerinden indirilir.
    """
    cfg = cfg or get_config()
    hf_cfg = cfg.huggingface_config
    repo_id = hf_cfg.get("repo_id", "xborg-qp/argon-bilig-olive-models")
    yolo_file = hf_cfg.get("yolo_filename", "yolov8_seg.onnx")
    clf_file = hf_cfg.get("classifier_filename", "efficientnet.onnx")

    local_dir: Path = cfg.models_dir()
    local_dir.mkdir(parents=True, exist_ok=True)

    def _download(filename: str) -> None:
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(local_dir),
            )
        except Exception as exc:  # ağ, kimlik doğrulama veya eksik repo
            raise RuntimeError(
                f"'{filename}' Hugging Face deposundan indirilemedi ({repo_id}). "
                "İnternet bağlantısını ve model deposuna erişimi kontrol edin; "
                "alternatif olarak dosyayı models/onnx/ altına elle kopyalayın."
            ) from exc

    for filename in (yolo_file, clf_file):
        path = local_dir / filename
        if path.exists():
            logger.info("'%s' yerel diskte mevcut.", filename)
        else:
            logger.info("'%s' indiriliyor (%s)...", filename, repo_id)
            _download(filename)
            logger.info("'%s' başarıyla indirildi.", filename)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    providers, msg = check_execution_providers()
    logger.info("Donanım Durumu: %s", msg)
    logger.info("Sağlayıcı Listesi: %s", providers)

    logger.info("Model kontrolü başlatılıyor...")
    ensure_models_downloaded()
    logger.info("Kurulum testi başarılı!")
