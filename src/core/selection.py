"""Yaprak sonuçları arasından birincil (en riskli) yaprağı seçen saf mantık.

Model oturumu gerektirmediği için `core.pipeline` dışında da kullanılabilir.
"""

from typing import Any


def select_primary_result(leaf_results: list[dict[str, Any]]) -> dict[str, Any]:
    """En riskli yaprağı seçer: önce hastalık, sonra şiddet, sonra güven."""
    return max(
        leaf_results,
        key=lambda result: (
            result.get("type") != "healthy",
            float(result.get("severity", 0.0)),
            float(result.get("confidence", 0.0)),
        ),
    )
