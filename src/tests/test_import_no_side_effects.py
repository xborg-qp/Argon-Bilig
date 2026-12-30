import subprocess
import sys
import unittest
from pathlib import Path


class TestImportNoSideEffects(unittest.TestCase):
    def test_import_pipeline_does_not_load_models(self):
        src = Path(__file__).resolve().parents[1]
        code = (
            "import core.pipeline, services.risk_service, services.weather_service, "
            "services.esp32_service, services.historical_archive_service; "
            "import sys; assert not any('onnxruntime' in m for m in sys.modules)"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=src,
            env={"PYTHONPATH": str(src), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
