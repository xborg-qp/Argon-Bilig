import os
import unittest
from pathlib import Path

from config.config_manager import get_config


class TestModelsDir(unittest.TestCase):
    def test_models_dir_is_cwd_independent(self):
        expected = Path(__file__).resolve().parents[2] / "models" / "onnx"
        cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            assert get_config().models_dir().resolve() == expected.resolve()
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
