import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tafsut.inference import main


class CliModelSelectionTest(unittest.TestCase):
    def test_model_choice(self):
        # Stop at the loader so the CLI's default can be tested offline.
        class ModelSelected(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            before = Path.cwd()
            try:
                os.chdir(tmp)
                Path("config.json").write_text("{}")
                for weight, flags, expected in [
                    (None, [], "Tafsut-FM/tafsut-gift"),
                    ("model.safetensors", [], "."),
                    ("pytorch_model.bin", [], "."),
                    ("model.safetensors", ["--model", "custom/checkpoint"], "custom/checkpoint"),
                ]:
                    with self.subTest(weight=weight, flags=flags):
                        if weight:
                            Path(weight).touch()
                        with patch.object(sys, "argv", ["tafsut-forecast", "--context", "1,2", *flags]):
                            with patch("tafsut.inference.load_tafsut", side_effect=ModelSelected) as load:
                                with self.assertRaises(ModelSelected):
                                    main()
                                load.assert_called_once_with(expected, device=None)
                        if weight:
                            Path(weight).unlink()
            finally:
                os.chdir(before)
