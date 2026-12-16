import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from qa.tracking import ROOT, PROJECT, configure, sweep_file
from qa.data import load_data, encode, training_rows
from build_colab import build
from select_run import ranked


class Checks(unittest.TestCase):
    def test_data(self):
        d = load_data(ROOT / "data")
        self.assertEqual(list(map(len, d.values())), [390, 24, 10])
        self.assertEqual(sum(x["copies"] for x in training_rows(d["train"], "system", 3)), 410)

    def test_labels(self):
        tok = SimpleNamespace(eos_token_id=9, apply_chat_template=lambda m, tokenize, add_generation_prompt:
                              [1, 2] if add_generation_prompt else [1, 2, 5, 9, 10])
        self.assertEqual(encode(tok, [1, 2, 3]), ([1, 2, 5, 9], [-100, -100, 5, 9]))

    @patch.dict(os.environ, {"WANDB_ENTITY": "demo"}, clear=True)
    def test_destination(self):
        self.assertEqual(configure(), "demo")
        self.assertEqual(os.environ["WANDB_PROJECT"], PROJECT)
        with self.assertRaises(ValueError):
            sweep_file("demo", "other/project/abc")
        with self.assertRaises(ValueError):
            configure(True)
        os.environ["WANDB_PROJECT"] = "other"
        with self.assertRaises(ValueError):
            configure()

    def test_select(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, kind in enumerate(["single", "smoke", "sweep"]):
                path = Path(tmp) / str(i)
                path.mkdir()
                (path / "result.json").write_text(json.dumps(dict(kind=kind, data_sha="x", project=PROJECT, best_dev_nll=i)))
            self.assertEqual(len(list(ranked(Path(tmp), "x"))), 2)
            self.assertFalse(list(ranked(Path(tmp), "changed")))

    def test_colab(self):
        config = json.loads((ROOT / "configs/base.json").read_text())
        data = load_data(ROOT / "data")
        nb = build(config, data, "check")
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertNotIn("from qa.", "\n".join(code))
        self.assertNotIn("import wandb", "\n".join(code))
        with tempfile.TemporaryDirectory() as tmp:
            ctx = dict(out=Path(tmp))
            exec(code[1], ctx)
            exec(next(s for s in code if s.startswith("records =")), ctx)
            self.assertEqual(ctx["data"], data)
            ctx.update(tempfile=tempfile, archive=None, digest=lambda _: "same", download_zip=lambda *_: None)
            exec(code[-1].replace('MODEL_ZIP_URL = ""', 'MODEL_ZIP_URL = "https://example.org/file.zip"'), ctx)
            test = json.loads((Path(tmp) / "test.ipynb").read_text())
            self.assertNotIn(data["train"][0]["answer"], str(test))
            self.assertNotIn("qa.engine", str(test))
            for c in test["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), "test", "exec")
            self.assertTrue(test["cells"][-1]["source"][0].startswith("answers = "))
