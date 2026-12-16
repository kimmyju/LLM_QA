"""Merge best adapter and verify the instructor's archive round trip."""
import gc
import tempfile
import zipfile
from pathlib import Path

import torch
from transformers import AutoTokenizer
from peft import PeftModel
from qa.data import BASE
from qa.engine import base_model, generate_report
from qa.model_io import digest, unpack_model, load_model


def export_and_test(c, data, out):
    gc.collect()
    torch.cuda.empty_cache()
    archive = out / "qwen25_sft_model.zip"
    model = PeftModel.from_pretrained(base_model(c), out / "adapter").merge_and_unload(safe_merge=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=c["revision"])
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        model.save_pretrained(tmp, safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(tmp)
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for p in sorted(Path(tmp).iterdir()):
                if p.is_file():
                    z.write(p, p.name)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp) / "model"
        unpack_model(archive, folder)
        net, tok = load_model(folder)
        examples = [r for r in data["train"] if r["public"]] + data["dev"] + data["audit"]
        report = generate_report(net, tok, examples, out / "final.json")
    for r in report:
        print(r["topic"], r["question"], "\n생성", r["prediction"], "\n참고", r["answer"])
        if r["raw"] != r["prediction"]:
            print("길이 정리 전", r["raw"])
        if not 1 <= len(r["prediction"].split()) <= 30:
            raise ValueError(r["question"])
    print(archive, digest(archive))
    return archive
