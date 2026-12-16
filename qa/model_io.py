"""ZIP loader from the instructor-provided TEST_Qwen25_SFT template."""
import hashlib
import json
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import requests
import torch
from transformers import AutoTokenizer, GenerationConfig, Qwen2Config, Qwen2ForCausalLM
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
MAX_PACKAGE_BYTES = 9 * 1024**3
SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}[.]safetensors")
MODEL_FILES = {
    "config.json", "generation_config.json", "model.safetensors",
    "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json",
    "merges.txt", "chat_template.jinja",
}

def download_zip(url, destination):
    address = urlsplit(url)
    if address.scheme not in {"http", "https"} or not address.hostname:
        raise ValueError("MODEL_ZIP_URL에 공개 ZIP 다운로드 주소를 입력하세요.")

    if address.hostname in {"drive.google.com", "drive.usercontent.google.com"}:
        import gdown
        try:
            result = gdown.download(
                url=url, output=str(destination), quiet=True, fuzzy=True, use_cookies=False,
            )
        except (gdown.exceptions.FileURLRetrievalError, requests.RequestException) as exc:
            raise ValueError(
                "Drive ZIP을 받을 수 없습니다. 링크로 파일 다운로드가 가능한지 확인하세요."
            ) from exc
        if not result:
            raise ValueError("Google Drive에서 ZIP을 다운로드하지 못했습니다.")
    else:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            if response.headers.get("Content-Type", "").lower().startswith("text/html"):
                raise ValueError("웹페이지 주소입니다. ZIP 파일이 직접 내려받아지는 주소를 입력하세요.")
            expected = response.headers.get("Content-Length", "")
            if expected.isdecimal() and int(expected) > MAX_PACKAGE_BYTES:
                raise ValueError("ZIP이 예상 모델 크기를 초과합니다.")
            written = 0
            with destination.open("wb") as handle:
                for block in response.iter_content(chunk_size=8 * 1024**2):
                    if block:
                        written += len(block)
                        if written > MAX_PACKAGE_BYTES:
                            raise ValueError("ZIP이 예상 모델 크기를 초과합니다.")
                        handle.write(block)

    if destination.stat().st_size > MAX_PACKAGE_BYTES or not zipfile.is_zipfile(destination):
        raise ValueError("받은 파일이 유효한 모델 ZIP인지 확인하세요.")

def unpack_model(archive, target):
    with zipfile.ZipFile(archive) as bundle:
        files = {}
        roots = set()
        for entry in bundle.infolist():
            if entry.is_dir():
                continue
            path = PurePosixPath(entry.filename)
            name = path.name
            if name not in MODEL_FILES and not SHARD_NAME.fullmatch(name):
                continue
            if (path.is_absolute() or ".." in path.parts or len(path.parts) > 2
                    or stat.S_ISLNK(entry.external_attr >> 16) or name in files):
                raise ValueError("ZIP 내부의 모델 파일 경로나 이름을 확인하세요.")
            files[name] = entry
            roots.add(path.parent)

        if len(roots) != 1 or "config.json" not in files:
            raise ValueError("ZIP에 config.json이 들어 있는 단일 모델 폴더가 필요합니다.")
        if sum(entry.file_size for entry in files.values()) > MAX_PACKAGE_BYTES:
            raise ValueError("압축을 푼 모델이 예상 크기를 초과합니다.")

        target.mkdir()
        for name, entry in files.items():
            with bundle.open(entry) as source, (target / name).open("wb") as dest:
                shutil.copyfileobj(source, dest, length=8 * 1024**2)

    config = json.loads((target / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen2" or config.get("quantization_config"):
        raise ValueError("학습 노트북에서 저장한 Qwen2 전체 모델 ZIP을 사용하세요.")

    if not (target / "tokenizer.json").is_file() and not all(
        (target / name).is_file() for name in ("vocab.json", "merges.txt")
    ):
        raise ValueError("ZIP에 토크나이저 파일이 없습니다.")

    index = target / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        if not weights or any(
            not isinstance(name, str) or not SHARD_NAME.fullmatch(name)
            or not (target / name).is_file() for name in weights.values()
        ):
            raise ValueError("ZIP에 필요한 safetensors 가중치 조각이 빠져 있습니다.")
    elif not (target / "model.safetensors").is_file():
        raise ValueError("ZIP에 전체 모델 safetensors 가중치가 없습니다.")

def prepare_model_dir(url, cache_dir):
    url = url.strip()
    if not url:
        raise ValueError("MODEL_ZIP_URL에 모델 ZIP 주소를 입력하세요.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    folder = cache_dir / key
    if not folder.is_dir():
        with tempfile.TemporaryDirectory(dir=cache_dir) as scratch:
            scratch = Path(scratch)
            archive = scratch / "qwen25_sft_model.zip"
            download_zip(url, archive)
            unpack_model(archive, scratch / "model")
            (scratch / "model").rename(folder)
    return folder

def load_model(folder):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda:0" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False,
    )
    tokenizer.padding_side = "left"
    config = Qwen2Config.from_pretrained(folder, local_files_only=True)
    model, report = Qwen2ForCausalLM.from_pretrained(
        folder, config=config, local_files_only=True, use_safetensors=True,
        dtype=dtype, device_map={"": device}, attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(report.get(key) for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")):
        raise ValueError("모델 설정과 ZIP의 가중치가 일치하지 않습니다.")
    return model.eval(), tokenizer

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()
