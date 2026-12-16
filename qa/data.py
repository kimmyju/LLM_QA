"""Pure Python data checks shared by the runner and Colab."""
import hashlib
import json
import re
from pathlib import Path

BASE = "Qwen/Qwen2.5-1.5B-Instruct"


def validate(c):
    for k in ("epochs", "micro", "accum", "rank", "public_copies"):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(k)
    if not (0 < c["lr"] < 1 and 0 <= c["dropout"] < 1):
        raise ValueError("invalid optimizer settings")
    if not re.fullmatch(r"main|[0-9a-f]{40}", c["revision"]):
        raise ValueError("invalid base model revision")


def load_data(folder):
    splits = {}
    seen = set()
    for name in ("train", "dev", "audit"):
        records = []
        for line in (Path(folder) / (name + ".jsonl")).read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            q = re.sub(r"[^가-힣a-z0-9]", "", r["question"].lower())
            a = r["answer"].strip()
            if not q or q in seen or (name != "train" and r["public"]):
                raise ValueError(f"duplicate or misplaced question in {name}: {q}")
            if not 1 <= len(a.split()) <= 30 or not 1 <= len(re.findall(r"[.!?]+(?=\s|$)", a)) <= 2:
                raise ValueError(a)
            seen.add(q)
            records.append(r)
        if not records:
            raise ValueError(name)
        splits[name] = records
    if sum(r["public"] for r in splits["train"]) != 10:
        raise ValueError("expected ten public questions")
    return splits


def fingerprint(splits):
    return hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()


def training_rows(data, system, copies):
    for r in data:
        yield dict(messages=[
            dict(role="system", content=system),
            dict(role="user", content=r["question"]),
            dict(role="assistant", content=r["answer"]),
        ], topic=r["topic"], copies=copies if r["public"] else 1)


def encode(tok, chat):
    prefix = tok.apply_chat_template(chat[:-1], tokenize=True, add_generation_prompt=True)
    ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=False)
    n = len(prefix)
    if ids[:n] != prefix:
        raise ValueError("chat prefix mismatch")
    ids = ids[:ids.index(tok.eos_token_id, n) + 1]
    if not 1 < len(ids) - n <= 128 or len(ids) > 384:
        raise ValueError(chat[1]["content"])
    return ids, [-100] * n + ids[n:]
