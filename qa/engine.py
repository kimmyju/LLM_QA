"""Single GPU training. No telemetry dependency in this module."""
import gc
import math
import random
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM, set_seed, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model
from qa.data import BASE, encode, fingerprint, training_rows, validate
from qa.inference import SYSTEM_PROMPT, answer_questions, limit_answer


def base_model(c):
    return Qwen2ForCausalLM.from_pretrained(
        BASE, revision=c["revision"], dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa", use_safetensors=True,
    )


def batch(samples, pad_id):
    width = max(len(x) for x, _ in samples)
    ids, masks, labels = [], [], []
    for x, y in samples:
        pad = width - len(x)
        ids.append(x + [pad_id] * pad)
        masks.append([1] * len(x) + [0] * pad)
        labels.append(y + [-100] * pad)
    return {k: torch.tensor(v, device="cuda") for k, v in
            zip(("input_ids", "attention_mask", "labels"), (ids, masks, labels))}


@torch.no_grad()
def evaluate(net, dev, micro, pad_id):
    net.eval()
    total = count = 0
    for i in range(0, len(dev), micro):
        b = batch(dev[i:i+micro], pad_id)
        n = (b["labels"] != -100).sum().item()
        total += net(**b, use_cache=False).loss.item() * n
        count += n
    return total / count


def generate_report(net, tok, examples, path):
    net.eval()
    tok.padding_side = "left"
    raw = answer_questions(net, tok, [r["question"] for r in examples], raw=True)
    if len(raw) != len(examples) or not all(a.strip() for a in raw):
        raise RuntimeError("empty or missing answer")
    report = [dict(**r, raw=a, prediction=limit_answer(a)) for r, a in zip(examples, raw)]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report


def fit(c, data, out, log=print, smoke=False, before=False):
    validate(c)
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU")
    set_seed(c["seed"])
    torch.cuda.reset_peak_memory_stats()
    base = base_model(c)
    c["revision"] = getattr(base.config, "_commit_hash", None) or c["revision"]
    tok = AutoTokenizer.from_pretrained(BASE, revision=c["revision"])
    (out / "config.json").write_text(json.dumps(c, indent=2))
    print("Data SHA256", fingerprint(data), "model", c["revision"], torch.cuda.get_device_name())
    if before:
        generate_report(base, tok, data["audit"], out / "before.json")
    train = []
    with (out / "train.jsonl").open("w", encoding="utf8") as f:
        for r in training_rows(data["train"], SYSTEM_PROMPT, c["public_copies"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            train.extend([encode(tok, r["messages"])] * r["copies"])
    dev = [encode(tok, r["messages"]) for r in training_rows(data["dev"], SYSTEM_PROMPT, 1)]
    size, micro = c["micro"] * c["accum"], c["micro"]
    if smoke:
        train, dev = train[:size], dev[:2]
    set_seed(c["seed"])
    net = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=c["rank"], lora_alpha=2*c["rank"], lora_dropout=c["dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    ))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in net.parameters() if p.requires_grad]
    if not params or any(p.dtype != torch.float32 for p in params):
        raise RuntimeError("Expected trainable FP32 adapters")
    net.print_trainable_parameters()
    epochs = 1 if smoke else c["epochs"]
    steps = epochs * math.ceil(len(train) / size)
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, 0 if smoke else max(1, round(steps * 0.06)), steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=16. if smoke else 256.)
    best = float("inf")
    log({"initial_dev_nll": evaluate(net, dev, micro, tok.pad_token_id)})
    for epoch in range(1, epochs+1):
        net.train()
        samples = train.copy()
        random.Random(c["seed"] + epoch).shuffle(samples)
        total = count = skips = 0
        for start in range(0, len(samples), size):
            group = samples[start:start+size]
            tokens = sum(sum(v != -100 for v in y) for _, y in group)
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(group), micro):
                b = batch(group[j:j+micro], tok.pad_token_id)
                n = (b["labels"] != -100).sum().item()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = net(**b, use_cache=False).loss
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("nonfinite training loss")
                scaler.scale(loss * (n / tokens)).backward()
                total += loss.item() * n
                count += n
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                sched.step()
            else:
                skips += 1
        val = evaluate(net, dev, micro, tok.pad_token_id)
        if not math.isfinite(val) or skips >= math.ceil(len(train) / size):
            raise RuntimeError("invalid validation loss or no optimizer updates")
        if val < best:
            best, chosen = val, epoch
            net.save_pretrained(out / "adapter", safe_serialization=True)
        metrics = dict(epoch=epoch, train_nll=total/count, dev_nll=val, best_dev_nll=best,
                       best_epoch=chosen, skipped=skips, lr_now=sched.get_last_lr()[0],
                       peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        log(metrics)
    return metrics


def check_adapter(c, data, out, smoke=False):
    gc.collect()
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(BASE, revision=c["revision"])
    net = PeftModel.from_pretrained(base_model(c), out / "adapter").eval()
    questions = [r for r in data["train"] if r["public"]] + data["dev"]
    report = generate_report(net, tok, questions[:2] if smoke else questions, out / "predictions.json")
    public = [r for r in report if r["public"]]
    return dict(public_exact=sum(r["prediction"] == r["answer"] for r in public)/len(public),
                raw_over_30=sum(len(r["raw"].split()) > 30 for r in report))
