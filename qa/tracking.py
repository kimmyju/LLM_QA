"""One explicit project. Never fall back to a default project or team."""
import json
import os
from pathlib import Path
import re

PROJECT = "LLM_Course work"
ROOT = Path(__file__).resolve().parents[1]


def configure(agent=False):
    entity = os.environ.get("WANDB_ENTITY", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", entity):
        raise ValueError("Set WANDB_ENTITY to the intended account/team slug")
    if os.getenv("WANDB_PROJECT", PROJECT) != PROJECT:
        raise ValueError(f"Refusing project other than {PROJECT!r}")
    if os.getenv("WANDB_MODE", "online") != "online" or os.getenv("WANDB_DISABLED"):
        raise ValueError("This runner requires W&B online mode")
    if agent != bool(os.getenv("WANDB_SWEEP_ID")):
        raise ValueError("Unexpected sweep environment. Use sweep.py for agents.")
    if not agent and any(os.getenv(k) for k in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_CONFIG_PATHS")):
        raise ValueError("Clear previous W&B run settings")
    os.environ.update(WANDB_ENTITY=entity, WANDB_PROJECT=PROJECT, WANDB_DISABLE_CODE="true",
                      WANDB_LOG_MODEL="false", WANDB_WATCH="false")
    return entity


def sweep_file(entity, sid):
    if not re.fullmatch("[a-zA-Z0-9_-]+", sid):
        raise ValueError("Use the short sweep ID only")
    return ROOT / "outputs" / "sweeps" / entity / (sid + ".json")


def read_manifest(entity, sid):
    info = json.loads(sweep_file(entity, sid).read_text())
    if (info["entity"], info["project"], info["id"]) != (entity, PROJECT, sid):
        raise ValueError("Different sweep destination")
    return info
