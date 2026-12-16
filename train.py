"""Server entrypoint. Execute each trial in a fresh process."""
import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from qa.data import BASE, fingerprint, load_data, validate
from qa.tracking import PROJECT, ROOT, configure, read_manifest


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--agent", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--config", type=Path, default=ROOT / "configs/base.json")
    args = parser.parse_args()
    entity = configure(args.agent)
    if args.agent:
        manifest = read_manifest(entity, os.environ["WANDB_SWEEP_ID"])
    os.environ.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
    import torch
    import wandb
    from qa.engine import fit, check_adapter
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Check CUDA_VISIBLE_DEVICES and the torch build.")
    c = json.loads(args.config.read_text())
    validate(c)
    data = load_data(ROOT / "data")
    kind = "smoke" if args.smoke else "sweep" if args.agent else "single"
    # The agent supplies project and entity through the guarded environment.
    kwargs = {} if args.agent else dict(entity=entity, project=PROJECT)
    with wandb.init(**kwargs, config=c, job_type=kind, save_code=False) as run:
        if (run.entity, run.project) != (entity, PROJECT):
            raise RuntimeError("Unexpected W&B destination")
        if args.agent:
            for k, spec in manifest["spec"]["parameters"].items():
                if run.config[k] not in spec["values"]:
                    raise ValueError(k)
                c[k] = run.config[k]
        validate(c)
        out = ROOT / "outputs" / "runs" / run.id
        out.mkdir(exist_ok=False, parents=True)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        meta = dict(base=BASE, data_sha=fingerprint(data), commit=commit.stdout.strip(),
                    python=sys.version.split()[0], gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    **{p: version(p) for p in ("torch", "peft", "transformers", "wandb")})
        (out / "environment.json").write_text(json.dumps(meta, indent=2))
        run.config.update(meta)
        print("Output", out, flush=True)

        def log(metrics):
            print(metrics, flush=True)
            run.log(metrics)

        summary = fit(c, data, out, log, smoke=args.smoke)
        extra = check_adapter(c, data, out, smoke=args.smoke)
        log(extra)
        result = dict(**summary, **extra, kind=kind, run_id=run.id, project=PROJECT,
                      entity=entity, revision=c["revision"], data_sha=meta["data_sha"])
        run.summary.update(result)
        (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
