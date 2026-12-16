"""Create a project-scoped sweep or run one serial agent."""
import argparse
import json
import os
from qa.tracking import ROOT, PROJECT, configure, read_manifest, sweep_file


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("create")
    agent = sub.add_parser("agent")
    agent.add_argument("id")
    agent.add_argument("--count", type=int, default=1, choices=range(1, 7))
    args = parser.parse_args()
    entity = configure()
    import wandb
    wandb.login()
    if args.action == "create":
        spec = json.loads((ROOT / "configs/sweep.json").read_text())
        sid = wandb.sweep(sweep=spec, project=PROJECT, entity=entity)
        path = sweep_file(entity, sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(entity=entity, project=PROJECT, id=sid, spec=spec), indent=2))
        print(f"python sweep.py agent {sid} --count 6", flush=True)
    else:
        read_manifest(entity, args.id)
        wandb.agent(args.id, project=PROJECT, entity=entity, count=args.count)


if __name__ == "__main__":
    main()
