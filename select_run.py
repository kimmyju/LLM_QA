"""Rank complete local trials. Freeze only after reading the generated answers."""
import argparse
import json
import math
from qa.data import fingerprint, load_data
from qa.tracking import ROOT, PROJECT


def ranked(folder, sha):
    for path in folder.glob("*/result.json"):
        r = json.loads(path.read_text())
        if r["kind"] == "smoke" or r["project"] != PROJECT or r["data_sha"] != sha:
            continue
        if math.isfinite(r["best_dev_nll"]):
            yield r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--choose", help="Run ID after manual review")
    args = p.parse_args()
    folder = ROOT / "outputs/runs"
    sha = fingerprint(load_data(ROOT / "data"))
    runs = sorted(ranked(folder, sha), key=lambda r: r["best_dev_nll"])
    print("run_id  dev_NLL  epoch  exact_public  over30  revision  entity")
    for r in runs:
        print(r["run_id"], round(r["best_dev_nll"], 5), r["best_epoch"],
              r["public_exact"], r["raw_over_30"], r["revision"], r["entity"])
    if not runs:
        raise SystemExit("No completed non-smoke trials for this dataset")
    if args.choose:
        selected = next((r for r in runs if r["run_id"] == args.choose), None)
        if selected is None:
            raise SystemExit("Unknown or incomplete run")
        source = folder / args.choose
        config = json.loads((source / "config.json").read_text())
        target = ROOT / "outputs/selected.json"
        target.write_text(json.dumps(dict(config=config, result=selected), indent=2))
        print(target)


if __name__ == "__main__":
    main()
