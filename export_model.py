import json
from qa.data import fingerprint, load_data
from qa.tracking import ROOT

if __name__ == "__main__":
    from qa.export import export_and_test
    choice = json.loads((ROOT / "outputs/selected.json").read_text())
    data = load_data(ROOT / "data")
    if fingerprint(data) != choice["result"]["data_sha"]:
        raise SystemExit("Data changed since training")
    export_and_test(choice["config"], data, ROOT / "outputs/runs" / choice["result"]["run_id"])
