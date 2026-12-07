"""Verify the published scheduler inputs, frozen measurements and optional source overlay."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(check_source=False):
    sys.path.insert(0, str(ROOT))
    from bdlm_serving.methods.t2t.mud_response import MUDResponse
    from bdlm_serving.runtime.mixedq_gain_table import GainTable

    base = ROOT / "release/inputs"
    manifest = json.loads((base / "manifest.json").read_bytes())
    for rec in manifest:
        path = ROOT / rec["file"]
        require(path.stat().st_size == rec["bytes"] and digest(path) == rec["sha256"], path)
    for model, atlas, table in (("sdar", "atlas.json", "gains.npz"),
                                ("llada21", "response-llada21.json", "gain-table.npz"),
                                ("gemma", "response-gemma.json", None)):
        file = base / model / atlas
        obj = json.loads(file.read_bytes())
        if not check_source or model != "sdar":
            surface = MUDResponse(obj, model=model, index_sha256=obj["index_sha256"])
            if table:
                args = {"model":model} if not check_source else {}
                GainTable(base/model/table, atlas_sha256=digest(file), block_size=32,
                          offers=surface.offers, **args)
    rows = [json.loads(s) for s in (ROOT/"archive/mixedq-margin-sweep/verified.jsonl").read_text().splitlines()]
    keys = {(m, n, pct) for m in ("llada21", "sdar") for n in (16, 32, 64, 128, 256)
            for pct in (0, 10, 20, 30)}
    require(len(rows) == len(keys) and {(r["model"], r["batch"], r["headroom_percent"]) for r in rows} == keys,
            "missing or repeated configuration")
    for r in rows:
        for key, value in (("TPF", r["M2T"]/r["F"]), ("q_per_forward", r["Q"]/r["F"]),
                           ("tokens_per_second", r["delivered"]/r["wall_seconds"])):
            require(math.isclose(r[key], value, rel_tol=1e-10), (r["run"], key))
    if check_source:
        sources = json.loads((ROOT/"release/llada-snapshot/source-sha256.json").read_bytes())
        for path, expected in sources.items():
            require(digest(ROOT/path) == expected, path)
        for line in (ROOT/"experiments/fixed_batch_edge/run-code.sha256").read_text().splitlines():
            expected, path = line.split(None, 1)
            if not Path(path).is_absolute():
                require(digest(ROOT/path) == expected, path)
    print(f"Verified {len(manifest)} input files and {len(rows)} historical FIFO configurations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llada-source", action="store_true")
    verify(parser.parse_args().llada_source)
