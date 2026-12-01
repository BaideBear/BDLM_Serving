"""Export only verified chart fields. Read the mixed panel locally on n164."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from .llada_combined_qualify import need, plan, GPUS, arms
from .llada_combined_reduce import receipt, summarize_tier

FILENAME = "llada_combined_mixed_device_v1.json"
CANDIDATE = "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8"
SAMPLES = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
MOVED = {68, 72, 76, 80, 84, 88}


def project(panel, sha, path):
    need(panel["protocol"] == "llada-combined-mixed-device-v1" and panel["scope"] == "all",
         "requires the final mixed-device panel")
    keys = [(("H4" if lane == "A0" and q >= 32 and i in MOVED else lane), q, i)
            for lane in GPUS for q, i in plan(lane)]
    rows = panel["cases"]
    need(len(keys) == len(set(keys)) == len(rows) == panel["case_count"] == 186 and
         Counter(keys) == Counter((x["lane"],x["q"],x["index"]) for x in rows), "coverage drift")
    counts = dict(Counter(f"{l}/Q{q}" for l,q,_ in keys))
    need(counts == panel["by_device_offer"], "device counts drift")
    need(set(panel["receipts"]) == set(GPUS)|{"H4"} and
         all(x["registration"]["samples"] == SAMPLES for x in panel["receipts"].values())
         and panel["receipts"]["H4"]["registration"]["candidate"] == CANDIDATE, "source drift")
    for x in rows:
        need(list(x["arms"]) == arms(x["q"],x["index"]), "incomplete case or arm order drift")
    expected_tiers = {str(q):summarize_tier([x for x in rows if x["q"] == q], q)
                      for q in (4,8,16,32,64)}
    need(panel["tiers"] == expected_tiers, "tier totals drift")
    return dict(protocol=panel["protocol"], scope="all", candidate=CANDIDATE, samples_sha256=SAMPLES,
                by_device_offer=counts, case_count=186, large_case_count=180, small_probe_count=6,
                tiers=panel["tiers"], audit_path=str(path), audit_sha256=sha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    d = ap.parse_args().directory.resolve()
    need((d/"seal.exit").read_text().strip() == "0", "CPU seal did not exit successfully")
    lines = (d/"receipts.sha256").read_text().splitlines()
    checks = {name:h for h,name in (s.split() for s in lines)}
    need(len(lines) == 3 and set(checks) == {"panel.json","h4.json","compact.json"}, "receipt set")
    path = d/"panel.json"
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    need(checks["panel.json"] == digest and all(receipt(d/n) == checks[n] for n in ("h4.json","compact.json")),
         "raw audit changed after sealing")
    out = json.dumps(project(json.loads(data), digest, path), separators=(",", ":"), allow_nan=False)+"\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=d, prefix=".chart-") as f:
        f.write(out)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, d/FILENAME)
    print(f"{receipt(d/FILENAME)}  {d/FILENAME}")


if __name__ == "__main__":
    main()
