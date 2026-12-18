#!/usr/bin/env python3
"""Collect the completed n164 and n33 TP1 runs and render audited results."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from collect_slo import FIELDS as SLO_FIELDS
from collect_speed import FIELDS as SPEED_FIELDS

HERE = Path(__file__).resolve().parent
N164_BASE = "/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211"
HOSTS = {
    "n33": ("/data0/gs/tp1-20261218", "/data0/gs/tp1-20261218/code"),
    "n164": (f"{N164_BASE}/tp1-20261218", f"{N164_BASE}/tp2-20261217-efficiency-v1/code"),
}

REMOTE_SCAN = """
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[2])
from collect_speed import scan_root as scan_speed
from collect_slo import scan_root as scan_slo
root = Path(sys.argv[1])
print(json.dumps({"speed": scan_speed(root), "slo": scan_slo(root, root / "traces")}))
"""


def ssh(host, *command):
    return subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, shlex.join(command)]
    )


def collect():
    import json
    from concurrent.futures import ThreadPoolExecutor

    def get_host(item):
        host, (remote_root, remote_code) = item
        return json.loads(ssh(
            host, "python3", "-c", REMOTE_SCAN, remote_root,
            f"{remote_code}/release/tp1_retest_20261218",
        ))

    with ThreadPoolExecutor(max_workers=len(HOSTS)) as pool:
        payloads = list(pool.map(get_host, HOSTS.items()))
    speed = sorted([r for p in payloads for r in p["speed"]],
                   key=lambda r: (r["model"], r["dataset"], r["batch"]))
    slo = sorted([r for p in payloads for r in p["slo"]],
                 key=lambda r: (r["model"], r["corpus"], r["nominal_rate"]))
    return speed, slo


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def get_ab(stage):
    root, _ = HOSTS["n33"]
    for model in ("llada20", "llada21"):
        for variant in ("off", "on"):
            relative = Path(model, variant, "fifo", "1-tuned_decoder_moe", "summary.json")
            path = stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(ssh("n33", "cat", f"{root}/ab/{relative}"))


def finalize(destination):
    speed, slo = collect()
    if (len(speed), len(slo)) != (54, 60):
        raise SystemExit(f"Still waiting for completed jobs: {len(speed)}/54 speed, {len(slo)}/60 SLO")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary)
        out_speed = stage / "tp1-speed-results.csv"
        out_slo = stage / "tp1-slo-results.csv"
        write_csv(out_speed, SPEED_FIELDS, speed)
        write_csv(out_slo, SLO_FIELDS, slo)
        ab = stage / "ab"
        get_ab(ab)
        historical_speed = HERE / "artifacts" / "historical-speed-mixedq.csv"
        historical_slo = HERE / "artifacts" / "historical-slo-mixedq.csv"
        audit = stage / "verify.json"
        page = stage / "results.html"
        common = (out_speed, out_slo, historical_speed, historical_slo)
        subprocess.run([sys.executable, HERE / "verify_tp1.py", *common, ab, audit], check=True)
        subprocess.run([sys.executable, HERE / "report.py", *common, audit, page], check=True)
        ab_bundle = stage / "ab-summaries.zip"
        with ZipFile(ab_bundle, "w", ZIP_DEFLATED) as archive:
            for source in sorted(ab.rglob("summary.json")):
                archive.write(source, source.relative_to(ab))
        artifacts = (out_speed, out_slo, audit, page, ab_bundle)
        checksums = stage / "SHA256SUMS"
        checksums.write_text("".join(
            f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in artifacts
        ))
        destination.mkdir(exist_ok=True)
        for path in (*artifacts, checksums):
            path.replace(destination / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    finalize(parser.parse_args().destination.resolve())
