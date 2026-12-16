"""Audit the six-threshold ShareGPT sweep at the 0% time margin (threshold plateau stage)."""
import json
from pathlib import Path
import re
from runpy import run_path
from sys import argv
from traceback import extract_tb

COMMON = run_path(str(Path(__file__).with_name("audit-margin.py")))
UUIDS = COMMON["UUIDS"]
receipt = COMMON["receipt"]
KEY = re.compile(r"threshold-llada-bs(1|2|4|8|16|32|64|128|256)-t(70|75|80|85|90|95)(?:-r[1-9][0-9]*)?")
THRESHOLDS = ["0.70", "0.75", "0.80", "0.85", "0.90", "0.95"]


def main(stage, host):
    expected = {}
    failed = {}
    for gpu in UUIDS[host]:
        # The core plan holds BS1 / BS4 / BS256 (n164 GPU4) or the n33 arms; the extra plan holds the rest.
        for plan in sorted(stage.glob(f"{host}-gpu{gpu}.threshold*.plan")):
            for line in plan.read_text().splitlines():
                batch, *thresholds = line.split()
                assert int(batch) not in expected, ("batch registered twice", batch)
                assert sorted(thresholds) == THRESHOLDS, line
                expected[int(batch)] = gpu
    groups = {batch: {} for batch in expected}
    for file in sorted((stage / "results").glob("threshold-*.exit")):
        match = KEY.fullmatch(file.stem)
        if match is None:
            continue
        batch, code = match.groups()
        batch, threshold = int(batch), f"0.{code}"
        if batch not in expected:
            failed[file.stem] = "unregistered batch"
            continue
        rc = file.read_text().strip()
        if rc != "0":
            failed[file.stem] = rc
            continue
        try:
            groups[batch][threshold] = receipt(file.with_suffix(""), "llada", batch, 0, host, expected[batch],
                                                mask_threshold=threshold)
        except (AssertionError, OSError, ValueError, KeyError, TypeError) as error:
            failed[file.stem] = f"{type(error).__name__} line {extract_tb(error.__traceback__)[-1].lineno}: {error}"
    rows = []
    for batch, arms in groups.items():
        signatures = {json.dumps([arm[k] for k in ("gpu_uuid", "queue_sha256", "identity", "kv", "workspace")])
                      for arm in arms.values()}
        if len(signatures) <= 1:
            rows.extend(arms.values())
        else:
            failed[f"llada-bs{batch}"] = "incompatible threshold arms"
    return {"rows": rows, "failed": failed, "expected_batches": sorted(expected),
            "complete": sorted(batch for batch, arms in groups.items() if len(arms) == 6)}


if __name__ == "__main__":
    print(json.dumps(main(Path(argv[1]), argv[2])))
