"""Emit audited Mixed-Q summaries for terminal sweep cells, on the cluster."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import re
import subprocess
import sys


def paired(root, control, candidate):
    """Compare sealed measured runs on-cluster; never export request content."""
    def load(receipt):
        bs = receipt["batch_size"]
        if receipt["status"] != "measured" or receipt["method"] != "mixedq":
            raise ValueError("pair requires two measured Mixed-Q cells")
        run = root / receipt["run"]
        data = (run / f"{bs}-measurement.json").read_bytes()
        if sha256(data).hexdigest() != receipt["result_sha256"]:
            raise ValueError("measurement changed since audit")
        uuid = (run / "gpu.uuid").read_text().strip()
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
            raise ValueError("invalid recorded GPU UUID")
        manifest = (run / "code.sha256").read_bytes()
        if not manifest.strip():
            raise ValueError("missing code manifest")
        return json.loads(data), uuid, sha256(manifest).hexdigest()

    (a, gpu_a, code_a), (b, gpu_b, code_b) = map(load, (control, candidate))
    if code_a != code_b:
        raise ValueError("different code manifests")
    if not (control["headroom_percent"] == 0 < candidate["headroom_percent"] and
            control["batch_size"] == candidate["batch_size"] and
            all(a[k] == b[k] for k in ("contract_sha256", "measurement_input_sha256",
                                       "input_manifest_sha256", "time_sha256", "response_sha256",
                                       "request_order"))):
        raise ValueError("not a matched control/candidate pair")
    fields = ("output_ids", "stop", "committed_tokens", "decoder_q", "decoder_forwards", "decoder_m2t")
    counts = Counter({k: 0 for k in (*fields, "any")})
    for left, right in zip(a["results"], b["results"], strict=True):
        if left["rid"] != right["rid"]:
            raise ValueError("misaligned request identity")
        different = [k for k in fields if left[k] != right[k]]
        counts.update(different)
        counts["any"] += bool(different)
    wave_fields = ("active", "admitted", "completed", "decoder_q", "decoder_forwards")
    waves = Counter({k: 0 for k in wave_fields})
    unpaired = 0
    for left, right in zip_longest(a["dispatches"], b["dispatches"]):
        if left is None or right is None:
            unpaired += 1
        else:
            waves.update(k for k in wave_fields if left[k] != right[k])
    return dict(schema="gemma-serving-paired-v1", batch_size=control["batch_size"],
                margins=[0, candidate["headroom_percent"]], requests=len(a["results"]),
                measurement_input_sha256=a["measurement_input_sha256"],
                result_sha256=[control["result_sha256"], candidate["result_sha256"]],
                same_physical_gpu=gpu_a == gpu_b, code_manifest_sha256=code_a,
                different_requests=dict(counts), dispatches=[len(x["dispatches"]) for x in (a, b)],
                different_waves_by_ordinal=dict(waves), unmatched_trailing_waves=unpaired)


def terminal(root, pct, bs):
    label = f"gm-mixedq-quoted-v2-h{pct}-bs{bs}"
    seal = root / "gm-quoted-v2-cells" / (label + ".done")
    if not seal.exists():
        return None
    run = root / label
    target = run / f"{bs}.json"
    data = target.read_bytes()
    digest = sha256(data).hexdigest()
    if seal.read_text().rstrip("\n") != f"{digest}  {target}":
        raise ValueError(f"terminal receipt mismatch: {label}")
    if not any(line.startswith("restored holder ") for line in
               (root / (label + ".launch.log")).read_text().splitlines()):
        raise ValueError(f"missing holder handoff: {label}")
    obj = json.loads(data)
    if obj.get("status") == "complete":
        if obj["measured_requests"] != 2048:
            raise ValueError(f"not a full FIFO run: {label}")
        return run
    if (obj.get("status") != "oom_excluded" or obj.get("stage") not in
            ("model_load", "warmup", "measurement") or
            not any(s in obj["error"].lower() for s in ("outofmemoryerror", "out of memory"))):
        raise ValueError(f"not a witnessed OOM: {label}")
    return dict(schema="gemma-serving-audit-v1", status="oom", method="mixedq",
                run=label, batch_size=bs, headroom_percent=pct,
                stage=obj["stage"], failure_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "corpus", "checkpoint"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--pct", nargs="+", type=int, choices=(0, 10, 20, 30), default=(10, 0, 20, 30))
    parser.add_argument("--bs", nargs="+", type=int, choices=(2, 4, 8, 16, 32, 64), default=(2, 4, 8, 16, 32, 64))
    parser.add_argument("--paired", action="store_true", help="only emit measured candidate/control pairs")
    a = parser.parse_args()
    if a.paired and 0 not in a.pct:
        parser.error("--paired requires 0 in --pct")
    audited = {}
    for pct in a.pct:
        for bs in a.bs:
            result = terminal(a.root.resolve(), pct, bs)
            if isinstance(result, Path):
                proc = subprocess.run(
                    [sys.executable, "-m", "experiments.gemma-serving.audit_speed", "mixedq",
                     str(bs), str(result), str(a.corpus), str(a.checkpoint),
                     "--headroom-percent", str(pct)], check=True, stdout=subprocess.PIPE)
                result = json.loads(proc.stdout)
                if (result["headroom_percent"], result["batch_size"], result["run"]) != (
                        pct, bs, f"gm-mixedq-quoted-v2-h{pct}-bs{bs}"):
                    raise ValueError("auditor returned a different cell")
            if result is not None:
                if not a.paired:
                    print(json.dumps(result), flush=True)
                elif result["status"] == "measured":
                    audited[pct, bs] = result
    if a.paired:
        for pct, bs in sorted(audited):
            if pct and (0, bs) in audited:
                print(json.dumps(paired(a.root, audited[0, bs], audited[pct, bs])), flush=True)


if __name__ == "__main__":
    main()
