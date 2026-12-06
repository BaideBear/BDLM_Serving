"""Emit audited Mixed-Q summaries for terminal sweep cells, on the cluster."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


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
    a = parser.parse_args()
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
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
