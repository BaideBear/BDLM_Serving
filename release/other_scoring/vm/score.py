"""Evaluate one prepared, read-only HumanEval workload per disposable guest."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def evaluate(boot, kernel, image, bundle, smoke=False):
    run = subprocess.run([boot, kernel, image, bundle], capture_output=True,
                         timeout=930, check=True)
    lines = run.stdout.decode("utf-8", errors="replace").splitlines()
    if lines.count("BDLM_SCORER_EXIT=0") != 1:
        raise RuntimeError(f"guest failed: {lines[-12:]}")
    [row] = [json.loads(s) for s in lines if s.startswith('{"official":')]
    expected = (set(map(str, range(4))) if smoke else
                {f"HumanEval/{i}" for i in range(164)})
    marks = row["per_task"]
    if (set(marks) != expected or any(type(v) is not bool for v in marks.values())
            or len(marks) != row["total"] or sum(marks.values()) != row["passed"]
            or abs(row["official"]["pass@1"] - row["passed"]/len(marks)) > 1e-9
            or (smoke and marks != {"0": True, "1": False, "2": False, "3": False})):
        raise ValueError("inconsistent score or unexpected task roster")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("boot", "kernel", "image", "smoke", "matrix"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    evaluate(a.boot, a.kernel, a.image, a.smoke, smoke=True)
    stamps = {k: digest(getattr(a, k)) for k in ("boot", "kernel", "image", "smoke")}
    for bundle in sorted(a.matrix.glob("*.squashfs")):
        target = bundle.with_suffix(".result.json")
        receipt = json.loads(bundle.with_suffix(".inference.json").read_bytes())
        [arm, batch] = bundle.stem.rsplit("-", 1)
        if receipt["arm"] != arm or receipt["batch"] != int(batch) or receipt["unique"] != 164:
            raise ValueError(f"unmatched inference receipt: {bundle}")
        stamps_in = dict(stamps, input_image=digest(bundle), inference=receipt)
        if target.exists():
            if json.loads(target.read_bytes())["provenance"] == stamps_in:
                continue
            raise FileExistsError(target)
        row = evaluate(a.boot, a.kernel, a.image, bundle)
        row["provenance"] = stamps_in
        with target.open("x") as f:
            json.dump(row, f, sort_keys=True)
        print(f"{arm} BS{batch}: {row['passed']}/{row['total']}", flush=True)


if __name__ == "__main__":
    main()
