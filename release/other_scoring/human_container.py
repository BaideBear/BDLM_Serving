"""Entrypoint inside the restricted CPU container; never execute on the host."""
import gzip
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    if not Path("/.dockerenv").exists() or os.geteuid() != 65534:
        raise RuntimeError("requires the unprivileged evaluator container")
    assert not os.access("/entry.py", os.W_OK) and not os.access("/usr", os.W_OK)
    assert not Path("/var/run/docker.sock").exists()
    assert set(os.listdir("/sys/class/net")) == {"lo"}
    limits = Path("/sys/fs/cgroup")
    for name, bound in (("memory.max", 1073741824), ("pids.max", 64)):
        assert int((limits / name).read_text()) <= bound
    quota, period = (limits / "cpu.max").read_text().split()
    assert int(quota) <= int(period)
    os.chdir("/tmp")
    from human_eval.evaluation import evaluate_functional_correctness
    smoke = sys.argv[1:] == ["--smoke"]
    if smoke:
        problems, samples = [], []
        for i, completion in enumerate(("    return 7", "    return 8", "    return !",
                                        "    while True: pass")):
            problems.append(dict(task_id=str(i), prompt="def f():\n",
                                 entry_point="f", test="def check(fn): assert fn() == 7"))
            samples.append(dict(task_id=str(i), completion=completion))
        with gzip.open("problems.gz", "wt") as file:
            file.writelines(json.dumps(p) + "\n" for p in problems)
        Path("samples").write_text("".join(json.dumps(s) + "\n" for s in samples))
    else:
        with open("samples", "wb") as out:
            shutil.copyfileobj(sys.stdin.buffer, out)
    score = evaluate_functional_correctness(
        "samples", k=[1], n_workers=1, timeout=1 if smoke else 3,
        problem_file="problems.gz" if smoke else "/problems.jsonl.gz")
    rows = [json.loads(line) for line in Path("samples_results.jsonl").read_text().splitlines()]
    items = {r["task_id"]: r["passed"] for r in rows}
    expected = {str(i) for i in range(4)} if smoke else {f"HumanEval/{i}" for i in range(164)}
    assert set(items) == expected and len(items) == len(rows)
    assert all(type(v) is bool for v in items.values())
    assert abs(sum(items.values()) / len(items) - score["pass@1"]) < 1e-10
    if smoke:
        assert [r["passed"] for r in rows] == [True, False, False, False]
        assert rows[-1]["result"] == "timed out"
    print(json.dumps(dict(official=score, passed=sum(items.values()), total=len(items),
                          per_task=items), sort_keys=True))


if __name__ == "__main__":
    main()
