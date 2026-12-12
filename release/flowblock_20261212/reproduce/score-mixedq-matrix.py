"""Score preserved Mixed-Q answers under one host-local offline phase lock."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    output = Path(sys.argv[1])
    inputs = Path(sys.argv[2])
    scorer = Path(sys.argv[3])
    lock_fd = int(os.environ["BDLM_EXCLUSIVE_SCORE_FD"])
    receipts = json.loads((output / "first-pass/receipts.json").read_bytes())
    assert receipts

    def score(item):
        tag, run = item
        dataset = run["dataset"]
        checkpoint = "LLaDA2.1-mini" if run["model"] == "llada" else "SDAR-8B-Chat-b32"
        manifest = inputs / f"{dataset}.json"
        answers = output / "first-pass" / f"{tag}.jsonl"
        target = output / "scores" / tag
        for path, key in ((manifest, "manifest_sha256"), (answers, "first_pass_outputs_sha256")):
            assert sha256(path.read_bytes()).hexdigest() == run[key], tag
        if not (target / "score.json").exists():
            command = [sys.executable, str(scorer), "--dataset", dataset, "--manifest", str(manifest),
                       "--checkpoint", f"/data1/model/{checkpoint}", "--outputs", str(answers),
                       "--gsm-scorer", str(inputs / "gsm8k_dataset.py"), "--out", str(target)]
            with (output / "scores" / f"{tag}.log").open("a") as log:
                status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        pass_fds=(lock_fd,)).returncode
            if status:
                print(f"failed {tag} exit={status}", flush=True)
                return False
        receipt = json.loads((target / "score.json").read_bytes())
        for key in ("dataset", "manifest_sha256", "first_pass_outputs_sha256"):
            assert receipt[key] == run[key], tag
        assert receipt["samples"] == run["scored_requests"], tag
        print(f"scored {tag}", flush=True)
        return True

    ordered = sorted(receipts.items(), key=lambda item: (item[1]["batch"] != 64, item[0]))
    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(score, ordered))
    print(f"{sum(outcomes)}/{len(receipts)} scored", flush=True)
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
