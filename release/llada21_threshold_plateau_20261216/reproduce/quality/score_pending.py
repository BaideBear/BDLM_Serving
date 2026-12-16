"""Score accepted runs and route MBPP+ execution through the isolated image."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from protocol import HERE, digest


def evaluate_mbpp(sandbox):
    previous = HERE.parent / "paper-quality-extra-20261215"
    official = previous / "upstream" / "mbppplus.jsonl.gz"
    oracle = previous / "mbpp-score" / "oracle"
    script = HERE / "mbpp_evaluate.py"
    samples = sandbox / "samples.jsonl"
    result = sandbox / "samples_eval_results.json"
    signature = sandbox / "execution.sha256"
    inputs = "\n".join(digest(path) for path in (samples, script, official))
    if result.is_file() and signature.is_file() and signature.read_text() == inputs:
        return result
    assert len(list(oracle.glob("*.pkl"))) == 378, "The official oracle has not been fully split"
    pending = result.with_suffix(".pending")
    mounts = [(official, "/official.jsonl.gz"), (oracle, "/oracle"),
              (script, "/mbpp_evaluate.py"), (samples, "/samples.jsonl")]
    command = ["docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges=true", "--tmpfs", "/tmp:rw,size=512m",
               "--memory", "6200m", "--cpus", "4", "--pids-limit", "128", "--user",
               f"{os.getuid()}:{os.getgid()}", "-e", "MBPP_OVERRIDE_PATH=/official.jsonl.gz",
               "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1"]
    for local, container in mounts:
        command.extend(("--mount", f"type=bind,source={local},target={container},readonly"))
    command.extend(("--entrypoint", "python", "bdlm-evalplus-scorer:0.3.1", "-B",
                    "/mbpp_evaluate.py", "evaluate", "/samples.jsonl", "/oracle"))
    with (sandbox / "evalplus.log").open("w") as log, pending.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=log, check=True)
    data = json.loads(pending.read_bytes())
    assert data["hash"] == "7bc89eca53cb2a8b4476182b922b1bd4"
    assert len(data["eval"]) == 378
    pending.replace(result)
    signature.write_text(inputs)
    return result


def score(case, source):
    task=case.split("--",1)[0]
    manifest=HERE/"manifests"/(task+".json")
    target=HERE/"scores"/(case+".json")
    if target.is_file():
        saved=json.loads(target.read_bytes())
        judge = HERE/("score_gsm8k.py" if task == "gsm8k" else "score.py")
        current = saved.get("judge_sha256")==digest(judge) and saved["outputs_sha256"]==digest(source/"first-pass.jsonl")
        if task == "mbppplus":
            current = current and saved.get("execution_sha256") == digest(HERE/"mbpp_evaluate.py")
        if current:
            return
    target.parent.mkdir(exist_ok=True)
    pending=target.with_suffix(".pending")
    judge = HERE/("score_gsm8k.py" if task == "gsm8k" else "score.py")
    script=[sys.executable,"-B",str(judge),str(manifest),str(source)]
    args=[]
    if task=="mbppplus":
        sandbox=HERE/"mbpp-score"/case
        sandbox.mkdir(parents=True,exist_ok=True)
        samples=sandbox/"samples.jsonl"
        with TemporaryDirectory(dir=sandbox) as directory:
            fresh = Path(directory) / "samples.jsonl"
            subprocess.run([*script,str(fresh)],check=True)
            fresh.replace(samples)
        result=evaluate_mbpp(sandbox)
        args.extend(("--evalplus-result",str(result)))
    for attempt in range(3):
        result = subprocess.run([*script,str(pending),*args], stderr=subprocess.PIPE, text=True)
        if result.stderr:
            sys.stderr.write(result.stderr)
        if result.returncode == 0:
            break
        if attempt == 2 or not any(message in result.stderr for message in
                                   ("Connection timed out", "Connection reset", "Connection closed",
                                    "timed out during banner exchange", "Broken pipe")):
            result.check_returncode()
        time.sleep(10)
    if task == "mbppplus":
        data = json.loads(pending.read_bytes())
        data["execution_sha256"] = digest(HERE/"mbpp_evaluate.py")
        pending.write_text(json.dumps(data, sort_keys=True) + "\n")
    pending.replace(target)
    print("scored",case,flush=True)


def main(gold_only):
    if gold_only:
        result = evaluate_mbpp(HERE / "mbpp-score" / "gold-control")
        rows = json.loads(result.read_bytes())["eval"]
        failures = [task_id for task_id, records in rows.items()
                    if records[0]["base_status"] != "pass" or records[0]["plus_status"] != "pass"]
        print(f"MBPP+ gold control {len(rows) - len(failures)}/{len(rows)}; failures: {failures}")
        if failures:
            raise SystemExit(1)
        return
    scope={r["case"] for r in json.loads((HERE/"matrix.json").read_bytes())}
    failed=[]
    for proof in sorted((HERE/"ledgers").glob("*/*/quality-evidence.json")):
        if proof.parent.name not in scope:
            continue
        try:
            score(proof.parent.name,proof.parent)
        except subprocess.CalledProcessError as exc:
            failed.append((proof.parent.name,exc.returncode))
    if failed:
        raise SystemExit(f"Scoring cases needing attention: {failed}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", action="store_true")
    args = parser.parse_args()
    with (HERE / "score.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        main(args.gold)
