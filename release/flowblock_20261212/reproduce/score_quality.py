"""Score actual first-pass FlowBlock or FOCUS answers under the registered offline protocol."""
import argparse
from hashlib import sha256
from importlib import util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path("/data0/gs/mixedq-n33-20261209")


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def completed_rows(samples, outputs, checkpoint):
    by_id = {row["task_id"]: row for row in outputs}
    ids = {row["task_id"] for row in samples}
    if set(by_id) != ids or len(by_id) != len(outputs) or len(ids) != len(samples):
        raise ValueError("the first-pass output does not cover the complete frozen roster")
    ordered = []
    tokenizer = None
    for sample in samples:
        task_id = sample["task_id"]
        raw = by_id[task_id]
        text = raw.get("completion", raw.get("text"))
        if not isinstance(text, str):
            ids = raw.get("output_ids")
            if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"{task_id} has no original output")
            if tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    checkpoint, local_files_only=True, trust_remote_code=True)
            text = tokenizer.decode(ids, skip_special_tokens=True)
        ordered.append({"task_id": task_id, "completion": text})
    return ordered


def code_scores(dataset, samples, answers):
    source = ROOT / "humaneval-eval-src"
    payload = []
    for sample, answer in zip(samples, answers, strict=True):
        ref = sample["reference"]
        if dataset == "humaneval":
            case = {"problem": {key: ref[key] for key in ("task_id", "prompt", "test", "entry_point")}}
        else:
            case = {"tests": ref["test_list"]}
        payload.append({**answer, **case})
    proc = subprocess.run(
        ["/bin/bash", str(source / "sandbox.sh"), str(source), dataset],
        input=json.dumps(payload), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=940, check=True)
    result = json.loads(proc.stdout)
    for key in ("raw", "audit"):
        marks = result[key]
        if (set(marks) != {row["task_id"] for row in answers}
                or any(type(mark) is not bool for mark in marks.values())):
            raise RuntimeError("isolated code scorer returned an incomplete task ledger")
    return {**result, "raw_pass": sum(result["raw"].values()),
            "audit_pass": sum(result["audit"].values()),
            "scorer_sha256": hash_file(source / "score_code.py")}


def ifeval_scores(out, manifest, answers):
    module = util.spec_from_file_location("formal_ifeval", ROOT / "score_eval.py")
    scorer = util.module_from_spec(module)
    module.loader.exec_module(scorer)
    # Supply the frozen manifest plus directly delivered strings to the
    # existing official IFEval adapter. No decode or engine run is repeated.
    scorer.MANIFESTS = manifest.parent
    scorer.decode_rows = lambda *_: (answers, [r["completion"] for r in answers])
    result = scorer.score_ifeval(out, None)
    ids = {r["task_id"] for r in answers}
    if set(result["raw"]) != ids or set(result["loose"]) != ids:
        raise RuntimeError("IFEval returned an incomplete result")
    return {**result, "prompt_strict": sum(result["raw"].values()),
            "prompt_loose": sum(result["loose"].values())}


def main():
    from release.phase_gate import offline_scoring

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("gsm8k", "humaneval", "mbpp", "ifeval"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gsm-scorer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with offline_scoring():
        manifest = json.loads(args.manifest.read_bytes())
        samples = manifest["samples"]
        answers = completed_rows(samples, jsonl(args.outputs), args.checkpoint)
        if args.out.exists():
            raise FileExistsError(args.out)
        with TemporaryDirectory(prefix=f".{args.out.name}.", dir=args.out.parent) as staging_dir:
            staging = Path(staging_dir)
            if args.dataset == "gsm8k":
                from release.gsm8k_workload import score_offline

                if args.gsm_scorer is None:
                    parser.error("GSM8K requires the pinned official dataset.py")
                result = score_offline(manifest, answers, args.gsm_scorer)
            elif args.dataset == "ifeval":
                result = ifeval_scores(staging, args.manifest, answers)
            else:
                result = code_scores(args.dataset, samples, answers)
            result.update(dataset=args.dataset, samples=len(samples), manifest_sha256=hash_file(args.manifest),
                          first_pass_outputs_sha256=hash_file(args.outputs))
            with (staging / "score.json").open("x") as handle:
                json.dump(result, handle, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
            staging.rename(args.out)


if __name__ == "__main__":
    main()
