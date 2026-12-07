"""Compare a first-full-block Gemma run with its frozen 30% FIFO control."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .fifo_contract import build_fifo_contract, load_extension90_snapshot
from .audit_speed import audit_phase
from bdlm_serving.evaluation.scoring import score


def main():
    from transformers import AutoProcessor
    parser = argparse.ArgumentParser()
    for name in ("baseline", "trial", "corpus", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("bs", type=int)
    args = parser.parse_args()
    tasks, sha = load_extension90_snapshot(args.corpus)
    tok = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True).tokenizer
    contract = build_fifo_contract(tasks, tok, batch_size=args.bs, corpus_manifest_sha256=sha)
    taskmap = {x["index"]: x for x in (tasks.values() if isinstance(tasks, dict) else tasks)}
    report = {}
    correctness = {}
    paired = []
    for label, path in [("old", args.baseline), ("first_B", args.trial)]:
        for phase, expected in [("warmup", contract.warmup_requests), ("measurement", contract.measurement_requests)]:
            x = json.loads((path / f"{args.bs}-{phase}.json").read_text())
            assert x["status"] == "complete" and x["formal_finite_fifo"] and x["latency_margin"] == .3
            assert x["contract_sha256"] == contract.contract_sha256
            audit_phase(x, expected, args.bs, "mixedq_sglang_gemma")
        q, d, f = x["decoder_query_rows"], x["committed_non_special_tokens"], x["decoder_forwards"]
        report[label] = dict(sec=x["wall_seconds"], tokens_s=d/x["wall_seconds"], Q=q,
                             D=d, F=f, tpf=x["decoder_m2t"]/f, q_per_token=q/d,
                             mean_q=x["mean_decoder_q_per_participation"], planning=x["planning"])
        if label == "first_B":
            assert x["planning"]["request_first_blocks"] == len(expected)
            assert x["dispatches"][0]["decoder_q"] == args.bs*256
        grades = {}
        for req, result in zip(expected[:90], x["results"][:90], strict=True):
            assert req.rid == result["rid"] and req.task_index not in grades
            answer = tok.decode(result["output_ids"], skip_special_tokens=True)
            grades[req.task_index] = int(score(answer, taskmap[req.task_index])["correct"])
        correctness[label] = grades
        report[label]["quality90"] = sum(grades.values())
        paired.append(x["results"])
    groups = {}
    for old,new in zip(*paired, strict=True):
        assert old["rid"] == new["rid"]
        tag = "old_delivered_le32" if old["committed_tokens"] <= 32 else "old_delivered_gt32"
        group = groups.setdefault(tag, Counter())
        group["requests"] += 1
        for label,r in [("old",old),("first_B",new)]:
            for k in ("committed_tokens","decoder_q","decoder_forwards","decoder_m2t"):
                group[f"{label}_{k}"] += r[k]
    grades = correctness["old"]
    report.update(by_reference_length=groups, quality_pairs=dict(Counter(
        f"{grades[k]}to{correctness['first_B'][k]}" for k in grades)))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
