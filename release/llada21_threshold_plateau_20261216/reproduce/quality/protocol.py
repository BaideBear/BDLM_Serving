"""Freeze the extra paper quality datasets and the displayed experiment matrix."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCHEMA = "bdlm-paper-quality-extra/v1"
COUNTS = {"math500": 500, "mbppplus": 378, "minerva-algebra": 1187, "asdiv": 2305}
COUNTS.update(humaneval=164, mbpp=500, ifeval=541)
# GSM8K joins the threshold-plateau ablation with the frozen 1,319-item five-shot workload.
COUNTS.update(gsm8k=1319)
TASK_LABELS = {"math500": "MATH500", "mbppplus": "MBPP+", "minerva-algebra": "Minerva-Algebra", "asdiv": "ASDIV"}
TASK_LABELS.update(humaneval="HumanEval",mbpp="MBPP",ifeval="IFEval")
TASK_LABELS.update(gsm8k="GSM8K")
MODELS = {
    "LLaDA 2.0-mini": "llada20",
    "LLaDA 2.1-mini": "llada21",
    "LLaDA 2.1-mini · Quality Mode": "llada21-quality",
    "SDAR-8B-Chat-b32": "sdar",
}
METHODS = {"Mixed-Q": "mixedq", "FOCUS": "focus", "FLOWBLOCK": "flowblock", "原生 SGLang": "native",
           "FOCUS · BS1 参考": "focus"}


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def jsonlines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def final_box(solution):
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", solution))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for index, c in enumerate(solution[start:], start):
        if c in "{}" and (index == 0 or solution[index - 1] != "\\"):
            depth += 1 if c == "{" else -1
        if depth == 0:
            return solution[start:index]
    return None


def math_prompt(problem):
    return f"Solve the following problem. Show your reasoning, then put your final answer in \\boxed{{}}.\n\n{problem.strip()}"


def load_source(name, path):
    if name == "asdiv":
        for record in ET.parse(path).findall(".//Problem"):
            question = f"{record.findtext('Body').strip()}\n{record.findtext('Question').strip()}"
            reference = record.findtext("Answer").strip()
            yield record.attrib["ID"], math_prompt(question), reference, {"formula": record.findtext("Formula")}
        return
    if name == "minerva-algebra" and path.suffix == ".parquet":
        import pyarrow.parquet as parquet
        raw = parquet.read_table(path).to_pylist()
    else:
        raw = jsonlines(path)
    for index, row in enumerate(raw):
        if name == "mbppplus":
            prompt = "Complete the Python task below. Return the Python code for the full solution.\n\n" + row["prompt"].strip()
            yield row["task_id"], prompt, row["entry_point"], {}
            continue
        problem, solution = row["problem"], row.get("solution", "")
        expected = row.get("answer") or final_box(solution)
        assert expected, (name, index)
        task_id = row.get("unique_id", row.get("task_id", f"minerva-algebra/{index:04d}"))
        yield task_id, math_prompt(problem), expected, {}


def manifest(name, path, provenance):
    samples = [
        dict(task_id=task_id,prompt=prompt,reference=ref,seed=17000+i,**extra)
        for i,(task_id,prompt,ref,extra) in enumerate(load_source(name,path))
    ]
    task_ids = [r["task_id"] for r in samples]
    assert len(samples) == len(set(task_ids)) == COUNTS[name], (name,len(samples))
    return dict(schema=SCHEMA,task=name,count=len(samples),max_new_tokens=2048,sampling="greedy",
                source=dict(provenance,sha256=digest(path)),samples_sha256=sha256(encoded(samples)).hexdigest(), samples=samples)


def checked_manifest(path, expected):
    assert digest(path) == expected, path
    doc = json.loads(path.read_bytes())
    samples = doc["samples"]
    assert doc["schema"] == SCHEMA and doc["task"] in COUNTS
    assert len(samples) == doc["count"] and len({r["task_id"] for r in samples}) == len(samples)
    assert all(isinstance(row["prompt"],str) and row["prompt"].strip() for row in samples)
    assert doc["max_new_tokens"] == 2048 and doc["sampling"] == "greedy"
    assert sha256(encoded(samples)).hexdigest() == doc["samples_sha256"]
    return doc


def configuration_rows(path):
    with path.open(newline="") as stream:
        baseline = list(csv.DictReader(stream))
    groups = {}
    for old_dataset in ("GSM8K","MBPP","HumanEval","IFEval"):
        keys = {}
        for row in baseline:
            if row["dataset"] != old_dataset:
                continue
            identity = (row["model"],row["method"],row["budget"])
            keys[identity] = dict(model=row["model"],profile=MODELS[row["model"]],
                                  method=row["method"],runner=METHODS[row["method"].upper() if row["method"]=="FlowBlock" else row["method"]],
                                  budget=row["budget"].lower(),batch=int(row["batch"]),threshold=row["threshold"])
        groups[old_dataset] = keys
    assert len(groups["GSM8K"]) == 33 and all(keys == groups["GSM8K"] for keys in groups.values())
    cases = []
    for doc in groups["GSM8K"].values():
        if doc["profile"] == "llada21-quality":
            continue
        actual_profile = doc["profile"]
        for task in COUNTS:
            case = f"{task}--{actual_profile}--{doc['runner']}--{doc['budget']}--bs{doc['batch']}"
            cases.append(dict(doc,dataset=task,run_profile=actual_profile,case=case))
    assert len(cases)==len({row["case"] for row in cases})==100
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="operation",required=True)
    freeze=modes.add_parser("freeze")
    freeze.add_argument("task",choices=COUNTS)
    freeze.add_argument("file",type=Path)
    freeze.add_argument("url")
    freeze.add_argument("version")
    freeze.add_argument("target",type=Path)
    matrix=modes.add_parser("matrix")
    matrix.add_argument("target",type=Path)
    args=parser.parse_args()
    if args.operation=="freeze":
        data=manifest(args.task,args.file,{"url":args.url,"version":args.version})
    else:
        data=configuration_rows(ROOT/"outputs/paper-html-20261215/data/quality-main.csv")
    args.target.parent.mkdir(parents=True,exist_ok=True)
    args.target.write_bytes(encoded(data))


if __name__=="__main__":
    main()
