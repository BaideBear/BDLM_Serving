"""Score one validated fixed-Q cell on the separate CPU scoring node."""
import ast
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from release.other_scoring.sources import VerifiedSources


DATASETS = {"gsm8k": 1319, "humaneval": 164, "mbpp": 500, "ifeval": 541}
NUMBER = r"(?<![\w.,/+\-])[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|[.,]\d|[/^])"
PATTERNS = (
    ("hash", re.compile(r"####[ \t]*[$]?[ \t]*(" + NUMBER + ")")),
    ("boxed", re.compile(r"\\boxed\s*\{\s*\\?\$?\s*(" + NUMBER + r")\s*\}")),
    ("answer_is", re.compile(r"\b(?:final\s+)?answer(?:\s+is)?\s*:\s*\\?\$?\s*(" + NUMBER + ")"
                             r"|\banswer\s+is\s+\\?\$?\s*(" + NUMBER + ")", re.I)),
    ("last_number", re.compile("(" + NUMBER + ")")),
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    num = Decimal(value.replace(",", "").replace("\N{MINUS SIGN}", "-"))
    fixed = format(num, "f")
    return (fixed.rstrip("0").rstrip(".") if "." in fixed else fixed) if num else "0"


def extract(text):
    text = text.replace("\N{MINUS SIGN}", "-")
    for label, pattern in PATTERNS:
        found = list(pattern.finditer(text))
        if found:
            return label, canonical(next(v for v in found[-1].groups() if v is not None))
    return "missing", None


def gsm8k(root, manifest, completions):
    path = root / "gsm8k/dataset.py"
    raw = path.read_bytes()
    if sha(raw) != manifest["scorer"]["sha256"]:
        raise ValueError("official GSM8K scorer hash changed")
    # Execute the original judge definitions, without importing the training-only torch dataset.
    scope = {"re": re}
    nodes = [n for n in ast.parse(raw).body if
             (isinstance(n, ast.FunctionDef) and n.name in {"extract_answer", "is_correct"})
             or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                 and t.id in {"ANS_RE", "INVALID_ANS"} for t in n.targets))]
    if len(nodes) != 4:
        raise ValueError("missing official GSM8K judge definitions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    counts, strict, normalized = Counter(), {}, {}
    for sample, text in zip(manifest["samples"], completions, strict=True):
        ident, reference = sample["task_id"], sample["reference"]
        strict[ident] = scope["is_correct"](text, {"answer": reference})
        rule, number = extract(text)
        answer = canonical(scope["extract_answer"](reference))
        normalized[ident] = number is not None and scope["is_correct"](
            f"#### {number}", {"answer": f"#### {answer}"})
        counts.update({rule: 1, rule + "_correct": normalized[ident]})
    return dict(raw=strict, audit=normalized, routes=dict(counts), source_sha256=sha(raw))


def code(root, dataset, samples, completions):
    sources = VerifiedSources(root / "score-sources")
    if dataset == "humaneval":
        assets = "human_eval/human_eval/execution.py"
        problems = {p["task_id"]: p for p in sources.records("human_eval/data/HumanEval.jsonl.gz")}
        if any(s["prompt"] != problems[s["task_id"]]["prompt"] for s in samples):
            raise ValueError("HumanEval prompt differs from the pinned dataset")
        rows = [dict(task_id=s["task_id"], completion=text,
                     problem={k: problems[s["task_id"]][k] for k in
                              ("task_id", "prompt", "test", "entry_point")})
                for s, text in zip(samples, completions, strict=True)]
    else:
        assets = "hf_code_eval/execute.py"
        tests = {f"mbpp/{p['task_id']}": p["test_list"]
                 for p in sources.records("google_research/mbpp/mbpp.jsonl")}
        if any(s["reference"]["test_list"] != tests[s["task_id"]]
               or len(tests[s["task_id"]]) != 3 for s in samples):
            raise ValueError("MBPP tests differ from the pinned dataset")
        rows = [dict(task_id=s["task_id"], completion=text, tests=tests[s["task_id"]])
                for s, text in zip(samples, completions, strict=True)]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        sandbox = Path(tmp)
        (sandbox / f"{dataset}.py").write_bytes(sources.raw(assets))
        (sandbox / "score_code.py").write_bytes(Path(__file__).with_name("score_code.py").read_bytes())
        result = subprocess.run(
            ["/bin/bash", str(Path(__file__).with_name("sandbox.sh")), str(sandbox), dataset],
            input=json.dumps(rows), text=True, stdout=subprocess.PIPE, check=True,
        )
    return dict(json.loads(result.stdout), source_sha256=sha(sources.raw(assets)))


def ifeval(root, samples, completions):
    sources = VerifiedSources(root / "score-sources")
    reference = "google_research/instruction_following_eval/data/input_data.jsonl"
    by_prompt = {s["prompt"]: s["task_id"] for s in samples}
    official = sources.records(reference)
    if (len(by_prompt) != len(samples) or
            {r["prompt"]: f"ifeval/{r['key']}" for r in official} != by_prompt):
        raise ValueError("IFEval prompt roster does not match the official inputs")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        responses = work / "responses.jsonl"
        with responses.open("w") as out:
            for sample, text in zip(samples, completions, strict=True):
                print(json.dumps(dict(prompt=sample["prompt"], response=text)), file=out)
        env = {**os.environ, "PYTHONPATH": str(sources.root / "google_research"),
               "NLTK_DATA": str(root / "nltk_data"), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "-m", "instruction_following_eval.evaluation_main",
                        f"--input_data={sources.root / reference}",
                        f"--input_response_data={responses}", f"--output_dir={work}"],
                       env=env, stdout=subprocess.PIPE, check=True, timeout=240)
        result, instruction = {}, {}
        for mode in ("strict", "loose"):
            rows = [json.loads(line) for line in
                    (work / f"eval_results_{mode}.jsonl").read_bytes().splitlines()]
            if len(rows) != len(by_prompt) or {r["prompt"] for r in rows} != by_prompt.keys():
                raise ValueError("incomplete official IFEval receipt")
            result[mode] = {by_prompt[r["prompt"]]: r["follow_all_instructions"] for r in rows}
            scores = [v for r in rows for v in r["follow_instruction_list"]]
            instruction[mode] = {"total": len(scores), "passed": sum(scores)}
    return dict(result, instruction=instruction, source_sha256=sha(sources.raw(reference)))


def main(root, receipt_path):
    from tokenizers import Tokenizer

    receipt = json.loads(receipt_path.read_bytes())
    model, dataset, arm = receipt_path.relative_to(root / "incoming").parts[:3]
    arm = arm.removesuffix(".verified.json")
    if (receipt["model"], receipt["arm"], receipt["batch"], receipt["cap"], receipt["unique"]) != (
            model, arm, 64, 512, DATASETS[dataset]):
        raise ValueError("invalid fixed-budget receipt")
    manifest_path = root / ("gsm8k/manifest.json" if dataset == "gsm8k" else
                            f"manifests/{dataset}.json")
    manifest_raw = manifest_path.read_bytes()
    samples = json.loads(manifest_raw)["samples"]
    if sha(manifest_raw) != receipt["manifest_sha256"] or len(samples) != receipt["unique"]:
        raise ValueError("manifest receipt mismatch")
    run = "b64/n64" if model == "llada" else "bs64/sdar-gsm"
    raw = (receipt_path.parent / arm / run / "outputs.jsonl").read_bytes()
    if sha(raw) != receipt["outputs_sha256"]:
        raise ValueError("raw output receipt mismatch")

    target = root / "out" / f"{model}-{dataset}-{arm}.json"
    if target.exists():
        existing = json.loads(target.read_bytes())
        if existing["inference"] != receipt:
            raise ValueError("score already exists for different input")
        return
    rows = sorted((r for r in map(json.loads, raw.splitlines()) if r["first_pass"]),
                  key=lambda r: r["ordinal"])
    if [(r["ordinal"], r["task_id"]) for r in rows] != [
            (i, s["task_id"]) for i, s in enumerate(samples)]:
        raise ValueError("first-pass roster mismatch")
    config = root / "tokenizers" / model
    if json.loads((config / "tokenizer_config.json").read_bytes())["clean_up_tokenization_spaces"]:
        raise ValueError("tokenizer requires an additional cleanup step")
    tokenizer_path = config / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    texts = tokenizer.decode_batch([r["output_ids"] for r in rows], skip_special_tokens=True)
    if dataset == "gsm8k":
        detail = gsm8k(root, json.loads(manifest_raw), texts)
    elif dataset == "ifeval":
        detail = ifeval(root, samples, texts)
    else:
        detail = code(root, dataset, samples, texts)
    metrics = ("strict", "loose") if dataset == "ifeval" else ("raw", "audit")
    expected = {s["task_id"] for s in samples}
    for key in metrics:
        if set(detail[key]) != expected or any(type(v) is not bool for v in detail[key].values()):
            raise ValueError(f"invalid scoring verdicts: {key}")
    result = dict(
        schema="fixed-quality-score-v1", dataset=dataset, inference=receipt,
        total=len(expected), scores={key: sum(detail[key].values()) for key in metrics},
        empty=sum(not text.strip() for text in texts), tokenizer_sha256=sha(tokenizer_path.read_bytes()),
        detail=detail,
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as temp:
        print(json.dumps(result, sort_keys=True), file=temp)
    Path(temp.name).replace(target)
    print(target.name, result["scores"], "of", result["total"], flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
