"""Freeze a separate 90-question response-sampling cohort from author data."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import tarfile

from . import frozen90

ROOT = frozen90.MANIFEST.parent.parent / "response_extension"
MANIFEST = ROOT / "manifest.json"
MMLU_SEED = 20261201
MBPP_SEED = 20261202
MMLU_PATH = re.compile(r"data/test/([a-z0-9_]+)_test\.csv")
MBPP_REVISION = "64170b92c64837f51cec8bae8ac48bf6da8e6b54"


def sha(data):
    return sha256(data).hexdigest()


def sample_indices(size, count, seed):
    """Partial Fisher-Yates. Rejection avoids modulo bias; no subject weights."""
    rng = random.Random(seed)
    indices = list(range(size))
    for i in range(count):
        remaining = size - i
        while True:
            offset = rng.getrandbits(remaining.bit_length())
            if offset < remaining:
                break
        j = i + offset
        indices[i], indices[j] = indices[j], indices[i]
    return indices[:count]


def mmlu_population(path):
    result, members = [], {}
    with tarfile.open(path, "r:*") as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            match = MMLU_PATH.fullmatch(member.name)
            if not match:
                continue
            if not member.isfile() or match[1] in members:
                raise ValueError("Invalid or repeated MMLU subject")
            blob = archive.extractfile(member).read()
            members[match[1]] = sha(blob)
            for i, row in enumerate(csv.reader(io.StringIO(blob.decode("utf-8-sig")))):
                if len(row) != 6 or row[-1] not in "ABCD" or len(row[-1]) != 1:
                    raise ValueError(f"Invalid MMLU test row: {member.name}:{i}")
                question, *choices, ref = row
                options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", choices))
                result.append(dict(task_id=f"mmlu/{match[1]}/test/{i}",
                                   dataset="mmlu", subject=match[1],
                                   prompt=f"{question}\n\n{options}\n\nReply with only the letter A, B, C, or D.",
                                   reference=ref, source={}))
    if len(members) != 57 or len(result) != 14042:
        raise ValueError(f"Incomplete MMLU test pool: {len(members)} subjects, {len(result)} rows")
    return result, members


def mbpp_population(path):
    rows = sorted(json.loads(path.read_bytes()), key=lambda row: row["task_id"])
    result = []
    for row in rows:
        n = row["task_id"]
        if not 11 <= n <= 510:
            continue
        tests, imports = row["test_list"], row.get("test_imports", [])
        if not tests or not all(isinstance(s, str) for s in imports + tests):
            raise ValueError(f"Invalid MBPP tests: {n}")
        prompt = ("Write a Python solution to the following task. Return only Python code.\n\n"
                  + row["prompt"] + "\n\nYour code should pass these tests:\n"
                  + "\n".join(imports + tests))
        result.append(dict(task_id=f"mbpp/sanitized/test/{n}", dataset="mbpp",
                           prompt=prompt, reference="",
                           source=dict(test_list=tests, test_imports=imports)))
    if len(result) != 257 or len({r["task_id"] for r in result}) != len(result):
        raise ValueError(f"Unexpected sanitized MBPP test population: {len(result)}")
    return result


def freeze(mmlu_path, mbpp_path):
    mmlu, members = mmlu_population(mmlu_path)
    mbpp = mbpp_population(mbpp_path)
    rows = []
    for pool, n, seed in ((mbpp, 30, MBPP_SEED), (mmlu, 60, MMLU_SEED)):
        for idx in sample_indices(len(pool), n, seed):
            i = 90 + len(rows)
            rows.append(dict(pool[idx], index=i, source_index=idx, seed=17000+i))
    payload = dict(cohort="mbpp30-mmlu60-v1", samples=rows)
    manifest = dict(
        schema="response-extension-v1", cohort=payload["cohort"],
        original90_sha256=json.loads(frozen90.MANIFEST.read_text())["samples_sha256"],
        samples_sha256=sha(frozen90.encoded(payload)),
        sampling="partial Fisher-Yates with Python Random(seed).getrandbits rejection",
        sources=dict(
            mmlu=dict(url="https://people.eecs.berkeley.edu/~hendrycks/data.tar",
                      sha256=file_sha(mmlu_path), seed=MMLU_SEED, population=len(mmlu),
                      split="test", subject_files_sha256=members,
                      subject_counts=dict(sorted(Counter(r["subject"] for r in rows
                                                         if r["dataset"] == "mmlu").items()))),
            mbpp=dict(url=f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_REVISION}/mbpp/sanitized-mbpp.json",
                      revision=MBPP_REVISION, sha256=file_sha(mbpp_path), seed=MBPP_SEED,
                      population=len(mbpp), split="sanitized test (task IDs 11-510)")),
        samples=[dict(frozen90.register(r), **({"subject": r["subject"]} if "subject" in r else {}))
                 for r in rows])
    return manifest, payload


def file_sha(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tasks(path, cohort):
    if cohort == "frozen90":
        return {r["index"]: r for r in frozen90.load_tasks(path)}
    if cohort != "extension90":
        raise ValueError(f"Unknown cohort: {cohort}")
    manifest = json.loads(MANIFEST.read_text())
    raw = path.read_bytes()
    if sha(raw) != manifest["samples_sha256"]:
        raise ValueError("Not the registered extension snapshot")
    rows = json.loads(raw)["samples"]
    entries = [dict(frozen90.register(r), **({"subject": r["subject"]} if "subject" in r else {}))
               for r in rows]
    if entries != manifest["samples"] or [r["index"] for r in rows] != list(range(90, 180)):
        raise ValueError("Extension membership mismatch")
    return {r["index"]: r for r in rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mmlu", type=Path, required=True)
    p.add_argument("--mbpp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--register", action="store_true")
    a = p.parse_args()
    manifest, payload = freeze(a.mmlu, a.mbpp)
    if a.register:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("xb") as f:
            f.write(frozen90.encoded(manifest))
    elif manifest != json.loads(MANIFEST.read_text()):
        raise ValueError("Published cohort does not reproduce")
    with a.out.open("xb") as f:
        f.write(frozen90.encoded(payload))


if __name__ == "__main__":
    main()
