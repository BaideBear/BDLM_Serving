"""Freeze a paired ShareGPT throughput corpus without redistributing chat text."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re

SCHEMA = "sharegpt-serving-workload/v1"
SEED = 20261208
COUNT = 1024
PROMPT_LIMIT = 736
CAP = 512


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode()


def verified(path, manifest):
    expected = os.environ.get("BDLM_SHAREGPT_MANIFEST_SHA256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("ShareGPT requires the same pinned manifest SHA-256 for both arms")
    samples = manifest.get("samples")
    if (manifest.get("schema"), manifest.get("task"), manifest.get("count"),
            manifest.get("max_new_tokens")) != (SCHEMA, "sharegpt", COUNT, CAP):
        raise ValueError("ShareGPT serving protocol mismatch")
    if not isinstance(samples, list) or len(samples) != COUNT:
        raise ValueError("Incomplete ShareGPT corpus")
    if sha256(canonical(samples)).hexdigest() != manifest.get("samples_sha256"):
        raise ValueError("ShareGPT sample digest mismatch")
    if len({row["task_id"] for row in samples}) != COUNT:
        raise ValueError("Duplicate ShareGPT request IDs")
    if len({row["prompt"] for row in samples}) != COUNT:
        raise ValueError("Duplicate ShareGPT prompts")
    if any(row["reference"] != {"scoring": "not_applicable"} for row in samples):
        raise ValueError("ShareGPT serving input is not a grading corpus")
    return True


def sample(rows, prompt_lengths, *, count=COUNT, seed=SEED, limit=PROMPT_LIMIT):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    samples, ids, lengths = [], [], []
    excluded = Counter()
    seen = set()
    for index in order:
        row = rows[index]
        turns = row.get("conversations", row.get("conversation", ()))
        if (not isinstance(turns, list) or len(turns) < 2
                or turns[0].get("from", turns[0].get("role")) not in ("human", "user")
                or turns[1].get("from", turns[1].get("role")) not in ("gpt", "assistant")):
            excluded["not_initial_user_assistant_pair"] += 1
            continue
        prompt, reply = turns[0].get("value"), turns[1].get("value")
        if (not isinstance(prompt, str) or not isinstance(reply, str)
                or not prompt.strip() or not reply.strip() or "\x00" in prompt
                or "<|mask|>" in prompt or "[MASK]" in prompt):
            excluded["invalid_turn"] += 1
            continue
        if prompt in seen:
            excluded["duplicate_prompt"] += 1
            continue
        try:
            prompt_rows = prompt_lengths(prompt)
        except UnicodeError:
            excluded["invalid_unicode"] += 1
            continue
        if prompt_rows is None or min(prompt_rows) < 2 or max(prompt_rows) > limit:
            excluded["prompt_token_limits"] += 1
            continue
        seen.add(prompt)
        ids.append(index)
        lengths.append(prompt_rows)
        samples.append(dict(task_id=f"sharegpt/{index}", prompt=prompt,
                            reference={"scoring": "not_applicable"}, seed=seed + len(samples)))
        if len(samples) == count:
            return samples, ids, lengths, dict(excluded)
    raise ValueError(f"Only {len(samples)} ShareGPT conversations qualify, expected {count}")


def prepare(source, llada, sdar, output):
    from release.llada_gsm.workload import MASK_ID, load_llada_tokenizer
    from release.sdar_gsm.cli import _tokenizer
    from release.sdar_gsm.workload import _tokenize
    from importlib import import_module

    lt = load_llada_tokenizer(llada)
    st = _tokenizer(sdar)
    sdar_mask = import_module("experiments.sdar-serving.native_sdar_sglang").MASK_ID

    def lengths(prompt):
        l_ids = lt.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=True, add_generation_prompt=True)
        s_ids, _ = _tokenize(st, prompt)
        if MASK_ID in l_ids or sdar_mask in s_ids:
            return None
        return len(l_ids), len(s_ids)

    with source.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        source_sha256 = digest.hexdigest()
        handle.seek(0)
        rows = json.load(handle)
    samples, indexes, lens, excluded = sample(rows, lengths)
    manifest = dict(schema=SCHEMA, task="sharegpt", count=COUNT, max_new_tokens=CAP,
                    samples=samples, samples_sha256=sha256(canonical(samples)).hexdigest())
    blob = canonical(manifest) + b"\n"
    selection = dict(schema="sharegpt-selection/v1", source=source.name,
                     source_sha256=source_sha256, source_rows=len(rows), seed=SEED,
                     count=COUNT, source_indexes=indexes, max_prompt_tokens=PROMPT_LIMIT,
                     max_new_tokens=CAP, rejected_before_selection=excluded,
                     manifest_sha256=sha256(blob).hexdigest())
    for model, column in zip(("llada", "sdar"), zip(*lens)):
        selection[model] = dict(min=min(column), max=max(column),
                                mean=sum(column) / COUNT, total=sum(column))
    with output.open("xb") as handle:
        handle.write(blob)
    with output.with_name("selection.json").open("xb") as handle:
        handle.write(canonical(selection) + b"\n")
    print(json.dumps({key: value for key, value in selection.items() if key != "source_indexes"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "llada", "sdar", "output"):
        p.add_argument(name, type=Path)
    prepare(**vars(p.parse_args()))
