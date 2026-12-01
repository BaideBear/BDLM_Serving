"""Rebuild one fixed-offer DiffusionGemma case from n164 raw evidence, CPU only.

This is not a cohort seal. The caller owns registration, receipt membership,
source attestation, and frozen90 completeness. No prompt/output IDs or text
are returned. Do not substitute receipts, rollups or worker logs for a tape.
"""

import argparse
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re


B, CAP, VOCAB = 256, 2048, 262144
LAYERS = 30
SHARED_KV = frozenset(range(5, LAYERS, 6))
PROJECTIONS = {f"{i}:{role}" for i in range(LAYERS) for role in ("q_proj", "k_proj", "v_proj")
               if role != "v_proj" or i not in SHARED_KV}
EOS, PAD = {1, 50, 106}, 0
SPECIAL = {0, 1, 2, 3, 4, 46, 47, 48, 49, 50, 51, 52, 98, 100, 101, 105, 106,
           255999, 256000, 258880, 258881, 258882, 258883, 258884}
SCORER_SHA = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
TOKENIZER_FILES = {
    "config.json": "13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506",
    "generation_config.json": "99334f763c3dbe8b161aeaca1c150a05344299fda2d2e4a0e1d342c744461200",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json": "a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200",
    "chat_template.jinja": "9aeb7eac68ad87bba7567e9d4597ff203e5609f1b427d9e823437d0142cc61bf",
}
IDENTITY = ("index", "dataset", "task_id", "seed")
METRICS = {"gsm8k": "numeric_exact_match", "math500": "math_verify_0.8.0_last_box",
           "humaneval": "humaneval_base_pass1"}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def unique_object(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "Duplicate raw JSON keys")
    return result


def invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def ints(value, label, *, limit=None, unique=False):
    check(isinstance(value, list) and all(type(n) is int and n >= 0 and
          (limit is None or n < limit) for n in value), f"Invalid {label}")
    check(not unique or len(set(value)) == len(value), f"Duplicate {label}")
    return value


def tokens(value):
    return ints(value, "token IDs", limit=VOCAB)


def rows(value, *, limit=None):
    return set(ints(value, "positions", limit=limit, unique=True))


def require_int(value, expected, label):
    check(type(value) is int and value == expected, f"Wrong {label}")


def work_tapes(raw, q, *, instrumented):
    """Select a real tape schema, never synthesize missing measurement hooks."""
    if instrumented:
        check(raw["provenance"]["offer"] == q and raw["provenance"]["cap"] == CAP,
              "Instrumented registration offer/cap")
        require_int(raw["layer_count"], LAYERS, "loaded decoder layers")
        pos = raw["positions"]
        check([x[0] for x in raw["decoder"]] == pos, "Instrumented decoder hook disagreement")
        ids = [tokens(x[1]) for x in raw["decoder"]]
        check(list(map(len, ids)) == list(map(len, pos)), "Instrumented decoder token width")
        return pos, raw["encoder"], raw["layers"], ids, list(map(digest, ids)), raw["output"], "ids"
    check(raw["hook_issue"] is None and raw["close_error"] is None, "Hook or request-close failure")
    pos = raw["decoder_positions"]
    check(raw["top_level_positions"] == pos, "Decoder hook disagreement")
    enc = [(t["positions"], t["input_ids"]) for t in raw["encoder"]]
    hashes = raw.get("decoder_input_hashes")
    if q == 256:
        check(isinstance(hashes, list) and len(hashes) == len(pos) and all(map(is_sha, hashes)),
              "Invalid H4 decoder input digests")
    else:
        check(hashes is None, "Unexpected H0 decoder input schema")
    return pos, enc, raw["projection_widths"], None, hashes, raw["output_ids"], (
        "recorded_sha256" if q == 256 else "not_recorded")


def check_score(recorded, dataset):
    check(isinstance(recorded, dict) and type(recorded.get("correct")) is bool and
          recorded.get("metric") == METRICS[dataset], "Missing or wrong registered score")
    if dataset == "humaneval":
        if recorded.get("timeout") is True:
            check(recorded["correct"] is False and "exit_code" not in recorded, "Invalid timeout score")
        else:
            check("timeout" not in recorded and type(recorded.get("exit_code")) is int and
                  recorded["correct"] is (recorded["exit_code"] == 0), "Invalid code exit score")
    else:
        check(all(k in recorded for k in ("extracted", "reference")), "Missing score values")


def rebuild_case(raw, *, q, task, arm="candidate", native_prompt_sha256=None,
                 native_prompt_ids=None, tokenizer=None, q64_source=None):
    """Return a fixed90_gate-compatible *row*, not a gate decision.

    ``task`` should come from frozen90.load_tasks. Native prompt SHA, when
    supplied, must come from independently bound native input evidence; never
    pass the candidate tape's digest here. ``tokenizer`` should come from
    load_tokenizer() for independent prompt re-tokenization and official
    rescoring. A caller with the bound IDs can compare them exactly using
    ``native_prompt_ids``. Missing evidence is explicit.
    """
    check(type(q) is int and q in (32, 64, 128, 256), "Unsupported offer")
    check(q64_source in ("A0", "A3") if q == 64 else q64_source is None,
          "Q64 requires explicit A0 or A3 raw schema")
    instrumented = q == 32 or q64_source == "A0"
    check(arm in ("parent", "candidate") and (q != 128 or arm == "candidate"),
          "Unsupported arm (H0 strict-parent archive lacks layer/argmax hooks)")
    check(raw["error"] is None, "Failed or unsealed request; no terminal bill")
    ident = {k: raw["identity"][k] for k in IDENTITY}
    check(all(type(v) is type(task[k]) and v == task[k] for k, v in ident.items()) and
          ident["dataset"] in METRICS, "Frozen task identity mismatch")
    pos, enc, projections, inputs, hashes, output, input_mode = work_tapes(raw, q, instrumented=instrumented)
    events, argmax = raw["events"], raw["argmax"]
    check(pos and enc and len(pos) == len(events) == len(argmax), "Incomplete decoder/encoder tape")
    widths = list(map(len, pos))
    check(set(projections) == PROJECTIONS, "Need q/k for all 30 layers and v only for non-shared KV")
    for label, tape in projections.items():
        check(ints(tape, label) == widths, f"Physical projection width drift: {label}")
    check(all(len(tokens(t)) == w for t, w in zip(argmax, widths)), "Paid argmax width mismatch")

    prompt = tokens(enc[0][1])
    origin = len(prompt)
    prompt_sha = digest(prompt)
    check(origin > 0 and enc[0][0] == list(range(origin)) and raw["prompt_sha256"] == prompt_sha,
          "Observed encoder prefill input mismatch")
    if instrumented:
        check(raw["prompt"] == prompt, "Instrumented prefill differs from processed prompt IDs")
    else:
        require_int(raw["prompt_q"], origin, "registered prompt width")
    if native_prompt_sha256 is not None:
        check(is_sha(native_prompt_sha256) and native_prompt_sha256 == prompt_sha, "Native prompt digest mismatch")
    if native_prompt_ids is not None:
        check(tokens(native_prompt_ids) == prompt, "Native prompt IDs differ from actual encoder input")
    eos, special = (raw["eos"], raw["special"]) if instrumented else (raw["eos_ids"], raw["special_ids"])
    check(set(tokens(eos)) == EOS and len(eos) == len(EOS) and
          set(tokens(special)) == SPECIAL and len(special) == len(SPECIAL),
          "Wrong pinned EOS/pad/tokenizer special IDs")

    debt, verified, committed, first = set(), [], [], []
    head = age = 0
    ei = 1
    work = [["encoder", origin]]
    admissions = []
    for tick, (event, physical, top) in enumerate(zip(events, pos, argmax)):
        base = origin + B * head
        width = len(physical)
        paid = rows(physical)
        check(0 < width <= B and physical == sorted(paid), f"Invalid paid positions at {tick}")
        for k, v in (("tick", tick), ("ordinal", head), ("offer", q), ("decoder_F", 1),
                     ("q", width), ("decoder_Q", width), ("history_Q", width)):
            require_int(event[k], v, f"event {tick} {k}")
        check(event["positions"] == physical and event["opened"] is None and not event["discarded"],
              f"Unexpected position or multi-head work at {tick}")
        part, = event["parts"]
        require_int(part["ordinal"], head, "part ordinal")
        local = rows(part["rows"], limit=B)
        sampled = rows(part["sampled"], limit=B)
        writes = set().union(*(rows(part[k], limit=B) for k in ("admitted", "revoked", "input_changed")))
        phase, route = part["phase"], event["route"]
        expected_routes = {"sample": {"dense_single" if q == B else "sparse"},
                           "drain": {"drain"}, "verify": {"verify", "verify_paid"}}
        check(route in expected_routes.get(phase, set()) and (phase == "sample") == bool(sampled)
              and (q != B or width == B) and (not verified or phase == "verify"),
              f"Unexpected sampler/verification phase at {tick}")
        check(paid == {base + p for p in local} and rows(event["sampled_absolute"]) == {base + p for p in sampled}
              and writes <= sampled <= local and rows(part["edited"], limit=B) <= writes
              and rows(event["written_absolute"]) == {base + p for p in writes},
              f"Unpaid sample or write at {tick}")
        require_int(part["age_before"], age, "sampler age before")
        old_age, age = age, age + bool(sampled)
        require_int(part["age_after"], age, "sampler age after")
        pre = rows(event["dirty_before_absolute"])
        post = rows(event["dirty_after_absolute"])
        check(pre == debt == {base + p for p in rows(part["dirty_before"], limit=B)}
              and set(sorted(debt)[:q]) <= paid and post == (debt - paid) | {base + p for p in writes}
              and post == {base + p for p in rows(part["dirty_after"], limit=B)},
              f"Dirty-row recurrence mismatch at {tick}")
        debt = post

        is_first = len(first) == head
        cert = event.get("full_admission")
        expanded = width > q
        check(expanded == (cert is not None), f"Overflow/certificate mismatch at {tick}")
        if is_first:
            check(old_age == 0 and not pre and phase == "sample" and sampled == local
                  and event["head_initialized_before"] == 0 and event["head_mask_before"] == B,
                  f"First projection is not a fresh head at {tick}")
            first.append(dict(tick=tick, ordinal=head, q=width, over=max(0, width-q),
                              decoder_input_sha256=None if hashes is None else hashes[tick]))
        check(expanded == (is_first and head > 0 and q < B and arm == "candidate"),
              f"Expansion outside the first projection of a later head at {tick}")
        if expanded:
            check(width == B and cert["explainable"] is True and cert["rows"] == list(range(B))
                  and cert["parent_rows"] == list(range(q))
                  and cert["accepted_at_entry"] == []
                  and cert["over_parent_rows"] == list(range(q, B)), "Bad full-admission row partition")
            for k, v in (("ordinal", head), ("nominal_q", q), ("physical_q", B),
                         ("eligible_rows", B), ("valid_rows", B)):
                require_int(cert[k], v, f"admission {k}")
            if instrumented:
                cold = raw["entry"][str(tick)]
                check(cold["ids"] == inputs[tick] and cold["debt"] == cold["accepted"] == []
                      and cold["age"] == cold["sc"] == 0, "Instrumented fresh-entry input mismatch")
            admissions.append(tick)

        work.append(["decoder", width])
        if phase == "verify":
            check(part["rows"] == list(range(len(verified), len(verified)+width))
                  and len(verified)+width <= B and not EOS.intersection(verified),
                  f"Gap or resumed verification after EOS at {tick}")
            verified.extend(top)
        ef = event["encoder_F"]
        check(type(ef) is int and ef in (0, 1) and event["encoded"] is bool(ef), "Encoder event count")
        require_int(event["encoder_Q"], B*ef, "encoder width")
        require_int(event["generation_F"], 1+ef, "generation calls")
        require_int(event["physical_generation_Q"], width+B*ef, "physical generation Q")
        if q == B:
            boundary = raw["ordinal_boundary"]
            check(len(boundary) == len(events) and boundary[tick] == dict(
                pre=head, post=head+ef, enc_calls=ef, event=head, terminal=tick == len(events)-1),
                "H4 measured ordinal/encoder/terminal boundary disagreement")
        if ef:
            check(phase == "verify" and not debt and len(verified) == B and not EOS.intersection(verified)
                  and ei < len(enc) and enc[ei][0] == list(range(base, base+B))
                  and tokens(enc[ei][1]) == verified, f"Encoder did not consume paid verified tokens at {tick}")
            committed.extend(verified)
            work.append(["encoder", B])
            verified, head, age, ei = [], head+1, 0, ei+1

    check(not debt and ei == len(enc) and verified and (not instrumented or raw["work"] == work),
          "Incomplete terminal bill or unaccounted forward")
    if instrumented:
        check(set(raw["entry"]) == {str(t["tick"]) for t in first[1:]}, "Unexpected first-entry records")
    stop = next((i for i, n in enumerate(verified, 1) if n in EOS), None)
    ids = committed + verified[:stop]
    check(ids == tokens(output) and 0 < len(ids) <= CAP, "Returned IDs differ from physical verify tape")
    check(stop is not None or (len(verified) == B and len(ids) == CAP), "Neither paid EOS nor length cap")

    score = raw["score"]
    check_score(score, ident["dataset"])
    rescored = False
    if tokenizer is not None:
        check(set(tokenizer.all_special_ids) | EOS | {PAD} == SPECIAL, "Tokenizer special IDs drift")
        expected = tokenizer.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                                 tokenize=True, add_generation_prompt=True, return_dict=True)
        check(expected["input_ids"] == prompt, "Pinned native template differs from observed encoder input")
        rescore(ids, task, tokenizer, score)
        rescored = True

    later = first[1:]
    over = sum(t["over"] for t in later)
    expanded_q = sum(widths[t] for t in admissions)
    limitations = {
        "archived_native_input": None if native_prompt_sha256 is not None or native_prompt_ids is not None else
        "No independently bound archived native input digest supplied; template replay is not native hook evidence.",
        "decoder_inputs": {"ids": "Token IDs observed; RNG/KV/self-conditioning not independently replayed.",
                           "recorded_sha256": "Digests recorded, but underlying decoder input IDs absent.",
                           "not_recorded": "Decoder input IDs and digests were not recorded."}[input_mode],
        "trajectory": "Hook/event consistency only; logits, sampler state and parent counterfactual not replayed.",
    }
    return dict(ident, q=q, arm=arm, N=sum(i not in SPECIAL for i in ids), F=len(pos)+ei-1,
                Q=sum(widths), peak=max(widths), decoder_F=len(pos), encoder_F=ei-1,
                encoder_Q=B*(ei-1), prefill_Q=origin, over=over, build_Q=expanded_q,
                rolling_Q=sum(widths)-expanded_q,
                later_first_full_F=sum(t["q"] == B for t in later),
                later_first_full_Q=sum(t["q"] for t in later if t["q"] == B),
                extra_full_admission_F=len(admissions), first_projections=first,
                projection_modules=len(projections), decoder_layers=LAYERS,
                output_ids_sha256=digest(ids), output_length=len(ids), prompt_sha256=prompt_sha,
                terminal="eos" if stop is not None else "cap", correct=score["correct"],
                official_rescore_verified=rescored, template_prompt_verified=rescored,
                native_prompt_verified=native_prompt_sha256 is not None or native_prompt_ids is not None,
                decoder_input_evidence=input_mode, decoder_input_hashes=hashes, limitations=limitations)


def rescore(ids, task, tokenizer, recorded):
    from bdlm_serving.evaluation import scoring

    check(sha256(Path(scoring.__file__).read_bytes()).hexdigest() == SCORER_SHA, "Scorer source drift")
    if task["dataset"] == "math500":
        check(version("math-verify") == "0.8.0", "Wrong math-verify version")
    # Use the official scorer, including bwrap for HumanEval. Runtime errors
    # are not incorrect answers. stderr is diagnostic, not part of the grade.
    actual = scoring.score(tokenizer.decode(ids, skip_special_tokens=True), task)
    check_score(actual, task["dataset"])
    check({k: v for k, v in actual.items() if k != "stderr"} ==
          {k: v for k, v in recorded.items() if k != "stderr"}, "Official rescore mismatch")


def load_tokenizer(checkpoint):
    """Read only pinned metadata/tokenizer files; never open model weights."""
    from transformers import AutoTokenizer, __version__

    check(__version__ == "5.12.0", "Wrong tokenizer runtime (need transformers 5.12.0)")
    checkpoint = Path(checkpoint)
    for name, pin in TOKENIZER_FILES.items():
        check(sha256((checkpoint / name).read_bytes()).hexdigest() == pin, f"Tokenizer file drift: {name}")
    return AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)


def audit_case(path, *, expected_raw_sha256=None, **kwargs):
    """Audit JSON or gzip JSON; expected SHA is over stored bytes (gzip as stored)."""
    data = Path(path).read_bytes()
    sha = sha256(data).hexdigest()
    if expected_raw_sha256 is not None:
        check(expected_raw_sha256 == sha, "Raw tape digest mismatch")
    raw = json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data,
                     object_pairs_hook=unique_object, parse_constant=invalid_constant)
    try:
        row = rebuild_case(raw, **kwargs)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"Malformed raw tape: {exc}") from exc
    row["raw_sha256"] = sha
    row["raw_sha256_verified"] = expected_raw_sha256 is not None
    return row


def main():
    from bdlm_serving.evaluation.frozen90 import load_tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int, choices=range(90))
    parser.add_argument("--q", required=True, type=int, choices=(32, 128, 256))
    parser.add_argument("--arm", choices=("parent", "candidate"), default="candidate")
    parser.add_argument("--expected-raw-sha256")
    parser.add_argument("--native-prompt-sha256")
    parser.add_argument("--checkpoint", type=Path, help="Enable CPU tokenizer replay and official rescoring")
    args = parser.parse_args()
    row = audit_case(args.path, q=args.q, arm=args.arm, task=load_tasks(args.samples)[args.index],
                     expected_raw_sha256=args.expected_raw_sha256, native_prompt_sha256=args.native_prompt_sha256,
                     tokenizer=load_tokenizer(args.checkpoint) if args.checkpoint else None)
    print(json.dumps(row, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
