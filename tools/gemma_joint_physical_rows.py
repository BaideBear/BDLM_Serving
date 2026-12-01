#!/usr/bin/env python3
"""Rebuild Q512 Gemma two-block physical rows from n164 raw tapes, CPU only.

This is the Q512 companion to ``gemma_fixed_physical_rows.py``. The Q32/
Q128/Q256 single-block reconstruction is deliberately not reused as the
row contract: Q512 can carry two physically active 256-row canvases in one
forward, a half-gate tail spawn, head verification plus tail drain, rebuild
forwards, discarded tails after head EOS, and 85 real q/k/v projections.

The tool never loads model weights and never runs generation. It reads raw
tapes, binds the independent native input tensor by its full-tensor digest,
and optionally performs the official CPU rescore with the pinned scorer.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from tools import gemma_fixed_physical_rows as physical
from tools.fixed_admission_rows import FAMILY, MANIFEST_SHA, SAMPLES


Q = 512
B = physical.B
HALF = B // 2
CAP = physical.CAP
COMMIT = "6175e24b37d81d55361b0565ef107ad1e04f3cb6"
EXECUTOR = "5681908c23b5549b8fbf26b75aea0bb3fc15947337bd672aff8e0b149adc8530"
SOURCE = "ee789b4d0664047eaf937752c506e8d0dfdc132391494a75c01dc90db0e925cd"
CHECKPOINT = "ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53"
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
SCORER = physical.SCORER_SHA
PROFILE = "dense_stop_joint_verified_eos"
UUID = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"

NATIVE_COMPLETE = "146a0c7b2ceb5b998786c99e9f5ad32168234da6c0258c3657eefe8e8659f72c"
NATIVE_REGISTRATION = "9abf5dec592f978b4b8c9ad82ab19d9d4956c61d8e5f5ac6e259bb6714538d0e"
NATIVE_QUALIFIED_SIX = "e85836e5e4099fed151e65ba1450aacc9c81a76b8f5edb6d32f6539a0f340afe"
NATIVE_RECEIPTS = "b95a7a3aec58ac20e2abe98b7ef5f4932e0a643674c6ac9469bc26096a1bdb02"
INPUT_DIGEST_SOURCE = "68747ff8c4d7c46ebc2df48dd2b99f2acca13c752ef1ee4c7db166fc600ec2a7"
PROCESSOR_CONFIG = "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c"

check = physical.check
digest = physical.digest
parse = physical.unique_object


def read_json(path: Path, expected: str | None = None) -> tuple[dict, str]:
    data = path.read_bytes()
    found = sha256(data).hexdigest()
    check(expected is None or found == expected, f"Digest mismatch: {path}")
    return json.loads(
        data, object_pairs_hook=physical.unique_object,
        parse_constant=physical.invalid_constant,
    ), found


def blob(path: Path, expected: str | None = None) -> tuple[bytes, str]:
    data = path.read_bytes()
    found = sha256(data).hexdigest()
    check(expected is None or found == expected, f"Digest mismatch: {path}")
    return data, found


def read_ledger(path: Path, expected: str | None = None) -> list[dict]:
    data, _ = blob(path, expected)
    check(data.endswith(b"\n"), f"Truncated ledger: {path}")
    return [json.loads(line, object_pairs_hook=physical.unique_object,
                       parse_constant=physical.invalid_constant)
            for line in data.splitlines()]


def current_projection_modules(layers: dict) -> set[str]:
    check(isinstance(layers, dict), "layers must be a dict")
    return set(layers)


def q512_tapes(raw: dict):
    """Validate and unpack the raw Q512 tape without interpreting logits."""
    check(raw.get("error") is None, "Failed or unsealed request")
    events = raw.get("events")
    argmax = raw.get("argmax")
    decoder = raw.get("decoder")
    encoder = raw.get("encoder")
    positions = raw.get("positions")
    check(isinstance(events, list) and events, "Missing events")
    check(isinstance(argmax, list) and len(argmax) == len(events), "Argmax/event length")
    check(isinstance(decoder, list) and len(decoder) == len(events), "Decoder/event length")
    check(isinstance(encoder, list) and encoder, "Missing encoder tape")
    check(isinstance(positions, list) and len(positions) == len(events), "Position/event length")
    widths = [len(p) for p in positions]
    check(all(0 < w <= Q and p == sorted(set(p)) for p, w in zip(positions, widths)),
          "Invalid event positions/width")
    check(raw.get("layer_count") == physical.LAYERS, "Decoder layer count")
    layers = raw.get("layers")
    check(set(layers or {}) == physical.PROJECTIONS,
          "Need exactly 30 q_proj, 30 k_proj and 25 v_proj projections")
    for name, tape in layers.items():
        check(physical.ints(tape, name) == widths, f"Projection width drift: {name}")
    tops = []
    for i, (top, width) in enumerate(zip(argmax, widths)):
        check(len(top) == width, f"Argmax width mismatch at {i}")
        tops.append(physical.tokens(top))
    dec = []
    for i, (entry, pos) in enumerate(zip(decoder, positions)):
        check(isinstance(entry, list) and len(entry) == 2, f"Decoder hook at {i}")
        p, ids = entry
        check(physical.ints(p, "decoder positions", unique=True) == pos,
              f"Decoder positions disagree at {i}")
        check(len(physical.tokens(ids)) == len(pos), f"Decoder input width at {i}")
        dec.append((p, physical.tokens(ids)))
    prompt = physical.tokens(encoder[0][1])
    origin = len(prompt)
    check(encoder[0][0] == list(range(origin)), "Prefill positions")
    check(raw.get("prompt") == prompt, "Processed prompt IDs differ from raw prompt")
    check(raw.get("prompt_sha256") == digest(prompt), "Prompt digest")
    check(len(raw.get("eos", [])) == len(physical.EOS)
          and set(physical.tokens(raw["eos"])) == physical.EOS, "EOS IDs")
    check(len(raw.get("special", [])) == len(physical.SPECIAL)
          and set(physical.tokens(raw["special"])) == physical.SPECIAL, "Special IDs")
    output = physical.tokens(raw.get("output"))
    return events, positions, widths, tops, dec, encoder, prompt, origin, output


def validate_provenance(raw: dict) -> dict:
    prov = raw.get("provenance")
    check(isinstance(prov, dict), "Missing provenance")
    check(prov.get("commit") == COMMIT, "Wrong fixed source commit")
    check(prov.get("offer") == Q and prov.get("cap") == CAP, "Wrong offer/cap")
    check(prov.get("profile") == PROFILE, "Wrong profile")
    check(prov.get("executor_sha256") == EXECUTOR, "Wrong executor")
    check(prov.get("source_sha256") == SOURCE, "Wrong source manifest")
    check(prov.get("checkpoint_manifest") == CHECKPOINT, "Wrong checkpoint manifest")
    check(prov.get("samples_sha256") == SAMPLES_SHA, "Wrong samples digest")
    check(prov.get("scorer_sha256") == SCORER, "Wrong scorer")
    check(prov.get("uuid") == UUID, "Wrong physical GPU")
    check(prov.get("dtype") == "bf16" and prov.get("attn") == "sdpa"
          and prov.get("experts") == "grouped_mm", "Wrong runtime settings")
    return prov


def _part_local(part: dict, key: str) -> set[int]:
    return physical.rows(part[key], limit=B)


def _event_dirty(part: dict, debt: set[int], base: int, key: str) -> set[int]:
    return {p - base for p in debt if base <= p < base + B}


def rebuild_case(raw: dict, *, task: dict, arm: str = "candidate",
                 native_prompt_ids: list[int] | None = None,
                 tokenizer=None) -> dict:
    """Return one fixed90_gate-compatible row, not a gate decision.

    ``native_prompt_ids`` must come from the independently bound native tensor
    replay (see ``native_bindings``). ``tokenizer`` enables the official CPU
    rescore and the pinned template check.
    """
    check(arm in ("parent", "candidate"), "Unsupported arm")
    validate_provenance(raw)
    ident = {k: raw["identity"][k] for k in physical.IDENTITY}
    check(all(type(v) is type(task[k]) and v == task[k] for k, v in ident.items()),
          "Frozen task identity mismatch")
    events, positions, widths, tops, dec, enc, prompt, origin, output = q512_tapes(raw)
    check(all(len(t) == w for t, w in zip(tops, widths)), "Paid argmax width mismatch")

    if native_prompt_ids is not None:
        check(physical.tokens(native_prompt_ids) == prompt,
              "Native prompt IDs differ from the Q512 processed prompt")
    if tokenizer is not None:
        expected = tokenizer.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True, add_generation_prompt=True, return_dict=True,
        )["input_ids"]
        check(expected == prompt, "Pinned tokenizer template differs from encoder input")
    else:
        expected = None

    debt: set[int] = set()
    verified: list[int] = []
    committed: list[int] = []
    ages: dict[int, int] = {}
    seen: set[int] = set()
    first: list[dict] = []
    admissions: list[int] = []
    discarded: list[dict] = []
    successor_first_tick = None
    open_tail = None
    terminal_seen = False
    head = 0
    ei = 1
    work = [["encoder", origin]]

    for tick, (event, physical_pos, top, decoder_entry) in enumerate(
            zip(events, positions, tops, dec)):
        check(not terminal_seen, f"Event after terminal EOS at {tick}")
        q = len(physical_pos)
        check(event.get("tick") == tick, f"Wrong tick at {tick}")
        check(event.get("offer") == Q, f"Wrong offer at {tick}")
        check(event.get("decoder_F") == 1 and event.get("decoder_Q") == q
              and event.get("history_Q") == q and event.get("q") == q,
              f"Wrong decoder bill at {tick}")
        check(event.get("positions") == physical_pos, f"Event positions drift at {tick}")
        check(decoder_entry[0] == physical_pos, f"Decoder hook positions at {tick}")
        check(event.get("ordinal") == head, f"Head ordinal drift at {tick}")
        check(event.get("opened") is None or type(event["opened"]) is int,
              f"Invalid opened field at {tick}")
        ef = event.get("encoder_F")
        check(type(ef) is int and ef in (0, 1), f"Invalid encoder count at {tick}")
        check(event.get("encoded") is bool(ef), f"encoded/encoder_F mismatch at {tick}")
        check(event.get("encoder_Q") == B * ef, f"Encoder width at {tick}")
        check(event.get("generation_F") == 1 + ef, f"Generation F at {tick}")
        check(event.get("physical_generation_Q") == q + B * ef,
              f"Physical generation Q at {tick}")

        parts = event.get("parts")
        check(isinstance(parts, list) and 1 <= len(parts) <= 2, f"Part count at {tick}")
        ordinals = [p["ordinal"] for p in parts]
        check(ordinals[0] == head, f"First part ordinal at {tick}")
        if len(parts) == 2:
            check(ordinals[1] == head + 1, f"Second part ordinal at {tick}")
        check(len(set(ordinals)) == len(ordinals), f"Duplicate part ordinal at {tick}")

        selected: set[int] = set()
        sampled_abs: set[int] = set()
        written_abs: set[int] = set()
        part_verify_slices: list[tuple[dict, set[int], list[int]]] = []
        for part in parts:
            ordinal = part["ordinal"]
            base = origin + B * ordinal
            local = physical.rows(part["rows"], limit=B)
            sampled = physical.rows(part["sampled"], limit=B)
            writes = set().union(*(
                physical.rows(part[k], limit=B) for k in
                ("admitted", "revoked", "input_changed")
            ))
            edited = physical.rows(part["edited"], limit=B)
            check(edited <= writes, f"Edited without write at {tick}/{ordinal}")
            check(sampled <= local and writes <= sampled,
                  f"Unpaid or out-of-plan sample/write at {tick}/{ordinal}")
            selected |= {base + p for p in local}
            sampled_abs |= {base + p for p in sampled}
            written_abs |= {base + p for p in writes}

            is_new = ordinal not in seen
            require = part["phase"]
            check(require in ("sample", "drain", "verify", "rebuild"),
                  f"Unknown part phase at {tick}/{ordinal}")
            check((require == "sample") == bool(sampled),
                  f"Sample/phase mismatch at {tick}/{ordinal}")
            if is_new:
                check(part["age_before"] == 0,
                      f"New canvas does not start at age zero at {tick}/{ordinal}")
                check(local == set(range(B)) and sampled == local,
                      f"New canvas is not a full sampled canvas at {tick}/{ordinal}")
                seen.add(ordinal)
                ages[ordinal] = 0
            check(ages.get(ordinal) == part["age_before"],
                  f"Age before mismatch at {tick}/{ordinal}")
            ages[ordinal] = part["age_after"]
            check(part["age_after"] == part["age_before"] + bool(sampled),
                  f"Age after mismatch at {tick}/{ordinal}")

            pre_local = _event_dirty(part, debt, base, "dirty_before")
            check(_part_local(part, "dirty_before") == pre_local,
                  f"Dirty-before partition at {tick}/{ordinal}")

            if require == "sample":
                check(event["route"] in ("dense_single", "dense_joint",
                                         "dense_head_debt", "rebuild_sample"),
                      f"Sample route at {tick}/{ordinal}")
                check(local == set(range(B)),
                      f"Q512 sample is not a full canvas at {tick}/{ordinal}")
            elif require == "drain":
                check(event["route"] in ("drain", "dense_joint",
                                         "dense_head_debt", "verify_joint_paid"),
                      f"Drain route at {tick}/{ordinal}")
                check(not sampled and not writes,
                      f"Drain sampled or wrote at {tick}/{ordinal}")
            elif require == "rebuild":
                check(event["route"] == "rebuild" and ordinal == head,
                      f"Rebuild route/ordinal at {tick}/{ordinal}")
                check(local == set(range(B)) and not sampled and not writes,
                      f"Rebuild not a full read-only canvas at {tick}/{ordinal}")
            elif require == "verify":
                check(event["route"] in ("verify", "verify_paid",
                                         "verify_joint_paid"),
                      f"Verify route at {tick}/{ordinal}")
                check(ordinal == head, f"Tail verify is not allowed at {tick}/{ordinal}")
                check(local == set(range(len(verified), len(verified) + len(local))),
                      f"Verification gap at {tick}/{ordinal}")
                check(len(verified) + len(local) <= B,
                      f"Verification overflow at {tick}/{ordinal}")
                check(not (set(verified) & physical.EOS),
                      f"Verification resumed after EOS at {tick}/{ordinal}")
                offset = physical_pos.index(base + min(local)) if local else 0
                slice_ids = top[offset:offset + len(local)]
                check(len(slice_ids) == len(local),
                      f"Argmax slice width at {tick}/{ordinal}")
                part_verify_slices.append((part, local, slice_ids))

        check(selected == set(physical_pos), f"Parts union != positions at {tick}")
        check(sampled_abs == physical.rows(event["sampled_absolute"]),
              f"Sampled-absolute mismatch at {tick}")
        check(written_abs == physical.rows(event["written_absolute"]),
              f"Written-absolute mismatch at {tick}")

        pre = physical.rows(event["dirty_before_absolute"])
        post = physical.rows(event["dirty_after_absolute"])
        check(pre == debt, f"Dirty-before global recurrence at {tick}")
        check(post == (debt - set(physical_pos)) | written_abs,
              f"Dirty-after global recurrence at {tick}")
        for part in parts:
            base = origin + B * part["ordinal"]
            check(_part_local(part, "dirty_after") == _event_dirty(
                part, post, base, "dirty_after"),
                f"Dirty-after partition at {tick}/{part['ordinal']}")
        debt = post

        # First appearance of each physical canvas.
        for part in parts:
            ordinal = part["ordinal"]
            if not any(f["ordinal"] == ordinal for f in first):
                first.append(dict(tick=tick, ordinal=ordinal, q=len(part["rows"]),
                                  over=max(0, len(part["rows"]) - Q),
                                  phase=part["phase"], route=event["route"]))

        opened = event.get("opened")
        if opened is not None:
            check(event["route"] == "dense_joint" and len(parts) == 2 and q == Q,
                  f"Tail opened outside a two-block joint call at {tick}")
            check(opened == head + 1 == ordinals[1],
                  f"Opened ordinal mismatch at {tick}")
            tail = parts[1]
            check(tail["phase"] == "sample"
                  and physical.rows(tail["rows"], limit=B) == set(range(B))
                  and physical.rows(tail["sampled"], limit=B) == set(range(B)),
                  f"Opened tail is not a full sample at {tick}")
            check(event.get("head_initialized_before") == B
                  and event.get("head_mask_before", B + 1) <= HALF,
                  f"Q512 half gate violated at {tick}")
            check(open_tail is None, f"Second tail opened at {tick}")
            open_tail = opened
        elif len(parts) == 2:
            check(open_tail == ordinals[1],
                  f"Two-block call without a resident tail at {tick}")

        cert = event.get("full_admission")
        if cert is not None:
            check(len(parts) == 1 and parts[0]["phase"] == "sample"
                  and parts[0]["ordinal"] > 0 and q == B
                  and physical_pos == list(range(origin + B * head,
                                                 origin + B * head + B)),
                  f"Admission is not a later full-head sample at {tick}")
            check(cert.get("explainable") is True
                  and cert.get("ordinal") == head
                  and cert.get("nominal_q") == Q
                  and cert.get("physical_q") == B
                  and cert.get("valid_rows") == B
                  and cert.get("eligible_rows") == B
                  and cert.get("rows") == list(range(B))
                  and cert.get("accepted_at_entry") == [],
                  f"Invalid admission certificate at {tick}")
            parent = physical.rows(cert.get("parent_rows", []), limit=B)
            check(parent and parent < set(range(B))
                  and physical.rows(cert.get("over_parent_rows", []), limit=B)
                  == set(range(B)) - parent,
                  f"Admission row partition at {tick}")
            admissions.append(tick)

        for part, local, slice_ids in part_verify_slices:
            check(not (set(verified) & physical.EOS),
                  f"Second verification slice after EOS at {tick}")
            verified.extend(slice_ids)
            stop = next((i + 1 for i, n in enumerate(verified)
                         if n in physical.EOS), None)
            if event.get("verified_eos_end") is not None:
                check(event["verified_eos_end"] == stop,
                      f"Recorded verified EOS end mismatch at {tick}")
            if stop is not None:
                terminal_seen = True

        work.append(["decoder", q])
        if ef:
            check(len(part_verify_slices) == 1 and len(verified) == B
                  and not debt and not (set(verified) & physical.EOS)
                  and ei < len(enc),
                  f"Encoder committed an incomplete/EOS head at {tick}")
            base = origin + B * head
            check(enc[ei][0] == list(range(base, base + B))
                  and physical.tokens(enc[ei][1]) == verified,
                  f"Encoder did not consume paid argmax at {tick}")
            committed.extend(verified)
            work.append(["encoder", B])
            verified = []
            promoted = event.get("promoted")
            if open_tail is not None:
                check(promoted == open_tail, f"Promotion mismatch at {tick}")
                head = promoted
                open_tail = None
            else:
                check(promoted is None, f"Promoted without resident tail at {tick}")
                head += 1
            ei += 1
        else:
            check(event.get("promoted") is None, f"Promotion without encoder at {tick}")

        disc = event.get("discarded") or []
        if disc:
            check(type(disc) is list and all(type(x) is int for x in disc),
                  f"Invalid discarded list at {tick}")
            check(open_tail is not None and disc == [open_tail],
                  f"Discarded tail is not the resident tail at {tick}")
            check(ef == 0, f"Encoder and discarded tail at {tick}")
            check(not any(p["ordinal"] in disc for p in parts),
                  f"Discarded tail still has a part at {tick}")
            tail_base = origin + B * disc[0]
            check(not any(tail_base <= p < tail_base + B for p in debt),
                  f"Discarded tail still carries debt at {tick}")
            check(any(n in physical.EOS for n in verified),
                  f"Tail discarded without head EOS at {tick}")
            discarded.append(dict(tick=tick, ordinals=list(disc)))
            open_tail = None
            terminal_seen = True
            check(tick == len(events) - 1,
                  "Discarded tail is not terminal")

        if successor_first_tick is None and any(
                p >= origin + B for p in physical_pos):
            successor_first_tick = tick
    check(ei == len(enc), "Unaccounted encoder tape")
    check(not debt, "Outstanding dirty rows at terminal")
    check(raw.get("work") == work, "Work ledger differs")
    check(len(dec) == len(events) and len(enc) == ei, "Tape length mismatch")
    check(raw.get("positions") == positions, "Top-level positions mismatch")
    stop = next((i + 1 for i, n in enumerate(verified) if n in physical.EOS), None)
    ids = committed + verified[:stop]
    check(ids == output, "Returned IDs differ from committed + verified argmax")
    check(0 < len(ids) <= CAP, "Invalid output length")
    check(stop is not None or len(ids) == CAP, "Neither paid EOS nor length cap")
    check(raw.get("work") == work, "Physical work mismatch")

    score = raw["score"]
    physical.check_score(score, ident["dataset"])
    rescored = False
    template_verified = False
    if tokenizer is not None:
        check(set(tokenizer.all_special_ids) | physical.EOS | {physical.PAD}
              == physical.SPECIAL, "Tokenizer special IDs drift")
        template_verified = expected == prompt
        physical.rescore(ids, task, tokenizer, score)
        rescored = True

    later = first[1:]
    over = sum(max(0, w - Q) for w in widths)
    build_q = sum(widths[t] for t in admissions)
    return dict(
        ident, q=Q, arm=arm,
        N=sum(t not in physical.SPECIAL for t in ids),
        F=len(positions) + (ei - 1),
        Q=sum(widths), peak=max(widths),
        decoder_F=len(positions), encoder_F=ei - 1,
        encoder_Q=B * (ei - 1), prefill_Q=origin,
        over=over, build_Q=build_q, rolling_Q=sum(widths) - build_q,
        later_first_full_F=sum(t["q"] == B for t in later),
        later_first_full_Q=sum(t["q"] for t in later if t["q"] == B),
        extra_full_admission_F=len(admissions),
        first_projections=[[t["tick"], t["ordinal"], t["q"], t["over"]]
                           for t in first],
        admissions=list(admissions), discarded=discarded,
        successor_first_tick=successor_first_tick,
        projection_modules=len(raw["layers"]), decoder_layers=physical.LAYERS,
        output_ids_sha256=digest(ids), output_length=len(ids),
        prompt_sha256=digest(prompt),
        terminal="eos" if stop is not None else "cap",
        correct=score["correct"],
        official_rescore_verified=rescored,
        template_prompt_verified=template_verified,
        native_prompt_verified=native_prompt_ids is not None,
        decoder_input_evidence="ids",
        limitations={
            "archived_native_input": None if native_prompt_ids is not None else
            "No independently bound native full-tensor input supplied.",
            "decoder_inputs": "Token IDs observed; RNG/KV/self-conditioning not replayed.",
            "trajectory": "Hook/event consistency only; logits, sampler state and parent counterfactual not replayed.",
        },
    )


def audit_case(path: Path, *, task: dict, arm: str = "candidate",
               expected_raw_sha256: str | None = None,
               native_prompt_ids: list[int] | None = None,
               tokenizer=None) -> dict:
    data = path.read_bytes()
    found = sha256(data).hexdigest()
    check(expected_raw_sha256 is None or found == expected_raw_sha256,
          "Raw tape digest mismatch")
    raw = json.loads(
        gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data,
        object_pairs_hook=physical.unique_object,
        parse_constant=physical.invalid_constant,
    )
    try:
        row = rebuild_case(raw, task=task, arm=arm,
                           native_prompt_ids=native_prompt_ids,
                           tokenizer=tokenizer)
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"Malformed Q512 raw tape: {exc}") from exc
    row["raw_sha256"] = found
    row["raw_sha256_verified"] = expected_raw_sha256 is not None
    return row


# ---------------------------------------------------------------------------
# Independent native input binding
# ---------------------------------------------------------------------------


def add_tensor(h, name, value):
    import torch
    if value is None:
        h.update(json.dumps([name, None]).encode())
        return
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name}: expected processor/model tensor")
    h.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
    h.update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())


def input_digest(data) -> str:
    h = sha256()
    for key in sorted(data):
        add_tensor(h, key, data[key])
    return h.hexdigest()


def load_processor(checkpoint: Path):
    from transformers import AutoProcessor, __version__
    check(__version__ == "5.12.0", "Wrong processor runtime")
    check(sha256((checkpoint / "processor_config.json").read_bytes()).hexdigest()
          == PROCESSOR_CONFIG, "Processor config drift")
    proc = AutoProcessor.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False)
    return proc


def replay_input(processor, task: dict, expected_sha: str) -> list[int]:
    data = processor.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}],
        tokenize=True, add_generation_prompt=True, return_dict=True,
        return_tensors="pt",
    )
    check(all(t.device.type == "cpu" for t in data.values() if t is not None),
          "Native processor tensors are not CPU")
    check(input_digest(data) == expected_sha,
          f"Native full-tensor digest mismatch: {task['index']}")
    ids = data["input_ids"]
    check(ids.ndim == 2 and ids.shape[0] == 1, "Native input is not batch one")
    return physical.tokens(ids[0].tolist())


def native_bindings(root: Path, tasks: list[dict], processor) -> tuple[dict[int, dict], dict]:
    complete, complete_sha = read_json(root / "complete.json", NATIVE_COMPLETE)
    reg, reg_sha = read_json(root / "registration.json", NATIVE_REGISTRATION)
    qual, qual_sha = read_json(root / "qualified-six.json", NATIVE_QUALIFIED_SIX)
    receipts, receipts_sha = blob(root / "receipts.ndjson", NATIVE_RECEIPTS)
    proof = digest(reg)
    check(sorted(reg["order"]) == list(range(90))
          and set(reg["arms"]) == {"native", "step", "paid"},
          "Native registration coverage")
    check(reg["samples"] == SAMPLES_SHA and reg["scorer"] == SCORER
          and reg["transformers"] == "5.12.0",
          "Native registration identity")
    check(complete["reg"] == proof and complete["indices"] == reg["order"]
          and complete["pairs"] == 90 and complete["endpoint_exact"] == 90
          and complete["matching_paid_prefix"] == 90,
          "Native completion is not exact frozen90")
    check(qual["reg"] == proof and qual["indices"] == reg["panel"]
          and qual["pairs"] == 6 and qual["endpoint_exact"] == 6
          and qual["matching_paid_prefix"] == 6 and qual["multiblock"] >= 2,
          "Native qualification mismatch")
    check(reg["order"][:6] == reg["panel"], "Native panel/order mismatch")
    ledger = []
    for line in receipts.splitlines():
        ledger.append(json.loads(line, object_pairs_hook=physical.unique_object,
                                 parse_constant=physical.invalid_constant))
    check([r["index"] for r in ledger] == reg["order"], "Native receipt coverage")
    check({p.name for p in (root / "pairs").glob("*.json")}
          == {f"{i:02}.json" for i in range(90)}, "Native pair coverage")

    result: dict[int, dict] = {}
    pair_hashes = {}
    for receipt in ledger:
        i = receipt["index"]
        check(i == tasks[i]["index"], "Native task identity")
        path = root / "pairs" / f"{i:02}.json"
        raw, pair_sha = read_json(path, receipt["raw_sha"])
        pair_hashes[path.name] = pair_sha
        check(raw["reg"] == proof and raw["paid_prefix"] is True
              and len(raw["matches"]) == 5
              and all(v is True for v in raw["matches"].values())
              and physical.is_sha(raw["input_sha"]),
              f"Unqualified native pair: {i}")
        for arm in reg["arms"]:
            a = raw["arms"][arm]
            check(a["metrics"] == receipt["arms"][arm]
                  and physical.digest(a["ids"]) == receipt["ids_sha"][arm]
                  and physical.digest(a["encoder"]) == receipt["encoder_sha"][arm],
                  f"Native arm seal drift: {i}/{arm}")
        ids = replay_input(processor, tasks[i], raw["input_sha"])
        check(len(ids) == receipt["arms"]["native"]["prefill_Q"],
              f"Native prefill width drift: {i}")
        result[i] = dict(input_sha=raw["input_sha"], pair_sha=pair_sha,
                         receipt_sha=digest(receipt), ids=ids)
    evidence = dict(
        root=str(root),
        complete_sha256=complete_sha,
        registration_sha256=reg_sha,
        qualified_six_sha256=qual_sha,
        receipts_sha256=receipts_sha,
        registration_digest=proof,
        pair_files_sha256=digest(pair_hashes),
        input_digest_source_sha256=INPUT_DIGEST_SOURCE,
        processor_config_sha256=PROCESSOR_CONFIG,
        tokenizer_files_sha256=physical.TOKENIZER_FILES,
    )
    return result, evidence


# ---------------------------------------------------------------------------
# Cohort document
# ---------------------------------------------------------------------------


FIELDS = (
    "index", "dataset", "task_id", "seed", "correct", "terminal",
    "N", "F", "Q", "peak", "over", "build_Q", "decoder_F", "encoder_F",
    "encoder_Q", "prefill_Q", "rolling_Q", "extra_full_admission_F",
    "later_first_full_F", "later_first_full_Q", "successor_first_tick",
    "output_ids_sha256",
)


def compact_row(row: dict) -> dict:
    result = {k: row[k] for k in FIELDS}
    result["first_projections"] = row["first_projections"]
    result["discarded"] = row["discarded"]
    result["admissions"] = row["admissions"]
    result["prompt_sha256"] = row["prompt_sha256"]
    result["decoder_input_evidence"] = row["decoder_input_evidence"]
    result["raw_sha256"] = row["raw_sha256"]
    result["raw_sha256_verified"] = row["raw_sha256_verified"]
    result["receipt_sha256"] = row["receipt_sha256"]
    result["native_input_sha256"] = row["native_input_sha256"]
    result["native_raw_sha256"] = row["native_raw_sha256"]
    result["native_receipt_sha256"] = row["native_receipt_sha256"]
    result["official_rescore_verified"] = row["official_rescore_verified"]
    result["template_prompt_verified"] = row["template_prompt_verified"]
    result["native_prompt_verified"] = row["native_prompt_verified"]
    return result


def summarize(rows: list[dict]) -> dict:
    keys = (
        "N", "F", "Q", "decoder_F", "encoder_F", "encoder_Q", "prefill_Q",
        "over", "build_Q", "rolling_Q", "extra_full_admission_F",
        "later_first_full_F", "later_first_full_Q",
    )
    sums = {k: sum(r[k] for r in rows) for k in keys}
    return dict(
        n=len(rows), counts=sums,
        correct=sum(r["correct"] for r in rows),
        peak=max(r["peak"] for r in rows),
        terminals=dict(Counter(r["terminal"] for r in rows)),
        TPF=mean(r["N"] / r["F"] for r in rows),
        TE=sums["N"] / sums["Q"],
    )


def document(rows: dict[int, dict], native_evidence: dict,
             formal_evidence: dict, implementation: dict) -> dict:
    check(sorted(rows) == list(range(90)), "Incomplete cohort cannot be sealed")
    cases = {str(i): compact_row(rows[i]) for i in range(90)}
    header = dict(
        schema="gemma-fixed90-physical-v1",
        family=FAMILY, model="gemma", q=Q, cohort="frozen90",
        manifest_sha256=MANIFEST_SHA, samples_sha256=SAMPLES_SHA,
        executor_sha256=EXECUTOR, runner_sources_sha256=SOURCE,
        checkpoint=CHECKPOINT, scorer=SCORER,
        native_evidence=native_evidence, formal_evidence=formal_evidence,
        audit_implementation=implementation,
    )
    context = digest(header)
    seals = {k: digest([context, v]) for k, v in cases.items()}
    groups = {
        label: summarize([rows[i] for i in ids])
        for label, ids in (
            ("original30", list(range(30))),
            ("new60", list(range(30, 90))),
            ("frozen90", list(range(90))),
        )
    }
    full = groups["frozen90"]
    return dict(
        header, complete=True, native_prompts_verified=True,
        verified=90, missing=[], sealed_failures=[],
        N=full["counts"]["N"], correct=full["correct"],
        TPF=full["TPF"], TE=full["TE"], counts=full["counts"],
        cohorts=groups, cases=cases, seal_digests=seals,
        seal_context_sha256=context,
        notes=[
            "Q512 half gate: the first tail spawn requires a fully initialized head "
            "and head_mask_before <= 128.",
            "85 projections: 30 q_proj + 30 k_proj + 25 v_proj (shared-KV layers omit v_proj).",
            "Head verification consumes paid argmax; tail drain pays tail debt without sampling.",
            "full_admission=0 on this cohort: Q512 routes are dense_single/dense_joint/"
            "dense_head_debt/rebuild*, never sparse.",
            "strict/full panel raw tapes 0 and 2 are byte-identical.",
        ],
    )


def formal_evidence(root: Path, complete: dict, qualification: dict,
                    progress: list[dict], strict_panel: dict) -> dict:
    files = {}
    for name in ("complete.json", "qualification.json", "progress.ndjson",
                 "pipeline.exit", "worker.stderr", "source.sha256",
                 "panel512.py", "tape_a800.py", "receive.py"):
        path = root / name
        check(path.exists(), f"Missing run file: {name}")
        files[name] = sha256(path.read_bytes()).hexdigest()
    pipeline = (root / "pipeline.exit").read_text().split()
    check(pipeline == ["0", "0"], "Run transport did not finish 0 0")
    release = [line for line in (root / "worker.stderr").read_text().splitlines()
               if line.strip()]
    check(release and release[-1].strip() == "A2_RELEASE rc=0",
          "Missing A2_RELEASE rc=0")
    check(complete["kind"] == "formal_complete" and complete["count"] == 90,
          "Run is not formal_complete 90")
    check(qualification.get("status") == "qualified", "Run not qualified")
    completions = [r for r in progress if r.get("kind") == "formal_complete"]
    check(len(completions) == 1 and completions[0]["count"] == 90,
          "Progress formal_complete mismatch")
    return dict(
        root=str(root), files=files, pipeline_exit="0 0",
        worker_release="A2_RELEASE rc=0", formal_complete=90,
        qualified=True, panel=complete["panel"], strict_panel=strict_panel,
    )


def source_entries(root: Path) -> dict:
    data, found = blob(root / "source.sha256", SOURCE)
    entries = {}
    for line in data.decode().splitlines():
        sha, path = line.split(maxsplit=1)
        path = path.removeprefix("./")
        check(physical.is_sha(sha) and path not in entries
              and not Path(path).is_absolute() and ".." not in Path(path).parts,
              "Invalid source manifest")
        entries[path] = sha
    check(entries.get("experiments/t2t/serving_slots/gemma_full_admission.py")
          == EXECUTOR, "Executor missing from source manifest")
    check(entries.get("bdlm_serving/evaluation/scoring.py") == SCORER,
          "Scorer missing from source manifest")
    check(entries.get("experiments/t2t/serving_slots/gemma_verified_eos.py")
          == "9e014408cd7d638107ba045ab72cb2cd7c6c0bf6c49a5430445fec324be3b048",
          "Verified-EOS source drift")
    check(entries.get("experiments/t2t/serving_slots/gemma_fixed_dual.py")
          == "94137d48feb4aec61a07cb19d9f91d1f559dd569d49a9360c867360622c7f23d",
          "Fixed-dual source drift")
    return dict(sha256=found, entries=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path,
                        help="Q512 result directory")
    parser.add_argument("--samples", type=Path,
                        help="frozen90 samples.json for cohort mode")
    parser.add_argument("--checkpoint", type=Path,
                        help="DiffusionGemma tokenizer/processor checkpoint")
    parser.add_argument("--native-root", type=Path,
                        help="gemma-native-argmax-h0-v4 result directory")
    parser.add_argument("--out", type=Path,
                        help="Output directory for the fixed90_gate doc")
    parser.add_argument("--case", type=Path,
                        help="Audit one raw JSON file")
    parser.add_argument("--index", type=int, choices=range(90),
                        help="Case index for --case")
    parser.add_argument("--arm", choices=("parent", "candidate"), default="candidate")
    parser.add_argument("--validate-gate", action="store_true",
                        help="Call fixed90_gate.audited with the Q512 lock")
    args = parser.parse_args()

    if args.case is not None:
        check(args.samples is not None and args.checkpoint is not None
              and args.native_root is not None and args.index is not None,
              "--case requires --samples --checkpoint --native-root --index")
        from bdlm_serving.evaluation.frozen90 import load_tasks
        tasks = load_tasks(args.samples)
        tokenizer = physical.load_tokenizer(args.checkpoint)
        processor = load_processor(args.checkpoint)
        native, _ = native_bindings(args.native_root, tasks, processor)
        row = audit_case(args.case, task=tasks[args.index], arm=args.arm,
                         native_prompt_ids=native[args.index]["ids"],
                         tokenizer=tokenizer)
        print(json.dumps(row, sort_keys=True, allow_nan=False))
        return

    check(args.samples is not None and args.checkpoint is not None
          and args.native_root is not None and args.out is not None,
          "cohort mode requires --samples --checkpoint --native-root --out")
    from bdlm_serving.evaluation.frozen90 import load_tasks
    tasks = load_tasks(args.samples)
    tokenizer = physical.load_tokenizer(args.checkpoint)
    processor = load_processor(args.checkpoint)
    native, native_ev = native_bindings(args.native_root, tasks, processor)
    complete, _ = read_json(args.root / "complete.json")
    qualification, _ = read_json(args.root / "qualification.json")
    progress = read_ledger(args.root / "progress.ndjson")
    source = source_entries(args.root)
    check(complete["commit"] == COMMIT and complete["offer"] == Q
          and complete["executor_sha256"] == EXECUTOR
          and complete["source_sha256"] == SOURCE
          and complete["checkpoint_manifest"] == CHECKPOINT
          and complete["samples_sha256"] == SAMPLES_SHA
          and complete["scorer_sha256"] == SCORER,
          "Completion identity mismatch")
    check(qualification.get("source_sha256") == SOURCE
          and qualification.get("executor_sha256") == EXECUTOR
          and qualification.get("status") == "qualified",
          "Qualification identity mismatch")

    panel = complete["panel"]
    strict_panel = {}
    for i in panel:
        strict_path = args.root / "raw" / f"strict-{i:02}.json"
        full_path = args.root / "raw" / f"full-{i:02}.json"
        strict_sha = sha256(strict_path.read_bytes()).hexdigest()
        full_sha = sha256(full_path.read_bytes()).hexdigest()
        check(strict_sha == full_sha, f"Strict/full panel differs at {i}")
        strict_panel[str(i)] = dict(strict=strict_sha, full=full_sha, identical=True)

    cases = {(r.get("arm"), r.get("summary", {}).get("index")): r
             for r in progress if r.get("kind") == "case"}
    check(all(("full", i) in cases for i in range(90)), "Missing full case receipt")
    check(all(("strict", i) in cases and ("full", i) in cases for i in panel),
          "Missing panel strict/full receipt")
    for i in range(90):
        check(cases[("full", i)]["summary"]["admission_F"] == 0
              and cases[("full", i)]["summary"]["over_offer_Q"] == 0,
              f"Unexpected Q512 admission/overflow at {i}")

    rows = {}
    for i in range(90):
        receipt = cases[("full", i)]
        summary = receipt["summary"]
        path = args.root / "raw" / f"full-{i:02}.json"
        row = audit_case(
            path, task=tasks[i], arm="candidate",
            expected_raw_sha256=receipt["tape_sha"],
            native_prompt_ids=native[i]["ids"], tokenizer=tokenizer,
        )
        row["receipt_sha256"] = digest(receipt)
        row["native_input_sha256"] = native[i]["input_sha"]
        row["native_raw_sha256"] = native[i]["pair_sha"]
        row["native_receipt_sha256"] = native[i]["receipt_sha"]
        expected = dict(
            N=summary["N"], F=summary["F"], decoder_F=summary["decoder_F"],
            Q=summary["decoder_Q"], encoder_F=summary["encoder_F"],
            encoder_Q=summary["encoder_Q"], peak=summary["peak_Q"],
            prefill_Q=summary["prefill_Q"], over=summary["over_offer_Q"],
            build_Q=0, extra_full_admission_F=summary["admission_F"],
            successor_first_tick=summary["successor_first_tick"],
            output_ids_sha256=summary["output_sha256"],
            terminal=summary["terminal"], correct=summary["correct"],
        )
        for key, value in expected.items():
            check(row[key] == value, f"Case {i} {key} differs from receipt")
        check(row["official_rescore_verified"] and row["template_prompt_verified"]
              and row["native_prompt_verified"], f"Case {i} evidence incomplete")
        rows[i] = row

    evidence = formal_evidence(args.root, complete, qualification, progress, strict_panel)
    evidence["source"] = dict(sha256=source["sha256"],
                              key_entries={k: source["entries"][k] for k in (
                                  "experiments/t2t/serving_slots/gemma_full_admission.py",
                                  "experiments/t2t/serving_slots/gemma_verified_eos.py",
                                  "experiments/t2t/serving_slots/gemma_fixed_dual.py",
                                  "bdlm_serving/evaluation/scoring.py",
                                  "bdlm_serving/evaluation/frozen90.py",
                              )})
    impl = {
        "gemma_joint_physical_rows.py": sha256(Path(__file__).read_bytes()).hexdigest(),
        "gemma_fixed_physical_rows.py": sha256(Path(physical.__file__).read_bytes()).hexdigest(),
        "fixed_admission_rows.py": sha256(
            (Path(__file__).resolve().parent / "fixed_admission_rows.py").read_bytes()
        ).hexdigest(),
    }
    doc = document(rows, native_ev, evidence, impl)
    if args.validate_gate:
        from experiments.t2t.serving_slots import fixed90_gate
        samples = json.loads(
            (Path(__file__).resolve().parents[1] / "benchmarks/frozen90/manifest.json")
            .read_text())["samples"]
        fixed90_gate.audited(
            doc, samples,
            {("gemma", Q): (EXECUTOR, SOURCE, CHECKPOINT, SCORER)},
        )
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "gemma-q512-joint-frozen90.json"
    json_path.write_text(json.dumps(
        doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    csv_path = args.out / "cases.csv"
    with csv_path.open("w", newline="") as stream:
        fields = list(FIELDS) + [
            "first_projections", "discarded", "admissions", "prompt_sha256",
            "decoder_input_evidence", "raw_sha256", "raw_sha256_verified",
            "receipt_sha256", "native_input_sha256", "native_raw_sha256",
            "native_receipt_sha256", "official_rescore_verified",
            "template_prompt_verified", "native_prompt_verified",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(doc["cases"][str(i)] for i in range(90))
    print(json.dumps(dict(
        path=str(json_path), sha256=sha256(json_path.read_bytes()).hexdigest(),
        cases=len(doc["cases"]), correct=doc["correct"], N=doc["N"],
        TPF=doc["TPF"], TE=doc["TE"], counts=doc["counts"],
    ), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
