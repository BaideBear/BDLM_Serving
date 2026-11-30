"""Read-only n164 audit of the original Gemma Native Q256 and FlowBlock W2 Q512.

The archived tapes preserve output IDs, but do not record the prompt token
sequence. Task identity and prefill length do not establish exact-token pairing.
"""

import csv
import hashlib
import json
import math
from pathlib import Path


_RUN = Path("runtime/t2t-native-1125")
_REPORT = Path("experiments/t2t/serving_slots/ordered_p/gemma_full2b_report")
_IDS = ("index", "task_id", "dataset", "seed")
_SAMPLES = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
_MANIFEST = "2e67d12f5045d486d1676a4b9cd35718b0791ad1b2a3c81fdec86a27bd773e62"
_SCORER = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
_NATIVE_PINS = {
    "manifest.json": "1294449151750ab00a6ee843f0cbbb31ef1f507fe3c854a4c372661d636a0a86",
    "prepared.json": "da8cf31346e457fbc6108c8e9e124ca06f46f05dc432da6b43ba0d6e783489de",
    "capture-gemma.json": "d0f5ba4fbf7506258bc897e9e4836dcedbbb369c914a891b7e07785903f2eb86",
    "verified.json": "c25be5a470dff608cc7d3e030502f47dea80cf8301a78f2627bd04d08c8aec4f",
}
_W2_ORDERED = "cbf117abab137ca09135078298dcb0d5516954ef13b92e6aac5192243d330ab7"


class ReferenceEvidenceError(ValueError):
    """The archive does not establish the frozen reference rows."""


def _need(ok, why):
    if not ok:
        raise ReferenceEvidenceError(why)


def _read(path, expected=None, *, limit=256 * 1024):
    with path.open("rb") as f:
        data = f.read(limit + 1)
    _need(len(data) <= limit, f"Oversize reference evidence: {path}")
    if expected is not None:
        _need(hashlib.sha256(data).hexdigest() == expected, f"Changed reference evidence: {path}")
    return data


def _json(path, expected=None, **kwargs):
    return json.loads(_read(path, expected, **kwargs))


def _csv(data):
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def _tokens(ids, limit, label):
    _need(type(ids) is list and 0 < len(ids) <= limit and
          all(type(t) is int and 0 <= t < 2**31 for t in ids), f"Invalid token IDs: {label}")
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def _identity(row, task, label, *, csv_row=False):
    for key in _IDS:
        expected = str(task[key]) if csv_row else task[key]
        _need(type(row[key]) is type(expected) and row[key] == expected,
              f"Wrong {key}: {label}")


def _tape(row, task, policy):
    label = f"{policy}/{task['index']:02}"
    _identity(row, task, label)
    _need((row["model"], row["policy"], row["status"]) == ("diffusiongemma", policy, "success"),
          f"Not a successful original run: {label}")
    events = row["events"]
    _need(type(events) is list and len(events) > 1 and
          all(type(e) is list and len(e) == 2 and e[0] in ("encoder", "decoder")
              and type(e[1]) is int and e[1] > 0 for e in events) and events[0][0] == "encoder",
          f"Invalid forward tape: {label}")
    prefill = events[0][1]
    dec = [q for kind, q in events[1:] if kind == "decoder"]
    enc = [q for kind, q in events[1:] if kind == "encoder"]
    width = 256 if policy == "native256" else 512
    _need(dec and all(q == width for q in dec) and all(q == 256 for q in enc),
          f"Wrong physical width: {label}")
    if policy == "native256":
        steps = row["decoder_steps_per_canvas"]
        _need(type(steps) is list and len(steps) == len(enc) + 1 and
              all(type(n) is int and 0 < n <= len(dec) for n in steps)
              and sum(steps) == len(dec), f"Wrong native canvas counts: {label}")
        actual = []
        for n in steps:
            if actual:
                actual.append(["encoder", 256])
            actual.extend([["decoder", 256]] * n)
        _need(actual == events[1:], f"Wrong native canvas event ordering: {label}")
        native_fields = dict(prefill_rows=prefill, native_nonpad=len(row["output_ids"]),
                             decoder_forwards=len(dec), decoder_query_rows=sum(dec),
                             reencode_forwards=len(enc), reencode_query_rows=sum(enc))
        _need(all(type(row[k]) is int and row[k] == v for k, v in native_fields.items()) and
              math.isclose(row["native_tpf"], native_fields["native_nonpad"] / len(dec), rel_tol=1e-6),
              f"Wrong native counters: {label}")
    else:
        # Same physical W2 bill as tools/w2_decoder_bills.py, with explicit
        # checks that also run under python -O.
        trace = row["trace"]
        _need(type(trace) is list and [e["q"] for e in trace] == dec and
              all(type(e["q"]) is int and type(e["active"]) is int and e["active"] in (1, 2)
                  and e["width"] == 2 for e in trace), f"Wrong packed W2 trace: {label}")

    n, f, q = row["output_tokens"], len(events) - 1, sum(dec) + sum(enc)
    counters = dict(generation_forwards=f, generation_query_rows=q,
                    generation_physical_padded_rows=q, max_q=width)
    output = row["output_ids"]
    out_sha = _tokens(output, 2048, label)
    _need(type(n) is int and 0 <= n <= len(output) and
          all(type(row[k]) is int and row[k] == v for k, v in counters.items()) and
          math.isclose(row["tpf"], n / f, rel_tol=1e-12) and
          math.isclose(row["token_efficiency"], n / q, rel_tol=1e-12),
          f"Wrong work totals: {label}")
    _need(type(row["eos"]) is bool and row["truncated"] is not row["eos"] and
          type(row["truncated"]) is bool and row["eos"] == (output[-1] in (1, 50, 106)) and
          (not row["truncated"] or len(output) == 2048), f"Wrong completion flags: {label}")
    result = {k: task[k] for k in _IDS}
    result.update(N=n, F=f, decoder_F=len(dec), decoder_Q=sum(dec), encoder_F=len(enc),
                  encoder_Q=sum(enc), output_ids_sha256=out_sha, prefill_rows=prefill,
                  prompt_ids_sha256=None)
    return result


def native_flow_rows(base, project_root):
    """Return the verified ``native`` and ``flow_W2`` panels in frozen90 order.

    Input evidence covers registered task identity and measured ``prefill_rows``.
    ``prompt_ids_sha256`` is always None: neither tape records prompt IDs.
    Requires only Python's standard library and the pinned archive and checkout
    evidence; does not invoke the scorer, a tokenizer, or a model.
    """
    base, project_root = Path(base), Path(project_root)
    root = base / _RUN
    prefix = root / "prefix90"
    native = root / "frozen90-native"
    flow = prefix / "gemma-wave-reference90"
    replica = prefix / "gemma-fixed512-active-w2"
    report = project_root / _REPORT

    manifest = _json(project_root / "benchmarks/frozen90/manifest.json", _MANIFEST)
    samples = _json(prefix / "samples.json", _SAMPLES)["samples"]
    _need(manifest["samples_sha256"] == _SAMPLES and len(samples) == len(manifest["samples"]) == 90,
          "Wrong frozen90 suite")
    _read(project_root / "bdlm_serving/evaluation/scoring.py", _SCORER)
    meta = {name: _json(native / name, sha) for name, sha in _NATIVE_PINS.items()}
    native_model = meta["manifest.json"]["models"]["gemma"]
    verified = meta["verified.json"]["models"]["gemma"]
    captured = meta["capture-gemma.json"]
    originals = meta["prepared.json"]["original30"]["gemma"]
    _need(meta["manifest.json"]["samples_sha256"] == _SAMPLES and
          (native_model["policy"], native_model["width"]) == ("native256", 256) and
          meta["verified.json"]["status"] == "verified" and verified["original30_preserved"] is True and
          verified["requests"] == len(verified["rows"]) == 90 and len(originals) == 30 and
          captured["status"] == "captured" and captured["count"] == len(captured["records"]) == 60,
          "Incomplete or wrong native reference registration")
    native_receipts = originals + captured["records"]
    for folder, run_sha in (
        (flow, "5242852266962f31f582fc696fab32177b9d3c984f640f198b235f198234d6ae"),
        (replica, "de2c1ef6f75fb139711e47dce66c895bce7ad913e8f31bf650c2cd53426c4d8b"),
    ):
        run = _json(folder / "run.json", run_sha)
        _need(run["samples_sha256"] == _SAMPLES and "flow_w2" in run["policies"] and
              (run["block_size"], run["seed_offset"], run["cap"]) == (256, 0, 2048) and
              _json(folder / "complete-flow_w2.json") == {"policy": "flow_w2", "requests": 90},
              f"Wrong W2 registration or incomplete tape: {folder}")

    # Native self-score audit binds the scored directory (filename + NUL +
    # binary file SHA per row). For W2 the independent CPU score export binds
    # each score to both copies of that row, plus the pinned frozen scorer.
    audit = _json(prefix / "native-gemma-audit.json",
                  "da524bf9e3243a75f188ed90e4ca06928e18ceb8d88f1aec244f7ab7401e3d08")
    native_csv = _read(prefix / "native-gemma-paired.csv",
                       "76f437ab6d11b89442a152fa5d7a8efd13e8fc65ab59a13ea0825421aab82845")
    native_scores = [r for r in _csv(native_csv) if r["window"] == "90"]
    provenance = _json(report / "provenance.json",
                       "658b2fb144aa8581999d777b8b04f1a9df3e82e5c0ae9daabcf21a380d0fb453")
    w2_scores = _csv(_read(report / "pairs.csv", provenance["pairs_csv_sha256"]))
    raw_seals = provenance["ordered_raw_sha256"]
    _need(provenance["scorer_sha256"] == _SCORER and provenance["frozen_manifest_sha256"] == _MANIFEST
          and raw_seals["w2_json_sha256"] == raw_seals["w2_reference_json_sha256"] == _W2_ORDERED,
          "Wrong W2 score provenance")
    ledger = _json(prefix / "fixed-family-reference-case-ledger-v1.json",
                   "ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce")
    arm = ledger["arms"]["gemma:flow_w2"]
    _need(ledger["samples"] == _SAMPLES and ledger["scorer"] == _SCORER and
          (arm["q"], arm["method"]) == (512, "flow_w2") and
          len(native_scores) == len(w2_scores) == len(arm["items"]) == 90,
          "Incomplete or wrong frozen grades")

    panels = {"native": [], "flow_W2": []}
    native_dir, w2_ordered = hashlib.sha256(), hashlib.sha256()
    for i in range(90):
        task = samples[i]
        registered = manifest["samples"][i]
        _identity(task, registered, f"frozen90/{i:02}")
        _need(type(task["index"]) is int and task["index"] == i and
              hashlib.sha256(task["prompt"].encode("utf-8")).hexdigest() == registered["prompt_sha256"],
              f"Wrong frozen prompt text: {i:02}")

        name = f"{i:02}-native256.json"
        rec, ver, grade = native_receipts[i], verified["rows"][i], native_scores[i]
        native_sha = rec["copy_sha256"]
        _need(native_sha == rec["source_sha256"], f"Native copy is not the original: {i:02}")
        blob = _read(native / "gemma" / name, native_sha, limit=64 * 1024)
        native_dir.update(name.encode("ascii") + b"\0" + bytes.fromhex(native_sha))
        raw = json.loads(blob)
        nr = _tape(raw, task, "native256")
        _identity(rec, task, f"native capture/{i:02}")
        _identity(grade, task, f"native grade/{i:02}", csv_row=True)
        _need(all(raw[k] == rec[k] == ver[k] for k in (
            "index", "task_id", "seed", "policy", "output_tokens", "generation_forwards", "generation_query_rows"
        )) and grade["model"] == "gemma" and
              grade["baseline_policy"] == grade["arm_policy"] == "native256" and
              grade["baseline_correct"] == grade["arm_correct"] in ("0", "1"),
              f"Wrong native verification or grade: {i:02}")
        for side in ("baseline_", "arm_"):
            expected = (nr["N"], nr["F"], nr["decoder_Q"] + nr["encoder_Q"], int(raw["truncated"]))
            _need(tuple(int(grade[side + k]) for k in ("N", "F", "Q", "truncated")) == expected,
                  f"Native grade and tape bills differ: {i:02}")
        nr["correct"] = grade["baseline_correct"] == "1"

        name = f"{i:02}-flow_w2.json"
        grade, item = w2_scores[i], arm["items"][i]
        _identity(grade, task, f"W2 grade/{i:02}", csv_row=True)
        _identity(item, task, f"W2 score ledger/{i:02}")
        w2_sha = grade["w2_reference_json_sha256"]
        _need(w2_sha == grade["w2_json_sha256"], f"W2 scorer receipts disagree: {i:02}")
        blob = _read(flow / name, w2_sha, limit=64 * 1024)
        _need(blob == _read(replica / name, limit=64 * 1024), f"W2 archive copies differ: {i:02}")
        w2_ordered.update(bytes.fromhex(w2_sha))
        wr = _tape(json.loads(blob), task, "flow_w2")
        _need(nr["prefill_rows"] == wr["prefill_rows"],
              f"Reference prefill lengths disagree: {i:02}")
        _need(grade["w2_correct"] in ("0", "1") and item["correct"] is (grade["w2_correct"] == "1")
              and all(int(grade["w2_" + k]) == wr[k]
                      for k in ("N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q"))
              and (item["N"], item["F"], item["Q"]) ==
              (wr["N"], wr["F"], wr["decoder_Q"] + wr["encoder_Q"]),
              f"W2 grades or measured work disagree: {i:02}")
        wr["correct"] = item["correct"]
        panels["native"].append(nr)
        panels["flow_W2"].append(wr)

    _need(audit["sha256"] == dict(baseline=native_dir.hexdigest(), arm=native_dir.hexdigest(),
                                 cases=_SAMPLES) and w2_ordered.hexdigest() == _W2_ORDERED,
          "Scorer input seals do not match original generation tapes")
    return panels
