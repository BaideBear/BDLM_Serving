"""H0 fixed-Q128 parent-only comparison to the sealed standalone candidate."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
from traceback import extract_tb

from gemma_combined_sparse import B, CAP, EOS, GPU, PANEL, digest, emit, first_diff, need, run_case, store
from gemma_combined_sparse_q128 import BEHAVIOR_SHA, Q, REQUEST, first_blocked, receipt


PROTOCOL = "gemma-combined-sparse-q128-h0-parent-audit-v1"
REF = Path("/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.q128.oWm7WLQl")
PINS = {
    "source.sha256": "8afddb07a53906f8006575703ebf4343e400975d73fd7571a784df3a4a7e5c8a",
    "H0/registration.json": "e54b33988c2c3632281a949a4f60aeb2802f59a9ba10b6988f8b5d25644ee1e0",
    "H0/Q128/complete.json": "f990db7f405a32844714117caba59494c9a8d447fd140869fbd8edab9f4a6f11",
    "H0/Q128/qualification.json": "4069e27fa2302ac0fed0f35a8bc634514199ee222074f2fed9a355f7aa1ea7f0",
}
OLD = b"        assert req.law == Law(1,8)"
NEW = b"        assert req.law == Law(num, den), 'Q128 parent constructor disagrees with registered law'"


def fixed_arm(audit, p):
    """Recompile the pinned auditor with a one-line assertion correction."""
    need(p == [1, 4] and __debug__, "invalid registered Q128 law or debug mode")
    path = Path(audit.__file__)
    raw = path.read_bytes()
    need(raw.count(OLD + b"\n") == 1, "historical assertion moved")
    fixed = raw.replace(OLD + b"\n", NEW + b"\n", 1)
    module = compile(fixed, str(path) + " [Q128 law assertion]", "exec")
    body, = [c for c in module.co_consts if getattr(c, "co_name", None) == "arm"]
    arm = FunctionType(body, vars(audit), "arm", audit.arm.__defaults__)

    def registered(model, data, task, q, den, enabled, proc, num=1):
        need(q == Q and [num, den] == p and enabled is True, "unregistered parent arm")
        return arm(model, data, task, q, den, enabled, proc, num)

    return SimpleNamespace(arm=registered), sha256(fixed).hexdigest()


def sealed(base, identities, reg):
    for name, pin in PINS.items():
        need(base.fsha(REF / name) == pin, f"sealed evidence drift: {name}")
    read = lambda p: json.loads(p.read_bytes())
    out = REF / "H0"
    ref = read(out / "registration.json")
    end = read(out / "Q128/complete.json")
    gate = read(out / "Q128/qualification.json")
    need(ref["cases"] == identities and ref["gpu"] == GPU and ref["q"] == Q and ref["p"] == [1, 4]
         and ref["fixed"] and not ref["opens"] and ref["cap"] == CAP and ref["combined_sha256"] == BEHAVIOR_SHA
         and ref["anchors"] == gate["cases"] == list(PANEL[:3])
         and all(ref[k] == reg[k] for k in ("samples", "checkpoint", "scorer"))
         and (out / "worker.exit").read_text().strip() == (out / "launcher.exit").read_text().strip() == "0"
         and end["measured_cases"] == 90 and end["pairs"] == 0
         and end["registration_sha256"] == PINS["H0/registration.json"]
         and end["sources"] == gate["sources"] == ref["sources"] == PINS["source.sha256"], "standalone registration")
    rows = {}
    for i, ident in enumerate(identities):
        path = out / "Q128" / f"{i:02d}.json"
        need(base.fsha(path) == end["cases_sha256"][str(i)], f"sealed case drift: {i}")
        row = read(path)
        need(all(row[k] == ident[k] for k in ("index", "task_id", "seed", "input_sha256"))
             and row["q"] == Q
             and all(len(row[k]) == 64 for k in ("physical_trace_sha256", "output_sha256")),
             f"invalid sealed case: {i}")
        rows[i] = row
    return ref, rows


def compact_diff(parent, ref):
    return [k for k in ref if k not in parent or parent[k] != ref[k]] + sorted(set(parent) - set(ref))


def witness(path, **payload):
    with gzip.open(path, "xt", compresslevel=4) as stream:
        json.dump(payload, stream, separators=(",", ":"))


def main(mode, root):
    import torch
    from transformers import DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    import gemma_q32_closing_run as base

    original, proc, _, data, reg = base.preflight("H0")
    tasks = frozen90.load_tasks(base.SAMPLES)
    identities = [dict(frozen90.register(t), input_sha256=input_digest(data[i])) for i,t in enumerate(tasks)]
    ref, sealed_rows = sealed(base, identities, reg)
    audit, corrected_sha = fixed_arm(original, ref["p"])
    need(base.fsha(Path(REQUEST)) == BEHAVIOR_SHA, "combined source drift")
    contract = dict(protocol=PROTOCOL, gpu=GPU, q=Q, p=ref["p"], cap=CAP, fixed=True, opens=False,
        anchors=list(PANEL[:3]), samples=reg["samples"], checkpoint=reg["checkpoint"], scorer=reg["scorer"],
        sources=os.environ["GEMMA_CLOSING_SOURCE"], reference=str(REF), reference_pins=PINS,
        prior_gate_failure=first_blocked(), inference_bytes_changed=False,
        parent_auditor_sha256=base.fsha(original.__file__), corrected_auditor_sha256=corrected_sha,
        comparison="parent only against sealed hashes; replay one candidate only to localize first mismatch",
        published_scores_overwritten=False)
    if mode == "preflight":
        need(torch.cuda.device_count() == 0, "preflight saw CUDA")
        print(json.dumps(contract, sort_keys=True))
        return
    need(mode == "run" and json.loads((root/"registration.json").read_bytes()) == contract
         and os.environ.get("CUDA_VISIBLE_DEVICES") == GPU and torch.cuda.device_count() == 1
         and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == GPU[4:]
         and not original.apps(GPU), "H0 handoff or registration mismatch")
    torch.zeros(1, device="cuda:0")
    base.check_devices(GPU)
    emit("start", q=Q, pid=os.getpid(), gpu=GPU, sources=contract["sources"], anchors=contract["anchors"])
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(base.WEIGHTS, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == B and set(model.generation_config.eos_token_id) == EOS
         and all(p.dtype == torch.bfloat16 and p.device == torch.device("cuda:0") for p in model.parameters()),
         "model dtype, CUDA or EOS geometry drift")
    out = root / "Q128-parent"
    out.mkdir(mode=0o700)
    pairs = []
    for i in PANEL:
        base.check_devices(GPU)
        task, item = tasks[i], data[i].to("cuda:0")
        key = identities[i]["input_sha256"]
        ref_row = sealed_rows[i]
        emit("case", index=i, q=Q, arm="parent")
        try:
            parent = run_case(model, proc, item, task, Q, audit, False)
            parent_row = receipt(task, key, *parent)
        except Exception as exc:
            tb = exc.__traceback__
            partial = {}
            while tb:
                frame = tb.tb_frame
                if frame.f_code.co_name == "arm" and "[Q128 law assertion]" in frame.f_code.co_filename:
                    partial = {k: frame.f_locals[k] for k in ("steps", "notes", "tops", "positions", "physical",
                        "enc", "ids", "sealed", "e", "tick", "origin") if k in frame.f_locals}
                tb = tb.tb_next
            witness(out/"first-divergence.json.gz", index=i, parent_partial=partial, sealed=ref_row)
            stopped = dict(index=i, compared_pairs=len(pairs), state="parent_physical_audit_failed",
                           cause=f"{type(exc).__name__}: {exc}",
                           stack=[dict(file=f.filename, line=f.lineno, function=f.name)
                                  for f in extract_tb(exc.__traceback__)])
            store(out/"failure.json", stopped)
            emit("blocked", **stopped)
            raise
        differences = compact_diff(parent_row, ref_row)
        if differences:
            failure = dict(index=i, compared_pairs=len(pairs), receipt_fields=differences,
                           parent=parent_row, sealed=ref_row)
            store(out/"failure.json", failure)
            emit("mismatch", index=i, fields=differences, compared_pairs=len(pairs))
            witness(out/"parent-at-mismatch.json.gz", index=i, parent=parent, sealed=ref_row)
            base.check_devices(GPU)
            candidate = run_case(model, proc, item, task, Q, audit, True)
            replay_row = receipt(task, key, *candidate)
            replay_fields = compact_diff(replay_row, ref_row)
            diff = first_diff(parent[0], candidate[0]) if not replay_fields else None
            first_token = next((j for j in range(max(len(parent[3]), len(candidate[3])))
                                if parent[3][j:j+1] != candidate[3][j:j+1]), None)
            detail = dict(index=i, compared_pairs=len(pairs), candidate_matches_seal=not replay_fields,
                          replay_fields=replay_fields, first_trace_difference=diff,
                          first_output_difference=first_token if not replay_fields else None)
            witness(out/"first-divergence.json.gz", parent=parent, candidate=candidate, detail=detail)
            store(out/"first-divergence.json", detail)
            emit("blocked", **detail)
            raise RuntimeError("first unmatched Q128 case; not a paired result")
        row = dict(index=i, parent=parent_row, sealed_sha256=digest(ref_row))
        store(out/f"{i:02d}.json", row)
        pairs.append(row)
        emit("match", index=i, q=Q, eos=parent_row["eos"], pairs=len(pairs))
        if len(pairs) == len(contract["anchors"]):
            need(any(r["parent"]["eos"] is not None for r in pairs), "no physical EOS among anchors")
            store(out/"qualification.json", dict(protocol=PROTOCOL, q=Q, gpu=GPU, p=ref["p"],
                                                  anchors=contract["anchors"], pair_receipts=digest(pairs)))
    need(len(pairs) == 90, "incomplete registered panel")
    store(out/"complete.json", dict(protocol=PROTOCOL, q=Q, gpu=GPU, pairs=len(pairs), original30=30, new60=60,
                                    pairs_sha256=digest(pairs), sources=contract["sources"]))
    emit("complete", q=Q, pairs=len(pairs), original30=30, new60=60)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
