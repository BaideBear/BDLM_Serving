"""Frozen Q128 S parity. Archive subcommand is model-free; stock is CUDA-only."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

from experiments.t2t.serving_slots.ordered_p import freeze_s as seal
from experiments.t2t.serving_slots.ordered_p.gemma_q32_mother import FREEZE, sealed, signature
from experiments.t2t.serving_slots.ordered_p.gemma_s_headroom import Q128_ARCHIVE, Q128_SHA, account


Q, NUM, DEN = 128, 1, 4
P = [NUM, DEN]
PANEL = tuple(range(90))
TAG = "ordered-mask-right-prefix-1130-v1"
STRONG_SHA = "711f6556edf01dc55552a1233c394f6dbfb8d5d8851cb3caef606e317c2a3a55"
EVIDENCE_SHA = "e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad"
REFERENCE_SHA = "4faf818c84c4366a25b2dcb23fc49a64584685761e04242035e8537837019f45"
BILL = ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q")
FIELDS = ("i", "seed", "q", "p", "close", "input_sha256", *BILL,
          "optional_prefix_Q", "ids", "projections", "tape", "encoder")


def archive_reference(results, *, visit=None):
    """Join the sealed grid to the historical control's full encoder hook tape."""
    root = results / TAG
    freeze = seal.read(root / "gemma-frozen-p.json", FREEZE)
    seal.check(freeze["p"] == P and freeze["selection_arms"] == ["S"]
               and freeze["samples_sha256"] == seal.SAMPLE_SHA
               and freeze["p_only_evidence_sha256"] == EVIDENCE_SHA, "Unexpected frozen mother")
    evidence = seal.read(root / "gemma-S-evidence.json", EVIDENCE_SHA)
    seal.require_complete(root, "gemma")
    grid = {}
    for attempt in ("gemma", "gemma-r2"):
        for lane in ("A1", "A3"):
            for row, sha in seal.lines(root / attempt / lane / "progress.jsonl"):
                if row["kind"] != "case" or row["q"] != Q or row["p"] != P:
                    continue
                i = row["i"]
                seal.check(i not in grid and row["close"] is False
                           and sha == evidence["source_rows"][f"{i}:{Q}:1/4"], f"Unsealed S row {i}")
                account(Q, row["projections"], row)
                grid[i] = (row, sha)
    seal.check(set(grid) == set(PANEL), "Incomplete Q128 freeze")

    archive = seal.read(results / Q128_ARCHIVE / "verified90.json", Q128_SHA)
    rows = {}
    raw_fields = ("correct", "N", "F", "D", "E", "Q")
    for batch, workers in archive["workers"].items():
        folder = {"confirm84": Q128_ARCHIVE, "six": "gemma-live-q128-close-prefix-v2"}[batch]
        for lane, worker in workers.items():
            path = results / folder / lane / "raw.log"
            seal.check(worker["end_ok"] and Path(worker["raw_path"]).parts[-3:] == path.parts[-3:],
                       "Unexpected historical worker")
            for line in sealed(path, worker["raw_sha256"]).splitlines():
                if not line.startswith(b"{"):
                    continue
                record = json.loads(line)
                if record["kind"] != "arm" or record["treatment"] is not False:
                    continue
                i, raw = record["index"], record["raw"]
                row, sha = grid[i]
                enc = raw["encoder"]
                seal.check(i not in rows and raw["error"] is None and raw["projection_widths_verified"] == 85
                           and raw["ids"] == row["ids"] and raw["physical_positions"] == row["projections"]
                           and [signature(e) for e in raw["events"]] == row["tape"]
                           and all(raw[k] == row[v] for k, v in zip(raw_fields, BILL))
                           and len(enc) == row["encoder_F"] + 1, f"Wrong historical S tape at {i}")
                prompt, _ = enc[0]
                origin = len(prompt)
                seal.check(origin > 0 and enc[0][1] == list(range(origin))
                           and row["projections"][0][0] == origin, f"Wrong prefill at {i}")
                for n, (ids, pos) in enumerate(enc[1:]):
                    lo = n * 256
                    seal.check(ids == row["ids"][lo:lo+256]
                               and pos == list(range(origin+lo, origin+lo+256)), f"Wrong encoder at {i}/{n}")
                full = dict(row, encoder=enc)
                rows[i] = dict(source_sha256=sha, fields=field_hashes(full))
                if visit is not None:
                    visit(i, {k: full[k] for k in FIELDS})
    seal.check(set(rows) == set(PANEL), "Incomplete historical encoder tape")
    return dict(schema="gemma-q128-frozen-S-parity-v1", freeze_sha256=FREEZE,
                evidence_sha256=EVIDENCE_SHA, encoder_archive_sha256=Q128_SHA,
                rows={str(i): rows[i] for i in PANEL})


def field_hashes(row):
    return {key: signature(row[key]) for key in FIELDS}


def observation(task, out, trace, optional_prefix_q):
    """Adapt a native S result without dropping the full physical encoder tape."""
    return dict(i=task["index"], seed=task["seed"], q=Q, p=P, close=False,
                input_sha256=out["input_sha256"], **{k: out[k] for k in BILL},
                optional_prefix_Q=optional_prefix_q, ids=out["output_ids"],
                projections=trace["positions"], tape=out["tape"], encoder=trace["encoder"])


def qualify(reference, run_s, *, indices=PANEL, run_l=None, report=lambda row: None):
    """Run the adapter's own S on one assigned device; call L only after fresh full90 parity."""
    indices = tuple(indices)
    seal.check(indices and all(type(i) is int and i in PANEL for i in indices)
               and len(set(indices)) == len(indices), "Invalid S selection")
    seal.check(run_l is None or set(indices) == set(PANEL), "L requires the complete S panel")
    seal.check(seal.digest(seal.encoded(reference)) == REFERENCE_SHA, "Unsealed S reference")
    for i in indices:
        expected = reference["rows"][str(i)]
        got = field_hashes(run_s(i))
        changed = [k for k in FIELDS if got[k] != expected["fields"][k]]
        report(dict(kind="s-case", i=i, status="fail" if changed else "pass",
                    differing_fields=changed, source_sha256=expected["source_sha256"]))
        seal.check(not changed, f"S parity failed at {i}: {', '.join(changed)}")
    report(dict(kind="s-gate", status="pass", cases=len(indices), full90=len(indices) == len(PANEL)))
    return run_l() if run_l is not None else None


def stock(model, data, task, proc):
    """Run the gemma_a.py Q128 branch, with the historical stock install and verifier."""
    seal.check(__debug__ and str(model.device) == "cuda:0", "Stock requires cuda:0 and assertions")
    import strong128
    import zero_factor128
    from experiments.t2t.serving_slots import gemma_ordinary as go

    choose = go.ordinary_call
    optional = []

    def checked(*args, **kw):
        assert kw["frontier_width"] == 0 and (kw["law"].num, kw["law"].den) == (NUM, DEN)
        call = choose(*args, **kw)
        block, = args[2]
        assert not call.full
        clean = set(call.rows) - set(call.paid_dirty) - set(call.optional_prefix)
        uninit = set(range(block.start, block.start + block.size)) - block.resident - block.dirty
        pool = uninit if uninit else block.masks - block.dirty
        assert sorted(clean) == sorted(pool)[:len(clean)]
        prefix = sorted((v for v in block.resident - block.dirty if block.masks and v < min(block.masks)),
                        reverse=True)
        assert sorted(call.optional_prefix) == sorted(prefix[:len(call.optional_prefix)])
        optional.append(len(call.optional_prefix))
        return call

    def install(req, enabled, notes, torch, *rest, **kw):
        assert enabled is True and req.prefix_order == "right" and not req.shared_ordinary
        assert (req.law.num, req.law.den) == (NUM, DEN)
        req.shared_ordinary = True
        zero_factor128.install(req, False, notes, torch, *rest, **kw)

    with patch.object(go, "ordinary_call", checked), patch.object(strong128, "install", install):
        out, trace = strong128.run_arm(model, data, task, Q, DEN, True, proc, num=NUM)
    for note in trace["notes"]:
        tick = note["tick"]
        assert "actual_q" not in note and "verified_argmax" not in note
        assert trace["steps"][tick]["route"] == "drain"
        assert trace["positions"][tick] == note["prior_positions"]
    assert optional and all(e["route"] != "verify_paid_prefix" for e in trace["steps"])
    # The historical verifier expects JSON arrays, with disabled opportunities omitted.
    strong128.verify_arm(out, json.loads(json.dumps(dict(trace, notes=[]), allow_nan=False)), Q)
    return observation(task, out, trace, sum(optional))


def run_stock(args):
    reference = seal.read(args.reference, REFERENCE_SHA)
    gpu = args.gpu
    seal.check(__debug__ and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu)
               and os.environ.get("CUDA_VISIBLE_DEVICES") == gpu, "Explicit assigned GPU UUID required")
    indices = args.indices or PANEL
    seal.check(len(set(indices)) == len(indices), "Duplicate S indices")
    stage = args.stage.resolve()
    sealed(stage / "strong128.py", STRONG_SHA)
    seal.check(all((stage / name).is_file() for name in
                   ("run.py", "zero_factor128.py", "gemma_fixed_dual.py", "gemma_ordinary.py",
                    "unified_rows.py")), "Use the original gemma_a overlay stage")
    import bdlm_serving.methods.t2t as methods
    from bdlm_serving.evaluation import frozen90
    import experiments.t2t.serving_slots as slots

    sys.path.insert(0, str(stage))
    for pkg in (slots, methods):
        pkg.__path__ = [str(stage), *pkg.__path__]
    import run
    import torch
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    tasks = frozen90.load_tasks(run.SAMPLES)
    seal.check(not run.apps(gpu) and torch.cuda.device_count() == 1, "GPU is busy or not isolated")
    proc = AutoProcessor.from_pretrained(run.MODEL, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        run.MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"},
    ).eval()

    def infer(i):
        seal.check(run.apps(gpu) == f"{os.getpid()}, {gpu}", "GPU ownership changed")
        task = tasks[i]
        data = proc.apply_chat_template([dict(role="user", content=task["prompt"])], tokenize=True,
                                        add_generation_prompt=True, return_dict=True,
                                        return_tensors="pt").to(model.device)
        return stock(model, data, task, proc)

    qualify(reference, infer, indices=indices,
            report=lambda row: print(json.dumps(row), flush=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", help="verify archived 90; write hash-only reference to stdout")
    archive.add_argument("results", type=Path)
    live = commands.add_parser("stock", help="run exact S parity on an already assigned GPU (no L)")
    live.add_argument("--reference", required=True, type=Path)
    live.add_argument("--stage", required=True, type=Path)
    live.add_argument("--gpu", required=True)
    live.add_argument("--indices", type=int, nargs="+", choices=PANEL)
    args = parser.parse_args()
    if args.command == "archive":
        raw = seal.encoded(archive_reference(args.results))
        seal.check(seal.digest(raw) == REFERENCE_SHA, "Archive reference digest changed")
        sys.stdout.buffer.write(raw)
    else:
        run_stock(args)


if __name__ == "__main__":
    main()
