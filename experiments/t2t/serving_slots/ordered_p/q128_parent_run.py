"""Export the checked A3 S evidence, then run guarded qualification and pairing."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

from . import q128_parent_gate as s
from . import q128_parent_open as l


GPU = "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"
BOOT = "6dec2931-6410-419e-89d2-b81c5cec7de0"
S_RUN = "gemma-q128-s-parity-A3"


def check_prior_s(progress, handoff, reference):
    lines = progress.decode().splitlines()
    rows = [json.loads(line) for line in lines if line.startswith('{"kind": "s-')]
    s.seal.check(any(line.startswith("event=worker_exec ") and line.endswith(f"gpu={GPU}") for line in lines)
                 and lines[-1].startswith("event=worker_exit rc=0 ")
                 and handoff.decode().strip().endswith("event=relay-exit worker_ssh_rc=0 archive_rc=0"),
                 "A3 S did not exit normally")
    s.seal.check(len(rows) == 91 and rows[-1] == dict(kind="s-gate", status="pass", cases=90, full90=True),
                 "A3 S gate did not pass full90")
    for i, r in enumerate(rows[:-1]):
        s.seal.check(r == dict(kind="s-case", i=i, status="pass", differing_fields=[],
                               source_sha256=reference["rows"][str(i)]["source_sha256"]),
                     f"A3 S source mismatch at {i}")


def export(results):
    prior = results / s.TAG / S_RUN
    reference = s.seal.read(prior / "reference.json", s.REFERENCE_SHA)
    progress, handoff = [(prior / p).read_bytes() for p in ("progress.log", "handoff.log")]
    check_prior_s(progress, handoff, reference)
    rows = {}
    got = s.archive_reference(results, visit=lambda i, row: rows.update({i: row}))
    s.seal.check(got == reference, "Mismatch rebuilding the prior S inputs")
    doc = dict(reference=reference, stock=[rows[i] for i in s.PANEL],
               progress=progress.decode(), handoff=handoff.decode(), prior_s_sha256=s.seal.digest(progress))
    return gzip.compress(s.seal.encoded(doc), mtime=0)


def emit(row):
    print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


def run(args):
    doc = json.loads(gzip.decompress(args.bundle.read_bytes()))
    ref, stock = doc["reference"], doc["stock"]
    l.need(s.seal.digest(s.seal.encoded(ref)) == s.REFERENCE_SHA
           and s.seal.digest(doc["progress"].encode()) == args.prior_s_sha256
           and args.prior_s_sha256 == doc["prior_s_sha256"], "A3 S provenance changed")
    check_prior_s(doc["progress"].encode(), doc["handoff"].encode(), ref)
    l.need(len(stock) == 90 and all(s.field_hashes(r) == ref["rows"][str(i)]["fields"]
                                    for i, r in enumerate(stock)), "Unsealed stock rows")
    l.need(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == GPU
           and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT, "Wrong A3 worker")
    stage = args.overlay.resolve()
    s.sealed(stage / "strong128.py", s.STRONG_SHA)
    import bdlm_serving.methods.t2t as methods
    from bdlm_serving.evaluation import frozen90
    import experiments.t2t.serving_slots as slots

    sys.path.insert(0, str(stage))
    for pkg in (slots, methods):
        pkg.__path__ = [str(stage), *pkg.__path__]
    import run as env
    import torch
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    s.sealed(env.SAMPLES, s.seal.SAMPLE_SHA)
    tasks = frozen90.load_tasks(env.SAMPLES)
    l.need(all((t["index"], t["seed"]) == (i, stock[i]["seed"]) for i, t in enumerate(tasks)),
           "Frozen task order or RNG seeds changed")
    l.need(not env.apps(GPU) and torch.cuda.device_count() == 1, "A3 is busy")
    proc = AutoProcessor.from_pretrained(env.MODEL, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        env.MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"},
    ).eval()
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
    l.need(actual_uuid.lower().removeprefix("gpu-") == GPU.lower().removeprefix("gpu-"), "Wrong CUDA UUID")
    emit(dict(kind="q128-L-loaded", pid=os.getpid(), gpu=GPU, s_cases=90, prior_s_sha256=args.prior_s_sha256))

    def case(i):
        l.need(env.apps(GPU) == f"{os.getpid()}, {GPU}", "A3 ownership changed")
        task = tasks[i]
        data = proc.apply_chat_template([dict(role="user", content=task["prompt"])], tokenize=True,
                                        add_generation_prompt=True, return_dict=True,
                                        return_tensors="pt").to(model.device)
        return data, task

    result = l.qualify_and_pair(ref, model, proc, case, formal=True, archived_s=stock, report=emit)
    l.need(result["status"] == "formal-complete" and len(result["cases"]) == 90, "Formal incomplete")
    emit(dict(kind="q128-L-complete", **{k: v for k, v in result.items() if k != "cases"}, cases=90))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    out = modes.add_parser("export")
    out.add_argument("results", type=Path)
    live = modes.add_parser("run")
    live.add_argument("--overlay", type=Path, required=True)
    live.add_argument("--bundle", type=Path, required=True)
    live.add_argument("--prior-s-sha256", required=True)
    args = p.parse_args()
    if args.command == "export":
        sys.stdout.buffer.write(export(args.results))
    else:
        run(args)


if __name__ == "__main__":
    main()
