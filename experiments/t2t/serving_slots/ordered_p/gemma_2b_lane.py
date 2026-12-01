"""A0 direct Q512. One compressed frame in flight; n164 fsync+SHA ACK before next case."""
import contextlib
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


MAX_FRAME = 32 << 20
MAX_RAW = 128 << 20
UUID = "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1"
SCOPE = "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1"
MOD = "experiments.t2t.serving_slots.ordered_p"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def publish(wire, name, data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    require(len(raw) <= MAX_RAW, "raw receipt exceeds bound")
    blob = gzip.compress(raw, compresslevel=1, mtime=0)
    h = digest(blob)
    require(len(blob) <= MAX_FRAME, "compressed receipt exceeds bound")
    wire.write(f"{name} {len(blob)} {h}\n".encode())
    wire.write(blob)
    wire.flush()
    require(sys.stdin.buffer.readline(130) == (h+"\n").encode(), "missing archive ACK")
    return h


def receive(root):
    require(root.parent == Path(SCOPE) and re.fullmatch(r"gemma-q512-A0\.\w+", root.name),
            "archive destination outside lane")
    # Preserve all prior files; a retry must have an independent attempt directory.
    names = ["run", "qualification", *(f"{i:02d}" for i in range(90)), "complete"]
    for name in names:
        header = sys.stdin.buffer.readline(160).decode().split()
        require(len(header) == 3 and header[0] == name, f"expected {name}, not {header[:1]}")
        n, h = int(header[1]), header[2]
        require(0 < n <= MAX_FRAME and re.fullmatch(r"[0-9a-f]{64}", h), "invalid frame")
        blob = sys.stdin.buffer.read(n)
        require(len(blob) == n and digest(blob) == h, "truncated/corrupt receipt")
        # gzip + JSON must decode before a receipt or ACK can exist.
        raw = gzip.decompress(blob)
        require(len(raw) <= MAX_RAW, "raw receipt too large")
        data = json.loads(raw)
        if name.isdigit():
            require(data["index"] == int(name) and data["model"] == "gemma"
                    and data["offer"] == 512 and data["attention_mask_verified"], "wrong case")
        tmp = root / (name+".partial")
        with tmp.open("xb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, root/(name+".json.gz"))
        tmp.unlink()
        with (root/"acks.jsonl").open("a") as f:
            f.write(json.dumps(dict(name=name, bytes=n, sha256=h))+"\n")
            f.flush()
            os.fsync(f.fileno())
        fd = os.open(root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        print(h, flush=True)


def worker():
    # Keep the data pipe exclusively for frames, even if a dependency uses print().
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from types import SimpleNamespace
    from experiments.t2t.serving_slots import shared_gemma_worker as loader
    from experiments.t2t.serving_slots.ordered_p import full2b_exec as exe, full2b_runner as runner
    from experiments.t2t.serving_slots import gemma_fixed_dual_eval as ev
    from bdlm_serving.methods.t2t.budget_family import Law
    import torch
    import transformers

    require(socket.gethostname().split(".")[0] == "n1" and os.environ["CUDA_VISIBLE_DEVICES"] == UUID
            and torch.cuda.device_count() == 1, "not exclusively pinned to A0")
    opts = SimpleNamespace(checkpoint=Path("/gs/models/diffusiongemma-cd40195"),
                           samples=Path("/gs/code/samples.json"), gpu_uuid=UUID,
                           idle=runner._check_idle(UUID))
    indices = tuple(range(90))
    tasks = runner._load_tasks(opts.samples)
    print("A0: verifying snapshot and loading checkpoint", file=sys.stderr, flush=True)
    h = loader.load(opts.checkpoint)
    manifest = runner._manifest("gemma", opts, indices, h)
    manifest.update(lane="A0", host=socket.gethostname(), torch=torch.__version__,
                    transformers=transformers.__version__, qualification_index=0,
                    stage_sha256=digest(Path("source.sha256").read_bytes()),
                    lane_sha256=digest(Path(__file__).read_bytes()), gate_control="half")
    run_hash = publish(wire, "run", manifest)
    task = tasks[0]
    row = exe.eval_gemma(h, task, require_dual=True)
    p = row["probe"]
    require(row["max_decoder_Q"] == 512 and row["offer"] == 512 and p["ok"]
            and p["wave_mask"]["ok"] and p["wave_mask"]["complete_layers"]
            and not p["wave_mask"]["violations"] and row["attention_mask_verified"]
            and p["gate_witness"] > 0 and p["dual_events"] == p["full_ab_events"] > 0,
            "physical two-block or gate witness missing")
    data = h.processor.apply_chat_template(
        [dict(role="user", content=task["prompt"])], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(h.device)
    control = ev.audited(h.model, data, seed=task["seed"], q=512, ablation="00",
                         policy={"top_gate": "half"}, law=Law())
    first = row["trace"][0]
    other = next((i for i, e in enumerate(control["trace"]) if e["route"] == "dense_joint"), None)
    require(first["route"] == "dense_joint" and first["opened"] == 1 and first["q"] == 512
            and first["head_mask_before"] == 256 and (other is None or other > 0),
            "gate control did not discriminate at first paid tick")
    row.update(gate_control=dict(ok=True, arm_first=0, control_first=other,
                                 trace=control["trace"]), run_sha256=run_hash)
    probe_hash = publish(wire, "qualification", row)
    del row, first, control, data
    receipts, summaries = {}, []
    for i in indices:
        row = exe.eval_gemma(h, tasks[i], require_dual=True)
        require(row["index"] == i and row["trace"][0]["route"] == "dense_joint"
                and row["trace"][0]["opened"] == 1 and row["max_decoder_Q"] == 512
                and row["attention_mask_verified"] and row["probe"]["gate_witness"] > 0
                and row["F"] == row["decoder_F"] + row["encoder_F"]
                and row["Q"] == row["decoder_Q"] + row["encoder_Q"], "invalid formal receipt")
        row.update(run_sha256=run_hash, qualification_sha256=probe_hash)
        receipts[f"{i:02d}"] = publish(wire, f"{i:02d}", row)
        summaries.append({k: row[k] for k in (
            "index", "N", "F", "Q", "decoder_Q", "TPF", "TE", "correct", "attention_mask_verified",
            "logits_equality")} | {"probe": {k: row["probe"][k] for k in (
                "ok", "gate_witness", "full_ab_events", "dual_events")}})
        del row
    publish(wire, "complete", dict(status="complete", run_sha256=run_hash,
                                  qualification_sha256=probe_hash, receipts=receipts,
                                  summary=runner._summarise(summaries, "gemma")))


def relay(stage, root, sock):
    require(re.fullmatch(r"/dev/shm/gemma-2b-A0\.\w+", stage)
            and re.fullmatch(re.escape(SCOPE)+r"/gemma-q512-A0\.\w+", root), "invalid endpoints")
    name = Path(__file__).name
    lane = f"{stage}/experiments/t2t/serving_slots/ordered_p/gemma_2b_lane.sh"
    transport = ["ssh", "-oBatchMode=yes", "-oServerAliveInterval=20", "-oServerAliveCountMax=6"]
    # Only pipes are cross-connected locally, never files. ACKs go back to A0.
    with contextlib.ExitStack() as ctx:
        archive = ctx.enter_context(subprocess.Popen(
            [*transport, "n164", f"umask 077; exec python3 -Bu '{root}/{name}' receive '{root}' 2>'{root}/receiver.err'"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        source = ctx.enter_context(subprocess.Popen(
            [*transport, "-S", sock, "A800-80g-2", f"exec bash '{lane}' '{stage}'"],
            stdin=archive.stdout, stdout=archive.stdin))
        archive.stdin.close()
        archive.stdout.close()
        src_rc, dst_rc = source.wait(), archive.wait()
    subprocess.run([*transport, "n164", f"umask 077; printf '%s\\n' '{src_rc} {dst_rc}' > '{root}/exit'"],
                   check=True)
    return src_rc or dst_rc


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "receive":
        receive(Path(args[0]))
    elif cmd == "relay":
        sys.exit(relay(*args))
    elif cmd == "worker":
        worker()
    else:
        raise SystemExit(64)
