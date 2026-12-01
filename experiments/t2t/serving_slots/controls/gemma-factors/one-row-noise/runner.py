"""Cold sample funded by one renoise-only write, physically due at t+1."""
import importlib.util
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
from unittest.mock import patch

from screen import need, PANEL, SOURCE, prefix, rejected_changes

Q, B = 32, 256
BOARD = "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1"
NATIVE = "cded57b7e365f0265b1c088e993c358b5f70acdf48055fce396540b4d9d691bc"
spec = importlib.util.spec_from_file_location("strict_collector", "gemma-q32-a1.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def guard(loaded):
    query = ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits"]
    apps = subprocess.check_output(query+["--query-compute-apps=pid"], text=True).split()
    dev = subprocess.check_output(query+["--query-gpu=uuid,memory.used,utilization.gpu"], text=True).strip()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == BOARD and
         (apps == [str(os.getpid())] and dev.startswith(BOARD+",") if loaded
          else not apps and dev == BOARD+", 0, 0"), f"A0 ownership drift: {apps}, {dev}")


def remove_column(k, v, mask, idx, torch):
    need(k.shape[-2] == v.shape[-2] == mask.shape[-1] and mask.dtype == torch.bool
         and 0 <= idx < k.shape[-2] and k.shape[-2] > 1, "Cannot isolate stale decoder KV column")
    # SDPA receives no copy of this K or V, rather than a masked stale tensor.
    keep = torch.arange(k.shape[-2]-1, device=k.device)
    keep = keep + (keep >= idx).to(keep.dtype)
    return k.index_select(-2, keep), v.index_select(-2, keep), mask.index_select(-1, keep)


def attach(handle, torch, marks, outstanding):
    req = handle._request
    execute = req._apply
    previous = None

    def run(states, pos, sampled, pfx, cold, offer, route):
        nonlocal previous
        head, = states
        r, s = head.rows, head.sampler
        tick, ordinal = req.tick, head.ordinal
        base = req.origin+B*ordinal
        accepted = set(r.accepted)
        due = {base+i for i in r.dirty}
        eligible = previous[2] & set(r.dirty) if previous and previous[:2] == (tick-1, ordinal) else set()
        unvisited = set(range(B)) - r.initialized
        need(offer == Q and len(pos) <= Q and req.tail is None and not req.rebuild
             and due <= set(pos), "Not a hard-Q32 native single-head plan")
        mark = outstanding[0] if outstanding else None
        if mark is not None:
            absolute = base+mark["delay"]
            need(mark["tick"]+1 == tick and mark["head"] == ordinal
                 and absolute in due and absolute in pos
                 and int(s.ids[0, mark["delay"]]) == mark["delayed_id"] and len(due) <= 2,
                 "Debt deadline: original outstanding ID not physically selected on the next call")
        if (mark is None and route == "drain" and not sampled and not pfx and not cold
                and len(pos) == len(due) == Q and unvisited and eligible
                and head.can_sample and s.phase == "sample"):
            local, new = min(eligible), min(unvisited)
            absolute, cold_abs = base+local, base+new
            bank = req.bank
            need(local not in accepted and local in s.sc and new not in s.sc
                 and absolute in bank.live and cold_abs not in bank.live,
                 "Delayed row is not resident rejected debt or replacement is not cold")
            keep = tuple(sorted((set(pos)-{absolute}) | {cold_abs}))
            layers = []
            original = bank.extend

            def extend(layer, q, k, v, mask=None):
                x, y, allowed = original(layer, q, k, v, mask)
                prefix_len = k.shape[-2] - q.shape[-2]
                need(absolute not in bank.positions and cold_abs in bank.positions
                     and bank.positions == list(keep) and not bank.bypass
                     and x.shape[-2] == prefix_len + len(bank.live), "Incorrect decoder KV address map")
                ix = prefix_len + bank.live.index(absolute)
                need(bool(allowed[..., ix].all()), "Stale-column receipt did not identify a visible decoder key")
                x, y, allowed = remove_column(x, y, allowed, ix, torch)
                layers.append([layer, prefix_len, ix, x.shape[-2]])
                return x, y, allowed

            one = dict(tick=tick, head=ordinal, delay=local, cold=new, pending_before=sorted(due),
                       delayed_id=int(s.ids[0, local]), cold_id=int(s.ids[0, new]),
                       sampler_age_before=s.age, hidden_layers=layers)
            with patch.object(bank, "extend", extend):
                event = execute(states, keep, {cold_abs}, (), (cold_abs,), Q, "sparse")
            need(sorted(x[0] for x in layers) == list(range(30)) and bank.visited == set(range(30))
                 and set(r.dirty) <= {local,new} and local in r.dirty and s.age == one["sampler_age_before"]+1
                 and new in s.sc and int(s.ids[0, local]) == one["delayed_id"]
                 and not event["encoded"], "Missing isolation, sample, or next-tick debt certificate")
            outstanding.append(one)
        else:
            if mark is None:
                event = execute(states, pos, sampled, pfx, cold, offer, route)
            else:
                bank, paid = req.bank, []
                original = bank.extend

                def repay(layer, q, k, v, mask=None):
                    need(absolute in bank.positions and not bank.bypass, "Debt omitted at a decoder layer")
                    x, y, allowed = original(layer, q, k, v, mask)
                    need(layer in bank.visited and absolute in bank._written[layer],
                         "Debt write not recorded at a decoder layer")
                    paid.append(layer)
                    return x, y, allowed

                with patch.object(bank, "extend", repay):
                    event = execute(states, pos, sampled, pfx, cold, offer, route)
                need(sorted(paid) == list(range(30)) and absolute in event["positions"],
                     "Debt not physically paid")
                mark["repaid_layers"] = sorted(paid)
                mark["repaid_tick"] = tick
                marks.append(outstanding.pop())
        p, = event["parts"]
        after = (accepted | set(p["admitted"])) - set(p["revoked"])
        previous = tick, ordinal, rejected_changes(p, accepted, after)
        return event

    req._apply = run


def audit(raw, marks, outstanding, item):
    need(not outstanding and bool(marks), "No intervention or unrepaid final write")
    first = marks[0]
    actual = {k:first[k] for k in ("tick", "head", "delay", "cold")}
    need(actual == {k:item["first"][k] for k in actual}
         and prefix(raw, first["tick"]) == item["pre_fork_sha"] and first["pending_before"] == item["due"]
         and first["delayed_id"] == item["delayed_id"], "First fork does not replay the sealed same-A0 stock")
    exceptions = {}
    for m in marks:
        tick, head, local = (m[k] for k in ("tick", "head", "delay"))
        base = len(raw["prompt"])+B*head
        delayed, cold = base+local, base+m["cold"]
        e,n = raw["events"][tick:tick+2]
        pos, ids = raw["decoder"][tick]
        paid, paid_ids = raw["decoder"][tick+1]
        need(e["ordinal"] == n["ordinal"] == head and m["repaid_tick"] == tick+1 and tick not in exceptions
             and e["q"] == 32 and sorted(x[0] for x in m["hidden_layers"]) == list(range(30))
             and m["repaid_layers"] == list(range(30)) and e["sampled_absolute"] == [cold]
             and set(pos) == (set(m["pending_before"])-{delayed}) | {cold}
             and ids[pos.index(cold)] == m["cold_id"] and delayed in e["dirty_after_absolute"]
             and delayed in n["dirty_before_absolute"] and delayed in paid
             and paid_ids[paid.index(delayed)] == m["delayed_id"],
             "Raw tape did not prove exact next-forward payment")
        exceptions[tick] = {delayed}
    # Retain the frozen scorer, physical layer, debt recurrence and EOS audit.
    old = "and set(sorted(debt)[:Q]) <= physical,"
    new = "and set(sorted(debt)[:Q]) - physical == verified_exceptions.get(tick, set()),"
    source = inspect.getsource(d.audit)
    need(source.count(old) == 1, "Frozen mandatory-audit anchor drift")
    ns = dict(vars(d), verified_exceptions=exceptions)
    exec(compile(source.replace(old, new), "<verified-one-tick-exception>", "exec"), ns)
    return ns["audit"](raw, False)


def main():
    guard(False)
    from importlib.metadata import version
    import torch
    import transformers
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from transformers.models.diffusion_gemma import generation_diffusion_gemma as native
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.evaluation.scoring import score
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
    from bdlm_serving.runtime.diffusiongemma import check_snapshot

    name = "one-tick-registration.json"
    reg = json.loads(Path(name).read_bytes())
    need(tuple(i["index"] for i in reg["panel"]) == PANEL and reg["offer"] == Q
         and reg["runner_sha"] == d.file_hash(__file__) and d.file_hash("source.sha256") == SOURCE
         and d.file_hash(native.__file__) == NATIVE and str(transformers.__file__).startswith("/gs/env/deps/")
         and torch.__version__ == "2.6.0+cu124" and transformers.__version__ == "5.12.0"
         and version("math-verify") == "0.8.0"
         and d.file_hash(d.SAMPLES) == "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
         and d.file_hash(d.SCORER) == "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692",
         "Frozen runtime changed")
    need(score("def f(): return 23", {"dataset":"humaneval", "source":{
        "entry_point":"f", "prompt":"", "test":"def check(f): assert f() == 23"}})["correct"],
         "Official scorer preflight failed")
    board = dict(commit="6175e24b37d81d55361b0565ef107ad1e04f3cb6", profile=d.PROFILE, offer=Q,
                 cap=d.CAP, uuid=BOARD, pid=os.getpid(), host=socket.gethostname(),
                 source_sha256=SOURCE, torch=torch.__version__, transformers=transformers.__version__,
                 checkpoint_manifest=d.file_hash("benchmarks/checkpoints/diffusiongemma.json"),
                 registration_sha256=d.file_hash(name))
    d.emit("registered", **board)
    check_snapshot(d.CKPT)
    need(torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).lower()
         .removeprefix("gpu-") == BOARD[4:], "Wrong physical GPU")
    proc = AutoProcessor.from_pretrained(d.CKPT, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(d.CKPT, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"":"cuda:0"}).eval()
    guard(True)
    d.emit("loaded", pid=os.getpid(), uuid=BOARD)
    tasks, rows = load_tasks(d.SAMPLES), []
    with torch.inference_mode():
        for item in reg["panel"]:
            i = item["index"]
            guard(True)
            marks, outstanding = [], []

            def start(*a, **kw):
                h = open_strict_gemma(*a, **kw, profile=d.PROFILE)
                attach(h, torch, marks, outstanding)
                return h

            d.emit("case_start", index=i)
            raw = d.collect(model, proc, tasks[i], start, board)
            payload = dict(raw=raw, marks=marks, outstanding=outstanding)
            seal = d.digest(payload)
            d.emit("tape", index=i, sha=seal, payload=payload)
            need(raw["error"] is None, raw["error"])
            need(raw["identity"] == {k:item[k] for k in raw["identity"]}
                 and raw["prompt_sha256"] == item["prompt_sha256"], "Paired prompt/seed drift")
            summary = audit(raw, marks, outstanding, item)
            row = dict(index=i, strict=item["strict"], treatment=summary, applied=len(marks),
                       first={k:marks[0][k] for k in ("tick","head","delay","cold","repaid_tick")})
            rows.append(row)
            d.emit("pair", tape_sha=seal, **row)
            if i == 7:
                d.emit("qualified", index=i, first=row["first"], applied=row["applied"])
    d.emit("complete", count=len(rows), pairs=rows)


if __name__ == "__main__":
    main()
