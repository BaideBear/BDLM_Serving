"""One fixed-offer strict Live runner for bare, shadow and gated treatment."""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from triple import Triple, SIX, KEYS, digest

P = Path("/gs/work/gemma-live-q128-a3-7iDh2EqM")
A = Path("/gs/work/gemma-q128-live-frontier-a3-YuyGIbSQ")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(name, src):
    spec = spec_from_file_location(name, src)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def generated_bank(bank, torch):
    # Hash only written, live K/V slots of every layer, never capacity/padding.
    h = sha256()
    idx = torch.tensor([p-bank.base for p in bank.live], device=bank.device)
    check(bank.buffers and set(bank.buffers) == bank.visited, "partial KV projection")
    for layer, pair in sorted(bank.buffers.items()):
        check(set(bank.live) <= bank._written[layer], "unwritten live KV")
        for v in pair:
            h.update(v.index_select(-2, idx).contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return [len(bank.buffers), digest(bank.live), h.hexdigest()]


def install(raw, tape, meter, torch, entropy, special, treat, bridge):
    original, ledger, owed = raw._apply, Triple(), {}

    def call(states, pos, sample, prefix, cold, offer, route):
        head, = states
        s, base = head.sampler, raw.origin + 256*head.ordinal
        entry = dict(tick=raw.tick, block=head.ordinal, rows=list(pos), route=route, offer=offer,
                     resident=list(raw.bank.live), encoder_end=raw.cache.get_seq_length(),
                     dirty_before=sorted(head.rows.dirty), rng_start=bridge.rng_digest(s.rng),
                     age=s.age, initialized=sorted(head.rows.initialized), sc_before=sorted(s.sc))
        local = {p-base for p in pos}
        for (ordinal, r), (tok, born) in list(owed.items()):
            check(ordinal == head.ordinal, "unpaid vote crossed commit")
            if r in local:
                check(r in head.rows.dirty and s.ids[0,r].item() == tok, "unpaid/mismatched input")
                del owed[ordinal,r]
                meter["paid"] += 1
                meter["next_F"] += raw.tick == born+1
        consume, marks = s.consume, []

        def sampled(*args, **kw):
            out, proof = bridge.consume(s, consume, args, kw, torch=torch, entropy=entropy,
                                        ledger=ledger, block=head.ordinal, tick=entry["tick"],
                                        special=special, treatment=treat)
            if proof["extras"]:
                # Still in the same physical call; sampled IDs cannot change projected KV.
                proof["generated_kv"] = generated_bank(raw.bank, torch)
            marks.append(proof)
            return out

        with patch.object(s, "consume", sampled):
            ev = original(states, pos, sample, prefix, cold, offer, route)
        part, = ev["parts"]
        check(len(marks) == bool(part["sampled"]) and part["rows"] == sorted(local), "unpaid proposal")
        entry["proof"] = marks[0] if marks else None
        if marks:
            p, = marks
            check(p["rows"] == part["sampled"] and p["rng_before"] == entry["rng_start"], "row/rng")
            admit, edit, revoke, changed = set(), set(), set(), set()
            extras = set(p["extras"]) if treat else set()
            for j, r in enumerate(p["rows"]):
                old, native = p["old_bits"][j], p["native"][j]
                if not old and native: admit.add(r)
                if old and native and p["old_ids"][j] != p["stock_ids"][j]: edit.add(r)
                if old and not native: revoke.add(r)
                if p["written_ids"][j] != p["old_ids"][j]: changed.add(r)
                if r in extras:
                    check((head.ordinal,r) not in owed, "duplicate debt")
                    owed[head.ordinal,r] = (p["drawn"][j],entry["tick"])
            check(admit|extras == set(part["admitted"]) and edit == set(part["edited"])
                  and revoke == set(part["revoked"]) and changed == set(part["input_changed"])
                  and (set(entry["dirty_before"])-local)|admit|extras|changed|revoke == set(part["dirty_after"]),
                  "native writes or debt drift")
            meter.update(measured_masks=sum(not v for v in p["old_bits"]), extra=len(extras),
                         opportunities=len(p["extras"]), hit_ticks=bool(p["extras"]),
                         edited=len(edit), revoked=len(revoke))
        tape.append(entry)
        return ev

    raw._apply = call


def main(board, q, reference):
    cfg = json.loads(Path(reference).read_bytes())
    check(cfg["assignment"][str(board)] == q and SIX == cfg["cases"], "assignment/cohort")
    sys.path.insert(1, str(P))
    live = load("frozen_live", P/"run.py")
    sys.path.insert(1, str(A))
    import adapter as bridge
    qualified = load("qualified_frontier_checks", A/"run.py")
    live.Q = q
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]

    def guard(own):
        apps = subprocess.check_output(["nvidia-smi", "-i", str(board), "--query-compute-apps=pid,gpu_uuid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        check(time.time() < cfg["deadline"] and apps == (f"{os.getpid()}, {uuid}" if own else ""),
              ("deadline or board ownership", apps))

    guard(False)
    import torch
    import transformers
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import EntropyBoundSampler
    from bdlm_serving.evaluation import frozen90, scoring
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    check(str(torch.__version__) == "2.6.0+cu124" and transformers.__version__ == "5.12.0"
          and torch.cuda.device_count() == 1 and live.PROFILE == cfg["profile"]
          and sha256(live.SAMPLES.read_bytes()).hexdigest() == "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
          and sha256(Path(scoring.__file__).read_bytes()).hexdigest() == "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692", "stack")
    guard(False)
    torch.zeros(1, device="cuda:0")
    guard(True)
    live.emit("start", board=board, uuid=uuid, pid=os.getpid(), q=q, cases=SIX,
              profile=live.PROFILE, reference_sha=sha256(Path(reference).read_bytes()).hexdigest())
    proc = AutoProcessor.from_pretrained(live.MODEL, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        live.MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"":"cuda:0"}).eval()
    check(model.config.canvas_length == 256 and all(p.device == torch.device("cuda:0")
          and p.dtype == torch.bfloat16 for p in model.parameters()), "model placement")
    special = set(proc.tokenizer.all_special_ids)|set(model.generation_config.eos_token_id)|{model.generation_config.pad_token_id}
    tasks = frozen90.load_tasks(live.SAMPLES)

    def run(data, task, mode):
        guard(True)
        meter, tape = Counter(), []

        def opened(*a, **kw):
            h = open_strict_gemma(*a, **kw)
            if mode != "bare":
                install(h._request, tape, meter, torch, EntropyBoundSampler, special, mode=="triple", bridge)
            return h
        a = live.run(model, data, task, torch, observe, projectors, encoder_tape, opened, True)
        check(not a["error"] and a["projection_widths_verified"] == 85, (task["index"], mode, a["error"]))
        check(meter["paid"] == meter["extra"], "unpaid extras at terminal")
        return a, tape, meter

    controls = []
    for ref in cfg["archival_q128"]:
        i = ref["index"]
        task = tasks[i]
        data = live.prompt(proc, task)
        check(all(ref[k] == task[k] for k in ("index","seed","dataset","task_id"))
              and digest(data["input_ids"][0].tolist()) == ref["prompt_sha"]
              and input_digest(data) == ref["input_sha"], "frozen input")
        data = data.to("cuda:0")
        bare, _, _ = run(data, task, "bare")
        a, tape, meter = run(data, task, "shadow")
        sig = digest([a[k] for k in KEYS])
        check(sig == digest([bare[k] for k in KEYS]), (i, "bare/observer parity"))
        if q == 128:  # Provenance check only; no offer-dependent sampling policy.
            ps = [s["proof"] for s in tape]
            draws = [list(zip(*(p[k] for k in ("rows","old_ids","drawn","probs","native","stock_ids")),
                              strict=True)) if p else [] for p in ps]
            check(sig == ref["baseline"] and digest(draws) == ref["draws_sha"] and
                  [[t["tick"], t["proof"]["extras"]] for t in tape if t["proof"] and t["proof"]["extras"]] ==
                  ref["hits"], (i, "sealed A3 draws"))
        metrics = qualified.metrics(a, proc, scoring, task, special)
        live.emit("control", index=i, sig=sig, stats=meter, metrics=metrics, arm=a, tape=tape)
        controls.append((i,task,data,a,tape,meter,metrics))
    exposed = sum(bool(c[5]["opportunities"]) for c in controls)
    gate = exposed >= cfg["minimum_exposed_controls"]
    live.emit("gate", passed=gate, exposed=exposed, n=len(controls))
    if gate:
        for i,task,data,a,tape,_,stock in controls:
            b, trace, m = run(data, task, "triple")
            fork = qualified.audit_fork(i,tape,trace,a,b)
            live.emit("case", index=i, fork=fork, stats=m, stock=stock,
                      metrics=qualified.metrics(b,proc,scoring,task,special), same_ids=a["ids"]==b["ids"],
                      arm=b, tape=trace)
    live.emit("complete", controls=len(controls), treatments=len(controls) if gate else 0)


if __name__ == "__main__":
    main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
