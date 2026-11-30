"""Read-only H0 payment census with full same-device fused-Q64 parity."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

import gemma_ordinary_factor as factor

ANCHORS = (0, 10, 20, 30, 50, 70)
PANEL = ANCHORS + tuple(i for i in range(90) if i not in ANCHORS)
PROTOCOL = "q64-ordered-payment-next-observation-v1"
ROOT = Path("/data1/project_data/gx-erqw-20261123/results")
FROZEN = ROOT / "ordered-mask-right-prefix-1130-v1/gemma-frozen-p.json"
SEALED_PARENT = ROOT / "gemma-live-q32q64-close-prefix-confirm84-v1/verified90-both.json"
SEALED_PARENT_SHA = "0926efdde6945a8556494f5d1aaf9a841350a53ebc1cb88c1e235dc82f0f03b9"
PHYSICAL_MANIFEST = ROOT.parent / "runtime/gemma-q32-debt-rank-h0-six-v1/source.sha256"
PHYSICAL_SHA = "4d25a379e827a5bb292f917a231326daf72508f806f5354afcdba752c264f806"


def run(mode, lane, outdir):
    if mode == "verify-lane":
        from gemma_ordinary_factor_receipt import read

        if lane != "H0" or outdir.name != lane:
            raise ValueError("verify-lane expects the H0 output directory")
        print(json.dumps(read(outdir.parent, mode), sort_keys=True), flush=True)
        return
    import torch
    from transformers import DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    import gemma_ordinary_factor_audit_base as base

    need, emit = base.need, base.emit
    need(lane == "H0" and mode in ("preflight", "run"), "H0 preflight/run only")
    need(base.fsha(FROZEN) == "bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9",
         "frozen right-prefix p registration drift")
    need(base.fsha(base.SAMPLES) == "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed",
         "frozen90 source drift")
    need(base.fsha(SEALED_PARENT) == SEALED_PARENT_SHA and base.fsha(PHYSICAL_MANIFEST) == PHYSICAL_SHA,
         "fused parent receipt or physical-code manifest drift")
    parent = json.loads(SEALED_PARENT.read_bytes())["lanes"]["A2"]
    need(parent["q"] == factor.Q and parent["den"] == 4 and parent["physical_verified"]
         and set(map(int, parent["pairs"])) == set(PANEL), "wrong historical Q64 fused parent")
    audit, proc, _, data, reg = base.preflight(lane)
    tasks = frozen90.load_tasks(base.SAMPLES)
    gpu = base.LANES[lane]
    reg.update(protocol=PROTOCOL, q=factor.Q, closing="verified-EOS + fused closing prefix (both arms)",
               frozen_p=base.fsha(FROZEN), anchors=list(ANCHORS), modified_algorithm=False,
               historical_fused_parent=SEALED_PARENT_SHA, physical_manifest=PHYSICAL_SHA,
               cases=[dict(frozen90.register(tasks[i]), input_sha256=input_digest(data[i]),
                           order=["control","observer"] if j % 2 == 0 else ["observer","control"])
                      for j,i in enumerate(PANEL)])
    if mode == "preflight":
        need(torch.cuda.device_count() == 0, "preflight sees CUDA")
        emit("registration", **reg)
        return
    need(json.loads((outdir/"preflight.ndjson").read_bytes()) == dict(kind="registration", **reg),
         "registration changed")
    need(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
         and not audit.apps(gpu), "bad GPU handoff")
    torch.zeros(1, device="cuda:0")
    base.check_devices(gpu)
    need(str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == gpu[4:],
         "CUDA device UUID mismatch")
    emit("start", protocol=PROTOCOL, lane=lane, gpu=gpu, pid=os.getpid(),
         registration=base.fsha(outdir/"preflight.ndjson"))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        base.WEIGHTS, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        experts_implementation="grouped_mm", device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == factor.B and set(model.generation_config.eos_token_id) == audit.EOS
         and all(p.dtype == torch.bfloat16 and p.device == torch.device("cuda:0") for p in model.parameters()),
         "wrong loaded model")
    base.Q = factor.Q  # Reuse the verified all-layer write wrapper.
    stock_install = audit.install

    def rng_state(sampler):
        h = sha256()
        for state in (sampler.rng.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()):
            h.update(state.cpu().numpy().tobytes())
        return h.hexdigest()

    rows = []
    for j, case in enumerate(reg["cases"]):
        i = case["index"]
        item = data[i].to("cuda:0")
        arms, frames, rng_tapes = {}, [], {}
        for arm in case["order"]:
            base.check_devices(gpu)
            rng_tapes[arm] = []

            def instrument(req, enabled, notes, torch, q, den, **kwargs):
                stock_install(req, enabled, notes, torch, q, den, **kwargs)
                factor.install(req, frames if arm == "observer" else None, rng_state, rng_tapes[arm])

            with patch.object(audit, "install", instrument):
                arms[arm] = base.measured(audit, model, item, tasks[i], proc, True)
        base.check_devices(gpu)
        need(arms["control"] == arms["observer"] and rng_tapes["control"] == rng_tapes["observer"],
             f"untouched fused control or RNG parity: {i}")
        v, tr = arms["observer"]
        counts = factor.summarize(tr, frames)
        need(v["input_sha256"] == case["input_sha256"] and 0 < v["N"] <= len(v["output_ids"])
             and v["F"] == v["decoder_F"] + v["encoder_F"]
             and v["decoder_F"] == sum(n for k,n in counts.items() if k.count("/") == 2 and k.endswith("/F"))
             and v["decoder_Q"] == sum(n for k,n in counts.items() if k.count("/") == 2 and k.endswith("/Q"))
             and all(0 <= token < model.config.text_config.vocab_size for token in v["output_ids"]),
             f"invalid output or bill: {i}")
        bill = dict(**{k:v[k] for k in base.BILLS}, terminal=(
                    "eos" if v["output_ids"][-1] in audit.EOS else "cap"),
                    ids_sha256=sha256(base.encoded(v["output_ids"]).encode()).hexdigest(),
                    tape_sha256=sha256(base.encoded(v["tape"]).encode()).hexdigest(),
                    rng_tape_sha256=sha256(base.encoded(rng_tapes["control"]).encode()).hexdigest(),
                    encoder_sha256=v["encoder_digest"])
        row = dict(index=i, gpu=gpu, identical=True, bill=bill, counts=counts)
        rows.append(row)
        emit("pair", **row)
        if j+1 == len(ANCHORS):
            anchor_counts = Counter()
            for r in rows:
                anchor_counts.update(r["counts"])
            for cause in ("admit", "cold_noise", "warm_noise"):
                need(any(n > 0 and k.endswith(f"/paid/{cause}/Q") for k,n in anchor_counts.items()),
                     f"missing actual paid exposure for {cause}")
            emit("qualified", anchors=list(ANCHORS), untouched_close_control=True,
                 identical=len(rows), extra_forwards_in_observer=0,
                 overlap="each anchor counted once per arm in frozen90")

    def summary(cohort):
        need(cohort, "empty cohort")
        vs = [r["bill"] for r in cohort]
        sums = {k:sum(v[k] for v in vs) for k in base.BILLS}
        counts = Counter()
        for r in cohort:
            counts.update(r["counts"])
        return dict(bill=dict(sums, TPF=mean(v["N"]/v["F"] for v in vs), TE=sums["N"]/sums["decoder_Q"],
                              terminal=dict(Counter(v["terminal"] for v in vs))),
                    cases=len(cohort), identical=len(cohort), counts=dict(counts))

    need(sorted(r["index"] for r in rows) == list(range(90)), "panel coverage")
    result = {name:summary([r for r in rows if f(r["index"])]) for name,f in
              (("frozen90", lambda i: True), ("original30", lambda i: i < 30), ("new60", lambda i: i >= 30))}
    receipt = base.save(outdir/"panel-compact.json", dict(protocol=PROTOCOL, registration=reg,
                        rows=sorted(rows, key=lambda r:r["index"]), cohorts=result))
    emit("complete", cases=90, receipt_sha256=receipt, cohorts=result)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
