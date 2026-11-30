"""Replay the six S-only wins on H0. Run inside a fresh copy of the sealed H0 source."""
import gzip
import json
import os
from pathlib import Path
import sys

import gemma_combined_sparse as obs
import gemma_combined_sparse_q128 as fixed
import gemma_q32_closing_run as env
import q128_archived_factor as factor


PANEL = (16, 24, 25, 29, 41, 86)
RESULTS = env.BASE / "results"
S = RESULTS / "gemma-live-q128-close-prefix-confirm84-v1"
V1 = RESULTS / "gemma-combined-sparse-h0.q128.oWm7WLQl"
HIST = RESULTS / "gemma-live-q128-frozen90-h0-torch29-v1-r2"
FACTOR = "296d01fabad262d9cf71e181609d40914c9ef67f4bbd0b0e410030d082fb8b9f"
PAIRS = "4ade4ef8e01c4942ef4c27488589d6618a012742750cb7fba1437e7771990ef2"


def load(path):
    return json.loads(path.read_bytes())


def project(model, data, task, arm):
    import torch
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import open_combined_request

    torch.manual_seed(task["seed"])
    notes, steps = [], []
    with obs.physical(model) as tape:
        if arm == "fixed":
            req = open_combined_request(model, data, q=128, seed=task["seed"], cap=2048)
        else:
            req = open_strict_gemma(model, data, initial_offer=128, seed=task["seed"],
                                    profile="dense_stop_joint_verified_eos", max_new_tokens=2048)
            factor.install(req._request, arm == "fused", notes, torch)
        while req.status == "ready":
            obs.need(len(steps) < 4096, "unbounded request")
            steps.append(req.step(128))
        obs.need(req.status == "done", "incomplete request")
        ids = list(req.tokens if arm == "fixed" else req.result())
    frames, eos, dq, enc = obs.canonical(128, data["input_ids"].shape[1], steps, tape, ids)
    return steps, frames, eos, dq, enc, ids, notes


def main(mode, out):
    import torch
    from transformers import DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import frozen90, scoring
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from experiments.t2t.serving_slots.ordered_p import gemma_combined_request

    audit, proc, _, data, reg = env.preflight("H0")
    tasks = frozen90.load_tasks(env.SAMPLES)
    hist, pairs = load(S/"registration.json"), load(S/"verified90.json")["pairs"]
    obs.need(env.fsha(S/"verified90.json") == PAIRS and env.fsha(factor.__file__) == FACTOR
             and env.fsha(gemma_combined_request.__file__) == fixed.BEHAVIOR_SHA,
             "archived source or receipt changed")
    cases = []
    for i in PANEL:
        t, h, v = tasks[i], hist["rows"][str(i)], load(V1/f"H0/Q128/{i:02d}.json")
        obs.need(all(t[k] == h[k] for k in ("task_id", "dataset", "seed", "index"))
                 and all(t[k] == v[k] for k in ("task_id", "seed", "index"))
                 and h["input_sha"] == input_digest(data[i]) == v["input_sha256"]
                 and pairs[str(i)]["control"]["correct"] and not v["correct"], "wrong frozen pair")
        cases.append(dict(index=i, task=t["task_id"], seed=t["seed"], input=v["input_sha256"]))
    contract = dict(cases=cases, q=128, p=[1, 4], cap=2048, weights=reg["checkpoint"],
                    torch=reg["torch"], scorer=reg["scorer"], manifest=os.environ["GEMMA_CLOSING_SOURCE"])
    if mode == "preflight":
        obs.need(not torch.cuda.device_count(), "visible GPU during preflight")
        print(json.dumps(contract))
        return
    obs.need(mode == "run" and load(out/"registration.json") == contract
             and os.environ.get("CUDA_VISIBLE_DEVICES") == obs.GPU and torch.cuda.device_count() == 1
             and not audit.apps(obs.GPU), "wrong GPU handoff")
    torch.zeros(1, device="cuda:0")
    env.check_devices(obs.GPU)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(env.WEIGHTS, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
            device_map={"": "cuda:0"}).eval()
    special = set(proc.tokenizer.all_special_ids) | obs.EOS | {model.generation_config.pad_token_id}
    obs.need(model.config.canvas_length == 256 and set(model.generation_config.eos_token_id) == obs.EOS,
             "unexpected stop IDs or block size")
    for j, i in enumerate(PANEL):
        for arm in (("fixed", "S", "fused") if j % 2 == 0 else ("fused", "S", "fixed")):
            env.check_devices(obs.GPU)
            obs.emit("start", index=i, arm=arm)
            t = tasks[i]
            steps, frames, eos, dq, enc, ids, notes = project(model, data[i].to("cuda:0"), t, arm)
            text = proc.tokenizer.decode(ids, skip_special_tokens=True)
            score = scoring.score(text, t)
            bill = dict(correct=score["correct"], N=sum(x not in special for x in ids),
                        F=len(steps)+enc, decoder_F=len(steps), encoder_F=enc, decoder_Q=dq, encoder_Q=256*enc)
            r = fixed.receipt(t, input_digest(data[i]), frames, eos, bill, ids)
            key = {"S":"control", "fused":"treatment"}.get(arm)
            flags = dict(fixed_archive_exact=(r == load(V1/f"H0/Q128/{i:02d}.json")) if not key else None,
                         old_H0_ids=ids == load(HIST/f"case-{i:02d}.json")["output_ids"] if arm=="S" else None,
                         A800_ids=ids == pairs[str(i)]["ids"][key] if key else None)
            with gzip.open(out/f"{i:02d}-{arm}.json.gz", "xt") as f:
                json.dump(dict(steps=steps, frames=frames, ids=ids, text=text, score=score, notes=notes,
                               receipt=r, **flags), f, separators=(",", ":"))
            obs.emit("done", index=i, arm=arm, **bill, **flags)
            if arm == "fixed":
                obs.need(flags["fixed_archive_exact"], "formal H0 physical replay changed")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
