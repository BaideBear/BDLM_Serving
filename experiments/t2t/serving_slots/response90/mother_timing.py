"""Gemma original native and W2 mothers, no candidate or simulated forwards."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

ROOT = Path("/data1/project_data/gx-erqw-20261123")
H4 = "d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--indices", nargs="+", type=int, default=[0, 31, 82])
    args = p.parse_args()
    run_begin = perf_counter()
    import torch
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.runtime.diffusiongemma import account, observe
    from bdlm_serving.runtime.diffusiongemma_wave import generate
    from experiments.t2t.serving_slots.shared_gemma_worker import load

    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or str(props.uuid).lower().removeprefix("gpu-") != H4:
        raise RuntimeError("requires only n164 H4")
    base = ROOT/"runtime/t2t-native-1125"
    tasks = load_tasks(base/"prefix90/samples.json")
    t0 = perf_counter()
    handle = load(ROOT/"models/diffusiongemma-cd40195")
    model, proc = handle.model, handle.processor
    torch.cuda.synchronize()
    cold_load = perf_counter() - t0
    results = []
    with torch.inference_mode():
        for i in args.indices:
            task = tasks[i]
            for path in ("native", "flow_w2"):
                begin = perf_counter()
                data = proc.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True,
                    return_tensors="pt").to(model.device)
                cfg = model.generation_config
                plen = data["input_ids"].shape[1]
                torch.manual_seed(task["seed"])
                # Observe real sampler calls. Do not re-run the decoder for the signal.
                denoise = model._denoising_step
                measured = []

                def step(**kw):
                    sampler = kw["sampler"]
                    prev = getattr(sampler, "accepted_token_mask", None)
                    was = None if prev is None else prev.detach().clone()
                    result = denoise(**kw)
                    now = sampler.accepted_token_mask.bool()
                    eligible = torch.ones_like(now) if was is None else ~was.bool()
                    measured.append([int((now & eligible).sum()), int(eligible.sum())])
                    return result

                with observe(model) as events, patch.object(model, "_denoising_step", step):
                    if path == "native":
                        out = model.generate(**data, max_new_tokens=2048)
                        ids, _ = account(events, out.sequences[0, plen:].tolist(), plen, 256,
                            2048, set(cfg.eos_token_id), handle.special_ids, cfg.pad_token_id,
                            out.tokens_per_forward.item())
                        if len(measured) != sum(tag == "decoder" for tag, _ in events):
                            raise RuntimeError("missed native denoising callback")
                        archive = base/"frozen90-native/gemma"/f"{i:02d}-native256.json"
                        double = 0
                    else:
                        ids, trace = generate(model, data, path, dict(cap=2048, block_size=256,
                            flowblock_spawn_threshold=.8))
                        archive = base/"prefix90/gemma-wave-reference90"/f"{i:02d}-flow_w2.json"
                        double = sum(t["active"] == 2 for t in trace)
                torch.cuda.synchronize()
                end_decode = perf_counter()
                text = proc.tokenizer.decode(ids, skip_special_tokens=True)
                score = scoring.score(text, task)
                ref = json.loads(archive.read_bytes())
                if task["task_id"] != ref["task_id"] or task["seed"] != ref["seed"]:
                    raise RuntimeError("frozen sample mismatch")
                r = dict(index=i, task_id=task["task_id"], path=path, seed=task["seed"],
                    token_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    output_match=ids == ref["output_ids"], event_match=[list(e) for e in events] == ref["events"],
                    decoder_f=sum(tag == "decoder" for tag, _ in events),
                    encoder_f=sum(tag == "encoder" for tag, _ in events)-1,
                    prefill_q=plen, score=bool(score["correct"]), active_two_steps=double,
                    denoise_calls=len(measured), ratio_ge_08=sum(5*n >= 4*max(k,1) for n,k in measured),
                    # These counts are per active sampler, not post-retirement action eligibility.
                    generation_and_tokenize_s=end_decode-begin, score_and_compare_s=perf_counter()-end_decode)
                results.append(r)
                print(json.dumps(r), flush=True)
    report = dict(gpu=str(props.uuid), name=props.name, torch=torch.__version__, cold_load_s=cold_load,
        python_e2e_s=perf_counter()-run_begin, rows=results,
        scope="original mothers, includes ratio observer and scoring, no branches")
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
