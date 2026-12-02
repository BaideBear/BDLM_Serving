"""GPU acceptance: compare a real packed decoder with serial per-request projections."""
import argparse
import json
import os
from pathlib import Path


def run(checkpoint, *, five=False, crossover=False):
    import torch
    from transformers import AutoProcessor
    from integrations.sglang.gemma_entry import resolve_srt_entry
    from bdlm_serving.runtime.mixedq_gemma_reference import make_canvas, tokenize_prompt
    from tools.mixedq_gemma_packed_fixture import fixture

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name(0):
        raise RuntimeError("requires exactly one authorized H800")
    entry = resolve_srt_entry(checkpoint).from_checkpoint(checkpoint, device="cuda:0")
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    if five:
        return check_five(entry, processor)
    prompts = {"a": "Name the capital of France.", "b": "Write the smallest three odd integers in order."}
    caches = {k: entry.encode_text(tokenize_prompt(processor, p)["input_ids"]) for k, p in prompts.items()}
    origins = {k: int(v.get_seq_length()) for k, v in caches.items()}
    plans = fixture(list(origins.values()))
    vocab = entry.hf_model.config.text_config.vocab_size
    waves = [{k: make_canvas(vocab, seed=100+i) for i, k in enumerate(prompts)}]
    waves.append({k: v.clone() for k, v in waves[0].items()})
    for r in plans[1].receipt.requests:
        offsets = [s.position-r.block_start for s in r.resident if s.dirty]
        waves[1][r.request_id][0, offsets] = (waves[0][r.request_id][0, offsets] + 1) % vocab

    references = {}
    for k, cache in caches.items():
        with entry.open_canvas(cache) as single:
            for tick, plan in enumerate(plans):
                r = next(r for r in plan.receipt.requests if r.request_id == k)
                offsets = [p-origins[k] for p in r.query_positions]
                references[tick, k] = single.project(waves[tick][k], offsets, r.requested_q)[0]
    if crossover:
        return check_crossover(entry, plans, caches, origins, waves, references)
    return compare_packed(entry, plans, caches, origins, waves, references)


def check_crossover(entry, plans, caches, origins, waves, references):
    import torch
    from itertools import combinations
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, build_plan
    from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder

    class GroupwiseSDPA(PackedGemmaDecoder):
        def _prepare_attention(self, plan, layer, reads):
            indices = [self._indices(r) for r in reads]
            module = self.attentions[layer.index]
            def run(q, k, v):
                parts = []
                for part, idx in zip(q.split(plan.group_qlens), indices, strict=True):
                    query = part.transpose(0, 1).unsqueeze(0)
                    key, value = [kv.index_select(0, idx).transpose(0, 1)[None] for kv in (k, v)]
                    out, _ = sdpa_attention_forward(module, query, key, value, None,
                                                    scaling=layer.attention_scale, is_causal=False)
                    parts.append(out[0])
                return torch.cat(parts)
            return run

    arms = {"serial_HF_reference": references}
    with torch.inference_mode():
        for model_cls, backend in ((PackedGemmaDecoder, "triton"), (GroupwiseSDPA, "sdpa")):
            for packed in (False, True):
                outputs = {}
                core = model_cls(entry.hf_model)
                for i, plan in enumerate(plans):
                    subplans = [plan] if packed else [
                        build_plan(GemmaReceipt((r,))) for r in plan.receipt.requests]
                    for sub in subplans:
                        ids = torch.stack([waves[i][k][0, p-origins[k]]
                                           for k, p in zip(sub.flat_request_ids, sub.flat_positions)])
                        out = core.project(sub, ids, caches)
                        if not out.isfinite().all():
                            raise RuntimeError("nonfinite crossover output")
                        for g in sub.groups:
                            outputs[i, g.request_id] = out[g.flat_start:g.flat_end]
                arms[f"{'packed' if packed else 'serial'}_{backend}"] = outputs
        pairs = {}
        for left, right in combinations(arms, 2):
            rows = []
            for key in references:
                a, b = arms[left][key], arms[right][key]
                d = (a - b).abs()
                diff = (a.argmax(-1) != b.argmax(-1)).nonzero()[:, 0].tolist()
                rows.append(dict(tick=key[0]+1, request=key[1], n=len(a), top1_diff=len(diff),
                                 different_row_indices=diff, max_abs=d.max().item(),
                                 mean_abs=d.mean().item(), exact=torch.equal(a,b)))
            pairs[f"{left}:{right}"] = rows
    return dict(scope="two fixed replay waves, crossed decoder packing and attention backend; no timing",
                gpu=str(torch.cuda.get_device_properties(0).uuid), origins=origins, pairs=pairs)


def check_five(entry, processor):
    import torch
    from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from tools.mixedq_gemma_packed_fixture import all_tier_fixture

    qs = (32, 64, 128, 256, 512)
    caches = {f"q{q}": entry.encode_text(tokenize_prompt(
        processor, "List integers." + " More." * i)["input_ids"]) for i, q in enumerate(qs)}
    plan = all_tier_fixture([int(v.get_seq_length()) for v in caches.values()])
    vocab = entry.hf_model.config.text_config.vocab_size
    gen = torch.Generator(device="cuda:0").manual_seed(1107)
    ids = torch.randint(vocab, (plan.flat_size,), device="cuda:0", generator=gen)
    tail, = [g for g in plan.groups if g.kind == "tail"]
    if plan.flat_size != sum(qs) or tail.actual_q != 256:
        raise RuntimeError("unexpected five-tier workload")
    variants = {"original": ids, "tail": ids.clone(), "head": ids.clone()}
    head, = [g for g in plan.groups if g.kind == "head" and g.request_id == tail.request_id]
    for group in (head, tail):
        view = variants[group.kind][group.flat_start:group.flat_end]
        view.add_(1).remainder_(vocab)
    with torch.inference_mode():
        core = PackedGemmaDecoder(entry.hf_model)
        ref = core.project(plan, ids, caches)
        if not ref.isfinite().all():
            raise RuntimeError("nonfinite reference")
        audit = {}
        passed = True
        for name in ("tail", "head"):
            cand = core.project(plan, variants[name], caches)
            if not cand.isfinite().all():
                raise RuntimeError("nonfinite perturbed result")
            for g in plan.groups:
                unchanged = torch.equal(ref[g.flat_start:g.flat_end], cand[g.flat_start:g.flat_end])
                expected = g.request_id != tail.request_id or (name == "tail" and g.kind == "head")
                passed &= unchanged == expected
                audit[f"change_{name}/{g.request_id}/{g.kind}"] = unchanged
            del cand
    return dict(scope="one cold forward per variant; pre-opened synthetic tail, no opening decision",
                gpu=str(torch.cuda.get_device_properties(0).uuid), q=qs, groups=plan.group_qlens,
                actual_q=plan.flat_size, perturbation_bitwise_unchanged=audit, isolation_passed=passed)


def compare_packed(entry, plans, caches, origins, waves, references):
    import torch
    from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder

    def execute(tokens, audit):
        core = PackedGemmaDecoder(entry.hf_model)
        outputs = []
        for tick, plan in enumerate(plans):
            ids = torch.stack([tokens[tick][k][0, p-origins[k]]
                               for k, p in zip(plan.flat_request_ids, plan.flat_positions)])
            result = core.project(plan, ids, caches)
            if result.ndim != 2 or result.shape[0] != plan.flat_size or not result.isfinite().all():
                raise RuntimeError("invalid packed logits")
            outputs.append({g.request_id: result[g.flat_start:g.flat_end] for g in plan.groups})
            if audit is not None:
                audit.append(dict(order=[g.request_id for g in plan.groups], physical_q=plan.flat_size,
                                  groups=list(plan.group_qlens)))
        return outputs

    with torch.inference_mode():
        audit = []
        main = execute(waves, audit)
        # Change only request B in both waves, preserving shape, weights and work.
        other = [{**w, "b": (w["b"] + 317) % entry.hf_model.config.text_config.vocab_size}
                 for w in waves]
        swapped = execute(other, None)
        passed = True
        for i, row in enumerate(audit):
            row["isolated_a_bitwise"] = torch.equal(main[i]["a"], swapped[i]["a"])
            row["changed_b"] = not torch.equal(main[i]["b"], swapped[i]["b"])
            row["serial"] = {}
            for k in origins:
                ref, act = references[i, k], main[i][k]
                delta = (act.float() - ref.float()).abs()
                equal = int((ref.argmax(-1) == act.argmax(-1)).sum())
                row["serial"][k] = dict(rows=len(ref), top1_equal=equal,
                                        mean_abs=delta.mean().item(), max_abs=delta.max().item())
            passed &= row["isolated_a_bitwise"] and row["changed_b"]
    return dict(scope="checkpoint decoder, grouped SGLang Triton attention; not a server",
                gpu=str(torch.cuda.get_device_properties(0).uuid), origins=origins, waves=audit,
                isolation_passed=bool(passed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["packed", "packed-five", "crossover"])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with args.out.open("x") as out:
        report = run(os.environ["CHECKPOINT"], five=args.mode == "packed-five",
                     crossover=args.mode == "crossover")
        json.dump(report, out, allow_nan=False, indent=2)
    return int(not report["isolation_passed"]) if args.mode != "crossover" else 0


if __name__ == "__main__":
    raise SystemExit(main())
