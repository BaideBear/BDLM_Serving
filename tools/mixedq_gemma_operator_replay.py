"""Replay original Optimus and SRT Triton on a real Gemma first decoder call.

This diagnostic packs already-visible KV into pages; its adapter is not timed.
All arms start from one encoder cache and the same initial canvas. Only the
reference arm supplies layer inputs to the isolated-operator comparisons.
"""
import argparse
import copy
import json
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import median

BACKENDS = ("optimus_native_ragged_paged", "sglang_triton")


@contextmanager
def observe_stop(trace):
    """Observe pinned native decisions in a single-threaded diagnostic process."""
    import torch
    from unittest.mock import patch
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
        StableAndConfidentStoppingCriteria as Stop,
    )

    original = Stop.__call__

    def observe(criterion, canvas, logits, **kw):
        history = criterion.argmax_canvas_history
        changed = None if history is None else (canvas != history[-1]).nonzero()[:, 1].tolist()
        stable = criterion.stability_threshold == 0 or (
            history is not None and bool((canvas[None] == history).all().item()))
        decision = original(criterion, canvas, logits, **kw)
        entropy = torch.distributions.Categorical(logits=logits).entropy().mean(-1).item()
        stop = decision.item()
        if stop != (stable and entropy < criterion.confidence_threshold):
            raise RuntimeError("Observed terms do not reconstruct the actual native stop decision")
        trace.append(dict(stable=stable, mean_entropy=entropy, stop=stop,
                          stability_threshold=criterion.stability_threshold,
                          entropy_threshold=criterion.confidence_threshold,
                          changed_vs_previous=changed))
        return decision

    with patch.object(Stop, "__call__", observe):
        yield


@contextmanager
def intercept(model, callback, *, keep_encoder=False):
    from experiments.t2t.serving_slots.gemma_wave_kv import _attention_functions

    registry = _attention_functions()
    original = registry["sdpa"]
    decoder = {id(layer.self_attn) for layer in model.model.decoder.layers}
    encoder = {id(module) for module in model.model.encoder.modules()} if keep_encoder else set()

    def dispatch(module, q, k, v, mask, **kw):
        if id(module) in encoder:
            return original(module, q, k, v, mask, **kw)
        if id(module) not in decoder:
            raise RuntimeError("Test hook reached a non-decoder layer")
        return callback(original, module, q, k, v, mask, **kw)

    registry["sdpa"] = dispatch
    try:
        yield
    finally:
        registry["sdpa"] = original


@contextmanager
def generate_decoder(model, backend, visits):
    """Diagnostic only: pack an identical visible KV set for all rows, or reject."""
    import torch

    def replace(original, module, q, k, v, mask, **kw):
        if mask is not None:
            if (mask.ndim != 4 or mask.shape[:2] != (1, 1)
                    or mask.shape[-2] not in (1, q.shape[2]) or mask.shape[-1] != k.shape[2]):
                raise ValueError(f"Cannot represent native mask {tuple(mask.shape)}")
            if mask.dtype != torch.bool:
                if not mask.is_floating_point() or not (
                    (mask == 0) | (mask == float("-inf")) | (mask == torch.finfo(mask.dtype).min)
                ).all().item():
                    raise ValueError("Not a binary visibility mask")
                mask = mask == 0
            visible = mask[0, 0, 0]
            if not torch.equal(mask, visible.expand_as(mask)) or not visible.any().item():
                raise ValueError("Query-dependent or empty visibility not supported in this probe")
            if not visible.all().item():
                k, v = k[:, :, visible], v[:, :, visible]
        output = replay_op(backend, q, k, v, None, kw)()
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Decoder attention produced nonfinite output")
        visits.append(module.layer_idx)
        return output[None], None

    with intercept(model, replace, keep_encoder=True):
        yield


def replay_op(backend, q, k, v, mask, kw):
    import torch
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    if (q.shape[0] != 1 or kw["scaling"] != 1.0 or kw.get("dropout")
            or kw["is_causal"] or (mask is not None and
            (mask.dtype != torch.bool or not bool(mask.all())))):
        raise ValueError("First-canvas diagnostic requires all-visible KV, noncausal, scale=1")
    query = q[0].transpose(0, 1).contiguous()
    n = k.shape[2]
    # Physical page size 32 is an Optimus storage format, not Gemma's canvas size.
    def page(t):
        x = t[0].transpose(0, 1)
        buf = x.new_full((((n + 31) // 32) * 32, *x.shape[1:]),
                         float(os.environ.get("MIXEDQ_UNUSED_KV", "9")))
        buf[:n].copy_(x)
        return buf

    keys, vals = page(k), page(v)
    grouped = GroupedAttention([len(query)], [tuple(range(n))], query.device)
    op = grouped.prepare(backend, q.shape[1], k.shape[1], q.shape[-1], q.dtype, scale=1.0)
    return lambda: op(query, keys, vals)


def time_op(op):
    import torch
    for _ in range(7):
        op()
    events = []
    for _ in range(21):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        op()
        b.record()
        events.append((a, b))
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) * 1000 for a, b in events)


def run(out):
    import torch
    from bdlm_serving.runtime import mixedq_gemma_reference as ref
    from bdlm_serving.runtime.mixedq_optimus import audit_optimus_source
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
    from tools.mixedq_optimus_error import metrics

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("Requires one guard-selected H800")
    torch.backends.cuda.matmul.allow_tf32 = False
    ckpt = Path(os.environ["CHECKPOINT"])
    audit = audit_optimus_source(Path(os.environ["OPTIMUS_ROOT"]))
    if not audit.native_ready:
        raise RuntimeError(audit.blockers)
    loaded = ref.load_frozen_model(ckpt)
    model = loaded["model"]
    data = ref.tokenize_prompt(loaded["processor"], ref.DEFAULT_PROMPT)
    cache, origin = ref.encode_prompt(model, data)
    seed = ref.DEFAULT_SEED
    report = dict(scope="first cold single-canvas decoder; no EOS or quality test",
                  unused_page_fill=os.environ.get("MIXEDQ_UNUSED_KV", "9"),
                  gpu=loaded["meta"], seed=seed, prompt_length=origin,
                  config_sha256=ref.preflight(ckpt)["config_sha256"],
                  optimus=audit.as_dict(), cases={})
    for qsize in (32, 64, 128, 256):
        rows = tuple(range(qsize))
        sampler = SelectedRowSampler(cap=256, seed=seed, device="cuda:0",
                                     vocab_size=model.config.text_config.vocab_size)
        native = ref.dense_forward(model, cache, sampler.ids, explicit_mask=False)["logits"][0, :qsize]
        lane = ref._load_canvas_projector()
        def forward():
            block = lane(model, cache, origin=origin)
            with block:
                return block.project(sampler.ids, rows, qsize)
        case = report["cases"][qsize] = dict(operators={}, decoder={})
        def observe(original, module, q, k, v, mask, **kw):
            result = original(module, q, k, v, mask, **kw)
            if module.layer_idx in (0, 5):
                # The first sliding and full layer receive real, native-path Q/K/V.
                assert mask is None or bool(mask.all())
                repeats = q.shape[1] // k.shape[1]
                qh = q[0].float()
                kh = k[0].float().repeat_interleave(repeats, 0)
                vh = v[0].float().repeat_interleave(repeats, 0)
                oracle = ((qh @ kh.transpose(-1, -2)) * kw["scaling"]).softmax(-1) @ vh
                oracle = oracle.transpose(0, 1)
                group = case["operators"][module.layer_idx] = dict(
                    q=q.shape[2], kv=k.shape[2], dim=q.shape[-1], kv_heads=k.shape[1],
                    native_vs_fp32=metrics(result[0][0], oracle), backends={})
                for backend in BACKENDS:
                    try:
                        op = replay_op(backend, q, k, v, mask, kw)
                        output = op()
                        group["backends"][backend] = dict(vs_same_input_hf=metrics(output, result[0][0]),
                            vs_fp32_diagnostic=metrics(output, oracle), median_us=time_op(op))
                    except Exception as exc:
                        group["backends"][backend] = dict(error=f"{type(exc).__name__}: {exc}"[:1000])
            return result

        with intercept(model, observe):
            logits = forward()
        def decisions(scores):
            # Share read-only initial state, never share writable tensors or RNG.
            s = copy.copy(sampler)
            s.ids, s.accepted, s.sc = sampler.ids.clone(), sampler.accepted.clone(), {}
            s.rng = torch.Generator(device="cuda:0")
            s.rng.set_state(sampler.rng.get_state())
            s.consume(rows, scores)
            return s.accepted[0, :qsize], s.ids[0, :qsize]
        mask_ref, ids_ref = decisions(logits)
        case["ref_admitted"] = int(mask_ref.sum())
        for backend in BACKENDS:
            try:
                visits = []
                def replace(original, module, q, k, v, mask, **kw):
                    visits.append(module.layer_idx)
                    return replay_op(backend, q, k, v, mask, kw)()[None], None
                with intercept(model, replace):
                    candidate = forward()
                if sorted(visits) != list(range(len(model.model.decoder.layers))):
                    raise RuntimeError(f"Missing layer(s): {visits}")
                if not torch.isfinite(candidate).all():
                    raise RuntimeError("non-finite logits")
                mask, ids = decisions(candidate)
                z, r = candidate[0].float(), logits[0].float()
                case["decoder"][backend] = dict(
                    max_row_rel_l2=float((torch.linalg.vector_norm(z-r, dim=1)
                                         / torch.linalg.vector_norm(r, dim=1)).max()),
                    top1_changed=int((z.argmax(-1) != r.argmax(-1)).sum()),
                    hf_native_full_top1_changed=int((z.argmax(-1) != native.argmax(-1)).sum()),
                    hf_native_full_max_row_rel_l2=float((torch.linalg.vector_norm(z-native, dim=1)
                                                   / torch.linalg.vector_norm(native, dim=1)).max()),
                    hf_native_full_same_visible_set=(qsize == 256),
                    admitted=int(mask.sum()), admitted_set_diff=int((mask ^ mask_ref).sum()),
                    accepted_token_diff=int(((mask ^ mask_ref) | (mask & mask_ref & (ids != ids_ref))).sum()),
                    layers=len(visits))
            except Exception as exc:
                case["decoder"][backend] = dict(error=f"{type(exc).__name__}: {exc}"[:1200])
        print(qsize, case["decoder"], flush=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["gemma"])
    ap.add_argument("--out", type=Path, required=True)
    with torch.inference_mode():
        run(ap.parse_args().out)
