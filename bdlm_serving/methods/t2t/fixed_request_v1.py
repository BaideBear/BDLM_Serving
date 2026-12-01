"""Serial, fixed-budget inference with the two frozen Request v1 implementations."""

from contextlib import contextmanager


_OFFERS = {"llada21": (4, 8, 16, 32, 64), "gemma": (32, 64, 128, 256, 512)}
_LLADA_MASK, _LLADA_EOS = 156895, 156892
_GEMMA_EOS = (1, 50, 106)


@contextmanager
def _execution_context(model, seed):
    import torch

    device = model.device
    if device.type != "cuda" or model.training:
        raise ValueError("Fixed Request v1 requires an eval model on one CUDA device")
    with torch.inference_mode(), torch.cuda.device(device), torch.random.fork_rng(devices=[device]):
        # Seed only the CPU and model-device generators, then restore both.
        torch.random.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        yield


def _open(family, model, inputs, q, seed, cap):
    if family == "llada21":
        from experiments.t2t.serving_slots.ordered_p.llada_combined_request import open_combined_request

        return open_combined_request(model, inputs, q, cap, _LLADA_MASK, [_LLADA_EOS])
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import open_combined_request

    return open_combined_request(model, inputs, q=q, seed=seed, cap=cap)


def run_fixed_request(family, model, inputs, *, q, seed, tokenizer, cap=2048):
    """Run one unpadded request to completion; prefill is not generation work.

    LLaDA takes a list of prompt IDs; Gemma takes the processor's device inputs.
    A failed request raises; its partially written KV must not be reused.
    """
    if family not in _OFFERS or type(q) is not int or q not in _OFFERS[family]:
        raise ValueError("Expected a registered fixed offer for 'llada21' or 'gemma'")
    llada = family == "llada21"
    if (type(seed) is not int or type(cap) is not int or cap <= 0 or
            (not llada and (cap > 2048 or cap % 256))):
        raise ValueError("Expected an integer seed and a valid generation cap")
    special = set(tokenizer.all_special_ids)
    if llada:
        special.update((_LLADA_MASK, _LLADA_EOS))
    else:
        special.update(_GEMMA_EOS)
        special.add(model.generation_config.pad_token_id)

    df = dq = ef = eq = 0
    with _execution_context(model, seed):
        req = _open(family, model, inputs, q, seed, cap)
        while True:
            if llada:
                if req.failed:
                    raise RuntimeError("Fixed request did not finish")
                if req.done:
                    break
            elif req.status == "done":
                break
            elif req.status != "ready":
                raise RuntimeError("Fixed request did not finish")
            e = req.step()
            rows = e["rows" if llada else "positions"]
            n = e["q"]
            if e["offer"] != q or not 0 < n <= q or len(rows) != n:
                raise RuntimeError("Inconsistent fixed-offer decoder projection")
            if (e["F"] if llada else e["decoder_F"]) != 1:
                raise RuntimeError("Expected one decoder forward in a successful step")
            if not llada:
                if e["decoder_Q"] != n or e["encoder_F"] not in (0, 1) or e["encoder_Q"] != 256 * e["encoder_F"]:
                    raise RuntimeError("Inconsistent decoder or encoder bill")
                ef += e["encoder_F"]
                eq += e["encoder_Q"]
            df += 1
            dq += n
        ids = list(req.tokens)
    return dict(output_ids=ids, N=sum(t not in special for t in ids), F=df + ef,
                decoder_F=df, decoder_Q=dq, encoder_F=ef, encoder_Q=eq)
