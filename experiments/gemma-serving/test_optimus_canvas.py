from importlib import import_module

import torch

GemmaCanvas = import_module("experiments.gemma-serving.optimus_canvas").GemmaCanvas


def test_reference_stream_and_request_isolation():
    import pytest

    opts = dict(vocab_size=311, block_size=256, output_cap=512, device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(97)
        initial = torch.cat([torch.randint(311, (1, 256)) for _ in range(2)], dim=1)[0]
        noise = torch.randint(311, (3,))
        tail = torch.randint(311, (1, 256))[0]
    state = torch.get_rng_state().clone()
    a, b = (GemmaCanvas(seed=s, **opts) for s in (97, 98))
    pos = torch.tensor([259, 1, 245])
    p = torch.tensor([3, 2, 1])
    ok = torch.tensor([False, True, False])
    assert torch.equal(a.inputs(torch.arange(512)), initial)
    b.settle_evaluated_masks(pos, p, ~ok)
    a.settle_evaluated_masks(pos, p, ok)
    expected = initial.clone()
    expected[pos] = torch.where(ok, p, noise)
    a.cover_native_window(515)
    assert torch.equal(a.inputs(torch.arange(515)), torch.cat([expected, tail[:3]]))
    assert torch.equal(torch.get_rng_state(), state)
    with pytest.raises(ValueError):
        a.settle_evaluated_masks(pos, p, ok[:1])


def qualify_checkpoint(checkpoint):
    import json
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
        EntropyBoundSampler, EntropyBoundSamplerConfig)
    cfg = json.loads((checkpoint / "config.json").read_bytes())
    gen = json.loads((checkpoint / "generation_config.json").read_bytes())
    sampler = EntropyBoundSampler(
        EntropyBoundSamplerConfig(entropy_bound=gen["sampler_config"]["entropy_bound"]),
        cfg["canvas_length"], cfg["text_config"]["vocab_size"], gen["max_denoising_steps"])
    b = sampler.canvas_length
    p = torch.tensor([9, b-9, b+44, 2*b-12])
    take = torch.tensor([False, True, True, False])
    proposals = torch.tensor([4, 3, 2, 1])
    for seed in (21, 1001, 20261206):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            expected = torch.cat([sampler.initialize_canvas(1, torch.device("cpu"))
                                  for _ in range(2)], dim=1)[0]
            actual = GemmaCanvas(seed=seed, vocab_size=sampler.vocab_size, block_size=b,
                                 output_cap=2*b, device="cpu")
            assert torch.equal(expected, actual.inputs(torch.arange(2*b)))
            expected[p] = torch.where(take, proposals, torch.randint(sampler.vocab_size, proposals.shape))
            actual.settle_evaluated_masks(p, proposals, take)
            assert torch.equal(expected, actual.inputs(torch.arange(2*b)))
    print("Three seeds matched at all 512 positions before and after update; CPU only.")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    qualify_checkpoint(p.parse_args().checkpoint)
