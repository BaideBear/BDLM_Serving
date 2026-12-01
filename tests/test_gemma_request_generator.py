"""Constructor/ownership tests only. No weights, forward, or benchmark."""
from types import SimpleNamespace
import unittest

import torch

try:
    import transformers.models.diffusion_gemma.generation_diffusion_gemma
except ModuleNotFoundError as e:
    if e.name not in ("transformers", "transformers.models.diffusion_gemma",
                      "transformers.models.diffusion_gemma.generation_diffusion_gemma"):
        raise
    raise unittest.SkipTest("requires pinned DiffusionGemma") from e
from experiments.t2t.serving_slots.gemma_fixed_dual import FixedFamilyRequest
from experiments.t2t.serving_slots.gemma_strict_request import StrictRequest
from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler


def check_successor(device):
    device = torch.empty(0, device=device).device
    global_state = torch.cuda.get_rng_state if device.type == "cuda" else torch.get_rng_state
    before = global_state()
    seed = 1729
    private = torch.Generator(device=device).manual_seed(seed)
    oracle = torch.Generator(device=device).manual_seed(seed)
    req = object.__new__(FixedFamilyRequest)
    req.seed, req.ordinal, req.request_rng = seed, 0, private
    req.ids = torch.empty((1, 0), dtype=torch.long, device=device)
    req.sampler = SelectedRowSampler(cap=256, vocab_size=128, device=device, **req._canvas_randomness(0))
    draw = lambda: torch.randint(128, (1, 256), device=device, generator=oracle)
    assert torch.equal(req.sampler.ids, draw())
    torch.rand(7, device=device, generator=private)  # Intervening draw in this request only.
    torch.rand(7, device=device, generator=oracle)
    tail = req._spawn()
    assert tail.ordinal == 1 and tail.sampler.rng is req.sampler.rng is private
    assert torch.equal(tail.sampler.ids, draw())
    assert torch.equal(private.get_state(), oracle.get_state())
    assert torch.equal(global_state(), before)


class RequestGeneratorTest(unittest.TestCase):
    def test_cpu_successor(self):
        check_successor("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_successor(self):
        check_successor("cuda")

    def test_legacy_seed_contract_and_invalid_ownership(self):
        req = SimpleNamespace(seed=(1 << 64)-1, request_rng=None)
        self.assertEqual(StrictRequest._canvas_randomness(req, 1), {"seed": 0})
        g = torch.Generator().manual_seed(7)
        before = g.get_state()
        for opts in ({"generator": g, "seed": 7}, {}, {"generator": object()},
                     {"generator": g, "device": "meta"}):
            with self.assertRaises(ValueError):
                SelectedRowSampler(cap=32, vocab_size=128, **opts)
        self.assertTrue(torch.equal(g.get_state(), before))


if __name__ == "__main__":
    unittest.main()
