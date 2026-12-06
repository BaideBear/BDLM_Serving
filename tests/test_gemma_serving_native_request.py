"""CPU invocation/config/receipt checks, not a GPU native equivalence claim."""
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
import json
from types import SimpleNamespace

import pytest

native = import_module("experiments.gemma-serving.native_request")
fifo = import_module("experiments.gemma-serving.native_fifo")


class Config:
    def __init__(self):
        self.max_denoising_steps = 48
        self.stability_threshold = 1
        self.confidence_threshold = 0.005
        self.t_min, self.t_max = 0.4, 0.8
        self.pad_token_id = 0
        self.eos_token_id = [1, 106, 50]
        self.cache_implementation = None
        self.sampler_config = SimpleNamespace(entropy_bound=0.1)

    def to_dict(self):
        return {**vars(self), "sampler_config": vars(self.sampler_config).copy()}


class Tensor:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        row, col = key
        if isinstance(row, slice):
            return Tensor([x[col] for x in self.rows[row]])
        return SimpleNamespace(tolist=lambda: self.rows[row][col])


class FakeTorch:
    long = "int64"

    def __init__(self):
        self.state = dict(cpu=17, cuda=19)
        self.random = SimpleNamespace(
            fork_rng=self.fork_rng,
            default_generator=SimpleNamespace(manual_seed=lambda s: self.state.update(cpu=s)))
        self.cuda = SimpleNamespace(device=lambda d: self.inference_mode(),
                                    manual_seed=lambda s: self.state.update(cuda=s),
                                    synchronize=lambda d: None)

    @contextmanager
    def fork_rng(self, devices):
        assert devices == [0]
        before = self.state.copy()
        try:
            yield
        finally:
            self.state = before

    @contextmanager
    def inference_mode(self):
        yield

    def tensor(self, rows, **kwargs):
        assert kwargs == dict(dtype=self.long, device=DEVICE)
        return Tensor([list(row) for row in rows])

    @staticmethod
    def equal(a, b):
        return a.rows == b.rows


DEVICE = SimpleNamespace(type="cuda", index=0)


class Model:
    """Only a test double for native generate's public input/output contract."""
    device = DEVICE
    training = False
    config = SimpleNamespace(canvas_length=256)

    def __init__(self, torch, suffix, decoder_f):
        self.generation_config = Config()
        self.torch = torch
        self.suffix = suffix
        self.decoder_f = decoder_f
        self.calls = []

    def generate(self, **kwargs):
        assert set(kwargs) == {"input_ids", "max_new_tokens"}
        assert self.torch.state == dict(cpu=123, cuda=123)
        self.calls.append(kwargs)
        prompt = kwargs["input_ids"].rows[0]
        nonpad = sum(t != 0 for t in self.suffix)
        return SimpleNamespace(sequences=Tensor([prompt + self.suffix]),
                               tokens_per_forward=SimpleNamespace(item=lambda: nonpad / self.decoder_f))


def observer(events):
    @contextmanager
    def observe(model):
        yield list(events)
    return observe


def generate(suffix, events, *, cap=512, model_type=Model):
    torch = FakeTorch()
    model = model_type(torch, suffix, sum(phase == "decoder" for phase, _ in events))
    request = fifo.NativeRequest("r", (5, 8), 123, cap)
    result = native.generate_native(model, request, torch=torch, special_ids={0, 1, 50, 106},
                                    observer=observer(events))
    return model, torch, result


def test_original_generate_owns_sampler_and_stopping_no_sparse_or_greedy_override():
    config = Config()
    before = deepcopy(config.to_dict())
    suffix = [9, 1] + [0] * 254
    model, torch, result = generate(suffix, [("encoder", 2), ("decoder", 256), ("decoder", 256)])
    assert len(model.calls) == 1
    assert model.calls[0]["max_new_tokens"] == 512
    assert model.generation_config.to_dict() == before
    assert torch.state == dict(cpu=17, cuda=19)
    assert result.output_ids == (9, 1)
    assert result.committed_tokens == 1
    assert result.stop == "eos"
    assert result.decoder_forwards == 2 and result.decoder_q == 512
    assert result.generation_encoder_forwards == 0
    assert result.decoder_m2t is None


def test_canvas_promotion_encoder_billed_separately_and_first_eos_truncates():
    suffix = [7] * 256 + [8, 106] + [0] * 254
    events = [("encoder", 2)] + [("decoder", 256)] * 2 + [
        ("encoder", 256)] + [("decoder", 256)] * 3
    _, _, result = generate(suffix, events)
    assert result.output_ids == tuple([7] * 256 + [8, 106])
    assert result.committed_tokens == 257
    assert result.decoder_forwards == 5
    assert result.decoder_q == 1280
    assert result.generation_encoder_forwards == 1
    assert result.generation_encoder_q == 256
    assert result.prefill_q == 2


def test_native_length_cap_is_retained_as_a_completed_truncation():
    _, _, result = generate([7] * 256, [("encoder", 2), ("decoder", 256)], cap=256)
    assert result.stop == "cap" and result.committed_tokens == 256


@pytest.mark.parametrize("key,value", [
    ("stability_threshold", 0), ("confidence_threshold", 0.5),
    ("max_denoising_steps", 49), ("t_min", 0), ("t_max", 1),
    ("pad_token_id", 2), ("eos_token_id", [1]), ("cache_implementation", "static"),
])
def test_sampler_stop_or_cache_config_change_is_rejected(key, value):
    config = Config()
    setattr(config, key, value)
    with pytest.raises(ValueError):
        native.validate_generation_config(config)


def test_entropy_bound_change_rejected():
    config = Config()
    config.sampler_config.entropy_bound = 0.2
    with pytest.raises(ValueError, match="entropy"):
        native.validate_generation_config(config)


def test_native_sampler_dataclass_is_serializable_in_config_receipt():
    class SamplerConfig:
        entropy_bound = 0.1

        def to_dict(self):
            return dict(entropy_bound=self.entropy_bound)

    config = Config()
    config.sampler_config = SamplerConfig()
    config.to_dict = lambda: dict(
        max_denoising_steps=48, sampler_config=config.sampler_config)
    snapshot = native.validate_generation_config(config)
    assert json.loads(json.dumps(snapshot))["sampler_config"] == {"entropy_bound": 0.1}


def test_wrong_physical_width_or_missing_native_eos_is_not_counted_as_success():
    with pytest.raises(ValueError, match="physical Q"):
        generate([7, 1] + [0] * 254, [("encoder", 2), ("decoder", 32)])
    with pytest.raises(ValueError, match="EOS"):
        generate([7] * 256, [("encoder", 2), ("decoder", 256)], cap=512)


def test_rng_restored_when_native_generation_fails():
    torch = FakeTorch()
    model = Model(torch, [], 1)

    def fail(**kwargs):
        raise RuntimeError("native failure")

    model.generate = fail
    with pytest.raises(RuntimeError, match="native failure"):
        native.generate_native(model, fifo.NativeRequest("r", (8,), 123),
                               torch=torch, special_ids={0}, observer=observer([]))
    assert torch.state == dict(cpu=17, cuda=19)


def test_real_backend_serial_refill_and_no_hidden_concurrent_generate(monkeypatch):
    torch = FakeTorch()
    model = Model(torch, [9, 1] + [0] * 254, 2)
    # Only the runtime qualification and tensor/observer dependencies are mocked.
    # Production has no verify=False flag or alternate sparse generator.
    monkeypatch.setattr(native, "verify_native_runtime",
                        lambda m: dict(backend="cpu_native_contract_test",
                                       sglang_native_dense=False, bs64_qualified=False))
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    upstream = import_module("bdlm_serving.runtime.diffusiongemma")
    monkeypatch.setattr(upstream, "observe",
                        observer([("encoder", 2), ("decoder", 256), ("decoder", 256)]))
    backend = native.NativeHFBackend(model, special_ids={0, 1, 50, 106})
    requests = [fifo.NativeRequest(rid, (5, 8), 123, 256) for rid in ("first", "next", "last")]
    report = fifo.run_fifo(requests, backend)
    assert len(model.calls) == 3
    assert [d["active"] for d in report["dispatches"]] == [("first",), ("next",), ("last",)]
    assert report["decoder_forwards"] == 6
    assert report["decoder_occupancy_histogram"] == {1: 6}
    assert report["decoder_m2t"] is None
    assert not report["backend"]["sglang_native_dense"]
    assert not report["backend"]["bs64_qualified"]
    with pytest.raises(ValueError, match="at most 1"):
        fifo.run_fifo(requests, backend, max_active=64)
    assert len(model.calls) == 3


def test_pin_rejects_wrong_version_before_any_cuda_access(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "transformers",
                        SimpleNamespace(__version__="wrong", DiffusionGemmaForBlockDiffusion=Model))
    with pytest.raises(RuntimeError, match="transformers"):
        native.verify_native_runtime(Model(FakeTorch(), [], 1))


def test_pin_rejects_local_generate_substitution_before_any_cuda_access(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "transformers", SimpleNamespace(
        __version__=native.TRANSFORMERS_VERSION, DiffusionGemmaForBlockDiffusion=Model))
    model = Model(FakeTorch(), [], 1)
    model.generate = lambda **kw: None
    with pytest.raises(RuntimeError, match="replaced"):
        native.verify_native_runtime(model)


def test_pin_rejects_unreviewed_source_before_any_cuda_access(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "transformers", SimpleNamespace(
        __version__=native.TRANSFORMERS_VERSION, DiffusionGemmaForBlockDiffusion=Model))
    with pytest.raises(RuntimeError, match="source differs"):
        native.verify_native_runtime(Model(FakeTorch(), [], 1))


def test_native_request_mutating_stop_config_is_rejected():
    class MutatingModel(Model):
        def generate(self, **kwargs):
            result = super().generate(**kwargs)
            self.generation_config.stability_threshold = 0
            return result

    with pytest.raises(RuntimeError, match="mutated"):
        generate([7, 1] + [0] * 254, [("encoder", 2), ("decoder", 256)],
                 model_type=MutatingModel)


def test_second_backend_cannot_interleave_global_sampler_rng():
    torch = FakeTorch()
    model = Model(torch, [], 1)
    with native._GENERATE_LOCK:
        with pytest.raises(RuntimeError, match="another native"):
            native.generate_native(model, fifo.NativeRequest("r", (8,), 123),
                                   torch=torch, special_ids={0}, observer=observer([]))
    assert not model.calls
    assert torch.state == dict(cpu=17, cuda=19)
