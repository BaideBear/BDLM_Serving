"""CPU tensor/model regressions; never load checkpoint weights or initialize CUDA."""
import copy
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
import torch.nn.functional as F

sampler = import_module("experiments.sdar-serving.atlas_sampler")
backend = import_module("experiments.sdar-serving.atlas_sampler_backend")


class ToyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = [nn.Linear(8, 8, bias=False) for _ in range(4)]

    def forward(self, x, cache, index, mask, store):
        q = self.q_proj(x)[:, None]
        k, v = self.k_proj(x)[:, None], self.v_proj(x)[:, None]
        if store:
            k, v = cache.update(k, v, index)
        elif len(cache) > index:
            old_k, old_v = cache[index]
            k, v = torch.cat((old_k, k), -2), torch.cat((old_v, v), -2)
        if not bool(k.isfinite().all() and v.isfinite().all()):
            raise RuntimeError("masked stale NaN reached attention")
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.bool())
        return self.o_proj(out[:, 0])


class ToySDAR(nn.Module):
    """Exercises the real native store_kv/cache path, not a protocol-only fake."""
    def __init__(self, confident=True):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            self.embedding = nn.Embedding(40, 8)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for _ in range(2):
                layer = nn.Module()
                layer.self_attn = ToyAttention()
                self.model.layers.append(layer)
            self.lm_head = nn.Linear(8, 40)
            if confident:
                self.lm_head.bias.data[3] = 20
            self.lm_head.bias.data[38:] = -20  # avoid toy EOS/MASK draws during parity
        self.forward_calls = []
        self.eval()

    @property
    def device(self):
        return self.embedding.weight.device

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, *, attention_mask, position_ids, past_key_values,
                use_cache, store_kv, cache_position=None, return_dict=True):
        assert use_cache and input_ids.device.type == "cpu"
        assert position_ids.shape == input_ids.shape
        if cache_position is not None:
            assert torch.equal(cache_position, position_ids[0])
        self.forward_calls.append(dict(Q=input_ids.shape[1], rows=position_ids[0].tolist()))
        frequencies = torch.arange(1, 9, dtype=torch.float32) * .03
        x = self.embedding(input_ids) + .1 * torch.sin(position_ids[..., None] * frequencies)
        for index, layer in enumerate(self.model.layers):
            x = x + layer.self_attn(x, past_key_values, index, attention_mask, store_kv)
        logits = self.lm_head(x)
        self.last_logits = logits.detach().clone()
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


@pytest.fixture(autouse=True)
def cpu_only():
    # Catch any attempted CUDA initialization, including transitive helpers.
    with patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("GPU forbidden")):
        yield


@pytest.fixture
def case():
    return make_request()


def make_request(prompt=None, cap=96, seed=123, model=None):
    prompt = list(range(1, 33)) if prompt is None else list(prompt)
    # MASK=39, EOS=38 are separate from every default prompt token.
    model = ToySDAR() if model is None else model
    capacity = (len(prompt) + cap + 31) // 32 * 32
    be = backend.SdarBackend(model, capacity, seed, strict_checkpoint=False)
    return sampler.AtlasRequest(be, prompt, cap=cap, mask_id=39, eos_ids=[38],
                                special_ids=[0, 38, 39])


def fixed_sample(case, token, confidence):
    def sample(logits):
        shape = logits.shape[:2]
        return (torch.full(shape, token, dtype=torch.long),
                torch.full(shape, confidence, dtype=torch.float32))
    # Forking intentionally retains the class's real sample method. For tests
    # requiring injected samples, exercise one case directly.
    case.backend.sample = sample


def test_native_matches_existing_sdar_serial_executor():
    from bdlm_serving.runtime.serial import SerialKernel
    for prompt, confident in (([1, 2, 3], True), (list(range(1, 36)), False)):
        model = ToySDAR(confident=confident)
        case = make_request(prompt, cap=7, model=model)
        native_model = copy.deepcopy(model)
        reference_sampler = backend.SdarBackend(
            native_model, case.physical_end, 123, strict_checkpoint=False)
        engine = SerialKernel(native_model, "sdar", SimpleNamespace(
            sample_with_temperature_topk_topp=lambda logits, **kw: reference_sampler.sample(logits)))
        state = engine.create(
            torch.tensor([prompt]), dict(threshold=.9, temperature=.6, top_k=20, top_p=.95),
            7, 123, 39, [38], cached=True)
        engine.run(state)
        emitted = []
        result = sampler.collect(case, "native", 123, emitted.append)
        assert result["output_ids"] == engine.output(state)[0].tolist()
        native_events = [e for e in state.events if e["phase"] != "prefill"]
        assert result["F"] == len(native_events)
        assert result["Q"] == sum(e["q_tokens"] for e in native_events)
        assert emitted[0]["kind"] == "bootstrap_mother"
        assert not emitted[0]["scan"]


def test_multiblock_position_sensitive_logits_and_committed_kv_match_serial():
    from bdlm_serving.runtime.serial import SerialKernel
    prompt = list(range(1, 36))
    model = ToySDAR(confident=False)
    reference_model = copy.deepcopy(model)
    case = make_request(prompt=prompt, cap=40, model=model)
    reference_sampler = backend.SdarBackend(reference_model, case.physical_end, 123,
                                            strict_checkpoint=False)
    engine = SerialKernel(reference_model, "sdar", SimpleNamespace(
        sample_with_temperature_topk_topp=lambda logits, **kw: reference_sampler.sample(logits)))
    state = engine.create(torch.tensor([prompt]), dict(
        threshold=.9, temperature=.6, top_k=20, top_p=.95), 40, 123, 39, [38], cached=True)
    engine.step(state)  # aligned prompt prefill
    seen_heads = set()
    while not case.done:
        seen_heads.add(case.head)
        event = case.step(32)
        engine.step(state)
        assert case.ids == state.x[0].tolist()
        torch.testing.assert_close(model.last_logits, reference_model.last_logits, rtol=1e-6, atol=1e-6)
        prefix = state.cache.get_seq_length()
        for (k, v), (rk, rv) in zip(case.backend.bank.buffers, state.cache.to_legacy_cache()):
            torch.testing.assert_close(k[..., :prefix, :], rk, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(v[..., :prefix, :], rv, rtol=1e-6, atol=1e-6)
        assert event["rows"] == list(range(event["head_before"], event["head_before"] + 32))
    assert seen_heads == {32, 64}
    assert case.tokens == engine.output(state)[0].tolist()


def test_noncontiguous_absolute_rows_match_compacted_checkpoint_reference():
    from transformers.cache_utils import DynamicCache
    model = ToySDAR(confident=False)
    reference_model = copy.deepcopy(model)
    case = make_request(model=model)
    cache = DynamicCache()
    prefix = torch.tensor([case.ids[:32]])
    reference_model(prefix, attention_mask=torch.ones(1, 1, 32, 32, dtype=torch.bool),
                    position_ids=torch.arange(32)[None], cache_position=torch.arange(32),
                    use_cache=True, store_kv=True, past_key_values=cache)
    rows = (32, 40, 61, 63)
    logits, event = case._project(rows, "cpu_sparse_reference")
    reference = reference_model(
        torch.tensor([[case.ids[r] for r in rows]]),
        attention_mask=torch.ones(1, 1, 4, 36, dtype=torch.bool),
        position_ids=torch.tensor([rows]), cache_position=torch.tensor(rows),
        use_cache=True, store_kv=True, past_key_values=cache)
    torch.testing.assert_close(logits, reference.logits, rtol=1e-5, atol=1e-6)
    assert event["rows"] == list(rows) and event["Q"] == 4
    for (k, v), (rk, rv) in zip(case.backend.bank.buffers, cache.to_legacy_cache()):
        torch.testing.assert_close(k[..., list(rows), :], rk[..., -4:, :], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(v[..., list(rows), :], rv[..., -4:, :], rtol=1e-5, atol=1e-6)


def test_q64_tail_logits_and_promotion_match_committed_dense_reference():
    from transformers.cache_utils import DynamicCache
    model = ToySDAR()
    reference_model = copy.deepcopy(model)
    case = make_request(model=model)
    case.step(32)  # accepts head, leaves dirty final-token KV to validate
    assert 64 in case.menu()
    before = list(case.ids)
    cache = DynamicCache()
    reference_model(
        torch.tensor([before[:64]]),
        attention_mask=(torch.arange(64)[:, None] // 32 >= torch.arange(64)[None] // 32)[None, None],
        position_ids=torch.arange(64)[None], cache_position=torch.arange(64),
        past_key_values=cache, use_cache=True, store_kv=True)
    tail = reference_model(
        torch.tensor([before[64:96]]), attention_mask=torch.ones(1, 1, 32, 96, dtype=torch.bool),
        position_ids=torch.arange(64, 96)[None], cache_position=torch.arange(64, 96),
        past_key_values=cache, use_cache=True, store_kv=False).logits
    event = case.step(64)
    assert event["Q"] == 64 and event["retired"] == [32] and case.head == 64
    torch.testing.assert_close(model.last_logits[:, 32:], tail, rtol=1e-5, atol=1e-6)
    for (k, v), (rk, rv) in zip(case.backend.bank.buffers, cache.to_legacy_cache()):
        torch.testing.assert_close(k[..., :64, :], rk, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(v[..., :64, :], rv, rtol=1e-5, atol=1e-6)
    assert case.gate is None and 64 not in case.menu()


def test_forks_reuse_prefill_and_do_not_share_tokens_kv_rng(case):
    case.step(32)
    before = case.snapshot()
    buffers = [(k.clone(), v.clone()) for k, v in case.backend.bank.buffers]
    for q in sampler.MENU:
        branch = case.fork()
        assert branch.backend.model is case.backend.model
        for (k, v), (bk, bv) in zip(case.backend.bank.buffers, branch.backend.bank.buffers):
            assert k.data_ptr() != bk.data_ptr() and v.data_ptr() != bv.data_ptr()
        branch.step(q)
    assert case.snapshot() == before
    for (k, v), (old_k, old_v) in zip(case.backend.bank.buffers, buffers):
        torch.testing.assert_close(k, old_k, rtol=0, atol=0)
        torch.testing.assert_close(v, old_v, rtol=0, atol=0)
    assert sum(c["rows"] == list(range(32)) for c in case.backend.model.forward_calls) == 1


def test_scan_real_physical_shapes_and_rng_are_isolated(case):
    case.step(32)
    before = case.snapshot()
    arms = sampler.scan(case)
    assert case.snapshot() == before
    assert [arm["offer"] for arm in arms] == [4, 8, 16, 32, 64]
    for arm in arms:
        assert arm["F"] == 1
        assert arm["Q"] == len(arm["rows"]) <= arm["offer"]
        assert arm["layer_query_rows"] == [arm["Q"]] * 2
        assert arm["layer_kv_writes"] == [arm["Q"]] * 2
        assert arm["lm_head_rows"] == arm["Q"]
    joint = arms[-1]
    assert joint["Q"] == 64
    assert len({r // 32 for r in joint["rows"]}) == 2


def test_no_illegal_q64_or_unknown_budget_is_executed(case):
    calls = len(case.backend.model.forward_calls)
    for q in (64, 0, 3, 128):
        with pytest.raises(sampler.UnsupportedSdarAtlas):
            case.step(q)
    assert len(case.backend.model.forward_calls) == calls
    no_room = make_request(prompt=[1, 2], cap=8)
    no_room.step(32)
    assert 64 not in no_room.menu()


def test_conditional_64_resident_gate_and_promotion(case):
    fixed_sample(case, 3, .9)  # gate >= .9, acceptance > .9 -> fallback only
    first = case.step(32)
    assert first["M2T"] == 1 and case.gate["fired"]
    assert 64 in case.menu()
    joint = case.step(64)
    assert joint["M2T"] == 2  # one fallback in each real active block
    assert case.head + 32 in case.opened
    case.gate = None
    assert 64 in case.menu(), "already resident successor remains legal"
    case.ids[case.head] = 38
    assert 64 not in case.menu(), "head EOS blocks even a resident successor"


def test_actual_m2t_is_not_accept_attempt_or_delivery(case):
    fixed_sample(case, 39, .999)
    event = case.step(32)
    assert event["accept_attempt_rows"]
    assert event["M2T"] == event["M2T_in_cap"] == event["dN"] == 0
    assert not event["updates"]


def test_eos_prompt_is_immutable_and_completion_requires_validation():
    case = make_request(prompt=[38, 1], cap=7)
    fixed_sample(case, 38, .999)
    first = case.step(32)
    assert case.ids[:2] == [38, 1]
    assert first["M2T"] == 30 and first["M2T_in_cap"] == 7
    assert first["padding_M2T"] == 23
    assert first["dN"] == 0 and not case.done
    second = case.step(32)
    assert second["phase"] == "validation"
    assert second["M2T"] == second["T2T"] == 0
    assert second["delivered_ids"] == [38]
    assert second["dN"] == 0 and case.done


def test_validation_does_not_sample_or_edit_or_consume_rng(case):
    case.step(32)
    original_ids = list(case.ids)
    rng = case.backend.generator.get_state().clone()
    with patch.object(case.backend, "sample", side_effect=AssertionError("validation sampled")):
        event = case.step(4)
    assert event["Q"] == 4 and event["F"] == 1
    assert event["M2T"] == 0 and not event["sampled_rows"]
    assert case.ids == original_ids
    assert torch.equal(rng, case.backend.generator.get_state())


def test_partial_prompt_cold_rows_are_not_labelled_token_validation():
    case = make_request(prompt=list(range(1, 21)), cap=7)
    event = case.step(4)
    assert event["phase"] == "context_initialization"
    assert event["cold_rows"] == [0, 1, 2, 3]
    assert not event["validation_rows"] and not event["sampled_rows"]
    assert event["M2T"] == event["dN"] == 0


def test_sparse_masked_dirty_nan_never_reaches_attention(case):
    case.step(32)
    branch = case.fork()
    selected = branch._plan(4)
    stale = sorted(branch.dirty - set(selected))
    assert stale
    for k, v in branch.backend.bank.buffers:
        k[..., stale, :] = float("nan")
        v[..., stale, :] = float("nan")
    event = branch.step(4)
    assert all(r >= event["visible_kv"] or r in event["masked_kv"] for r in stale)
    assert event["M2T"] == 0
    # Also force internal holes, rather than just right-edge truncation.
    branch = case.fork()
    for k, v in branch.backend.bank.buffers:
        k[..., stale, :] = float("nan")
        v[..., stale, :] = float("nan")
    logits, event = branch._project((32, 63), "cpu_hole_visibility")
    assert bool(logits.isfinite().all())
    assert set(range(36, 63)) <= set(event["masked_kv"])


def test_shadow_gate_is_real_separate_forward_and_cannot_change_mother(case):
    before = case.snapshot()
    bank = [(k.clone(), v.clone()) for k, v in case.backend.bank.buffers]
    calls = len(case.backend.model.forward_calls)
    gate = case.shadow_gate()
    assert gate["F"] == 1 and gate["Q"] == 32 and gate["complete"]
    assert len(case.backend.model.forward_calls) == calls + 1
    assert case.snapshot() == before
    for (k, v), (before_k, before_v) in zip(case.backend.bank.buffers, bank):
        assert torch.equal(k, before_k) and torch.equal(v, before_v)


def test_three_explicit_paths_and_full_accounting():
    for path in sampler.PATHS:
        case = make_request(cap=96)
        emitted = []
        result = sampler.collect(case, path, 123, emitted.append, flow2_variant="active")
        assert result["status"] == "complete"
        assert result["M2T"] == result["M2T_in_cap"] + result["padding_M2T"]
        assert result["F"] == sum(e["mother"]["F"] for e in emitted)
        assert result["TPF"] == result["M2T"] / result["F"]
        assert result["Q"] == sum(e["mother"]["Q"] for e in emitted)
        assert result["gate_observation_F"] == sum(e["gate_observation"]["F"] for e in emitted)
        assert result["probe_F"] == sum(sum(a["F"] for a in e["scan"]) for e in emitted)
        assert all(e["mother"]["T2T"] == 0 for e in emitted)
        if path != "flow2":
            assert all(e["mother"]["offer"] in sampler.MENU for e in emitted)
        else:
            assert all(e["variant"] == "active_w2" for e in emitted)
            assert result["path"] == "active_w2"
            assert all(e["path"] == "active_w2" and e["requested_path"] == "flow2" for e in emitted)
        assert all(64 not in e["state"]["menu"] or e["state"]["gate"]
                   or e["state"]["head"] + 32 in e["state"]["opened"] for e in emitted)


def test_stock_w2_and_real_cpu_checkpoint_are_explicitly_unsupported(case):
    calls = len(case.backend.model.forward_calls)
    with pytest.raises(sampler.UnsupportedSdarAtlas, match="stock FlowBlock W2"):
        sampler.collect(case, "flow2", 123, lambda _: None)
    assert len(case.backend.model.forward_calls) == calls
    with pytest.raises(ValueError, match="source"):
        backend.SdarBackend(ToySDAR(), 64, 123)  # no synthetic bypass in production CLI


def test_checkpoint_filtering_and_generator_match_existing_executor(case):
    from bdlm_serving.runtime.sampling import top_k_logits, top_p_logits
    logits = torch.linspace(-2., 2., 40).repeat(1, 6, 1)
    global_rng = torch.get_rng_state().clone()
    state = case.backend.generator.get_state().clone()
    token, confidence = case.backend.sample(logits)
    probability = top_p_logits(top_k_logits(logits.reshape(-1, 40) / .6, 20), .95).softmax(-1)
    generator = torch.Generator().set_state(state)
    expected = torch.multinomial(probability, 1, generator=generator)
    assert torch.equal(token, expected.reshape(1, 6))
    torch.testing.assert_close(confidence, probability.gather(-1, expected).reshape(1, 6))
    assert not torch.allclose(confidence, logits.softmax(-1).gather(-1, token[..., None])[..., 0])
    assert torch.equal(global_rng, torch.get_rng_state())


def test_malformed_sampler_and_progress_bound_are_rejected(case):
    case.backend.sample = lambda logits: (torch.full(logits.shape[:2], 1000, dtype=torch.long),
                                              torch.ones(logits.shape[:2]))
    with pytest.raises(RuntimeError, match="invalid SDAR sampler"):
        case.step(4)
    case.stall = 258
    with pytest.raises(RuntimeError, match="progress bound"):
        case.step(32)


def test_frozen_180_inputs_are_reused_and_token_drift_is_rejected():
    atlas = import_module("experiments.sdar-serving.atlas_inputs")
    tasks = [dict(index=i, ids=[i + 1], prompt=f"task-{i}", seed=17000 + i,
                  task_id=f"frozen-{i}", dataset="synthetic") for i in range(180)]
    expected = sampler.digest([t["ids"] for t in tasks])
    frozen = dict(entries=[dict(input_sha256=sampler.digest(t["ids"])) for t in tasks])
    def load(path, cohort):
        return {t["index"]: t for t in tasks[:90] if cohort == "frozen90"} if cohort == "frozen90" else {
            t["index"]: t for t in tasks[90:]}
    with patch.object(atlas, "qualify", return_value=frozen) as qualify, \
            patch.object(atlas, "ORDERED_IDS_SHA", expected), \
            patch.object(atlas, "chat_ids", side_effect=lambda tok, t: t["ids"]), \
            patch("transformers.AutoTokenizer.from_pretrained", return_value=object()), \
            patch("bdlm_serving.evaluation.response_extension.load_tasks", side_effect=load):
        _, rows, report = sampler.frozen_inputs("/original", "/extension", "/checkpoint")
        qualify.assert_called_once_with(Path("/original"), Path("/extension"), Path("/checkpoint"))
        assert len(rows) == 180 and report is frozen
        assert [r["seed"] for r in rows] == list(range(17000, 17180))
        tasks[179]["ids"] = [999]
        with pytest.raises(ValueError, match="frozen atlas inputs changed"):
            sampler.frozen_inputs("/original", "/extension", "/checkpoint")


def test_cli_requires_gpu_opt_in_and_does_not_load_weights():
    args = ["--original", "/not-read", "--extension", "/not-read",
            "--checkpoint", "/not-read", "--mode", "run"]
    with patch.object(sampler, "_here_module", side_effect=AssertionError("must validate before import")):
        with pytest.raises(SystemExit):
            sampler.main(args)
        with pytest.raises(sampler.UnsupportedSdarAtlas, match="stock flow2"):
            sampler.main(args + ["--allow-gpu", "--output", "/not-written"])


def test_check_cli_is_weight_free_and_reports_stock_boundary(capsys):
    with patch.object(backend, "checkpoint_protocol", return_value=dict(mask_id=39, eos_ids=[38])), \
            patch.object(sampler, "frozen_inputs", return_value=(
                object(), [], dict(planned_trajectories=540))), \
            patch("transformers.AutoModelForCausalLM.from_pretrained") as load:
        assert sampler.main(["--original", "/not-read", "--extension", "/not-read",
                             "--checkpoint", "/not-read"]) == 0
        load.assert_not_called()
    report = json.loads(capsys.readouterr().out)
    assert not report["gpu_executed"] and not report["stock_w2_supported"]
    assert not report["frozen_three_path_ready"] and not report["numerical_gpu_qualification"]


def test_mocked_cli_subset_has_explicit_target_and_is_not_full_atlas(tmp_path):
    model = ToySDAR()
    class MockLoader:
        def eval(self):
            return self
        def to(self, device):
            assert device == "cuda:0"
            return model  # CPU-only synthetic execution, never a real transfer
    real_backend = backend.SdarBackend
    def cpu_backend(model, capacity, seed):
        return real_backend(model, capacity, seed, strict_checkpoint=False)
    tasks = [dict(index=i, cohort="frozen90" if i < 90 else "extension90",
                  task_id=f"synthetic/{i}", seed=17000 + i, input_ids=[1, 2, 3]) for i in range(180)]
    out = tmp_path / "new"
    with patch.object(backend, "checkpoint_protocol", return_value=dict(mask_id=39, eos_ids=[38])), \
            patch.object(backend, "SdarBackend", side_effect=cpu_backend), \
            patch.object(sampler, "frozen_inputs", return_value=(
                SimpleNamespace(all_special_ids=[38, 39]), tasks, dict(planned_trajectories=540))), \
            patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MockLoader()):
        args = ["--original", "/not-read", "--extension", "/not-read", "--checkpoint", "/not-read",
                "--mode", "run", "--paths", "native", "--indices", "0",
                "--allow-gpu", "--output", str(out)]
        assert sampler.main(args) == 0
        with pytest.raises(FileExistsError):
            sampler.main(args)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["requested_indices"] == [0]
    assert manifest["requested_trajectory_count"] == 1
    assert manifest["completed_trajectories"] == [[0, "native"]]
    assert not manifest["full_input_coverage"] and not manifest["full_atlas_coverage"]
    assert len(list(out.glob("*.jsonl"))) == 1


def test_checkpoint_protocol_checks_hashes_and_actual_sampling_config(tmp_path):
    files = {
        "config.json": dict(architectures=["SDARForCausalLM"], sliding_window=None),
        "generation_config.json": dict(eos_token_id=[151645, 151643], do_sample=True,
                                       temperature=.6, top_k=20, top_p=.95),
    }
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data))
    pins = {name: backend.sha256((tmp_path / name).read_bytes()).hexdigest() for name in files}
    with patch.object(backend, "PINNED", pins):
        protocol = backend.checkpoint_protocol(tmp_path)
        assert protocol["eos_ids"] == [151645, 151643] and not protocol["t2t"]
        (tmp_path / "config.json").write_text("{}")
        with pytest.raises(ValueError, match="unsupported SDAR checkpoint revision"):
            backend.checkpoint_protocol(tmp_path)
