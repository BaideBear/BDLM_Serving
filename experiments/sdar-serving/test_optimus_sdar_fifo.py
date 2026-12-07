"""CPU tests for the SDAR native Optimus IBS FIFO baseline entry.

No GPU, no lmdeploy import at module scope, no model weights.
"""
from __future__ import annotations

import importlib
import asyncio
import json
import sys
from types import SimpleNamespace

import pytest


HERE = importlib.import_module("experiments.sdar-serving.optimus_sdar_fifo")
fifo = HERE.fifo


def test_frozen_batch_set_is_the_serving_matrix():
    assert HERE.SDAR_BATCH_SIZES == (16, 32, 64, 128, 256)


def test_b32_is_not_amplified():
    """The native selector integer is used verbatim; no x8 anywhere."""
    assert HERE.SDAR_Q_RATIO == 1
    for native in (4, 8, 17, 23, 32):
        assert HERE.budget_units(32, native) == native


def test_unknown_batch_size_is_refused():
    with pytest.raises(HERE.SdarFifoError):
        HERE.budget_units(8, 17)
    with pytest.raises(HERE.SdarFifoError):
        HERE.engine_config_kwargs(8)


def test_engine_config_uses_the_native_sdar_block_and_scheduler():
    kwargs = HERE.engine_config_kwargs(32)
    assert kwargs["dllm_block_length"] == 32
    assert kwargs["dllm_chunk_size"] == 32
    assert kwargs["dllm_enable_delayed_cache"] is True
    assert kwargs["dllm_chunked_decode_enabled"] is True
    assert kwargs["dllm_chunked_decode_use_scheduler"] is True
    assert kwargs["dllm_unmasking_strategy"] == "low_confidence_dynamic"
    assert kwargs["max_batch_size"] == 32


def _module_names_and_attrs(path):
    import ast

    tree = ast.parse(open(path).read())
    names, attrs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Attribute):
            attrs.add(node.attr)
        elif isinstance(node, ast.Name):
            attrs.add(node.id)
    return names, attrs


def test_sdar_config_never_uses_the_gemma_policy():
    names, attrs = _module_names_and_attrs(HERE.__file__)
    joined = " ".join(names) + " " + " ".join(attrs)
    assert "optimus_gemma_config" not in joined
    assert "OptimusGemmaModelBridge" not in joined


def test_sdar_entry_never_uses_mixedq_token_selection():
    names, attrs = _module_names_and_attrs(HERE.__file__)
    joined = (" ".join(names) + " " + " ".join(attrs)).lower()
    for banned in ("mixedq", "dynamicgemmarequest", "_execute_offer"):
        assert banned not in joined


def test_live_maker_requires_upstream_elastic_scheduler(monkeypatch):
    class Scheduler:
        _min_chunk_size = 1
        _max_chunk_size = 32
        _use_fix_scheduling = False
    monkeypatch.setitem(sys.modules, "scheduler.scheduler", SimpleNamespace(ChunkedDecodeScheduler=Scheduler))
    maker = SimpleNamespace(chunked_decode_scheduler=Scheduler())
    assert HERE.check_live_scheduler(maker)["max_chunk"] == 32
    maker.chunked_decode_scheduler._use_fix_scheduling = True
    with pytest.raises(HERE.SdarFifoError):
        HERE.check_live_scheduler(maker)
    maker.chunked_decode_scheduler = None
    with pytest.raises(HERE.SdarFifoError):
        HERE.check_live_scheduler(maker)


def test_engine_build_does_not_install_a_gemma_adapter():
    installed = []

    class FakeEngine:
        @staticmethod
        def from_pretrained(model_path, engine_config=None):
            installed.append(engine_config)
            return object()

    engine, cfg = HERE.build_engine("/ckpt", batch_size=64, engine_factory=FakeEngine)
    assert installed and installed[0]["dllm_block_length"] == 32
    assert cfg["max_batch_size"] == 64


def test_frozen_inputs_become_a_fifo_plan_with_ids_unchanged():
    inputs = SimpleNamespace(
        ordered_ids=[[11, 12, 13], [21, 22]] * 45, output_cap=512, seed=20261206
    )
    plan = HERE.plan_from_frozen_inputs(inputs)
    assert len(plan) == 2048 and plan[-1].rid == "sdar-fifo-measure-02047"
    assert plan[0].input_ids == (11, 12, 13)
    assert plan[0].max_new_tokens == 512
    assert len({r.seed for r in plan}) == len(plan)


def test_missing_ordered_ids_is_refused():
    with pytest.raises(HERE.SdarFifoError):
        HERE.plan_from_frozen_inputs(SimpleNamespace())


def test_dependency_report_names_what_is_missing():
    report = HERE.dependencies()
    assert report["schema"] == "optimus-sdar-fifo-v1"
    assert report["batch_sizes"] == [16, 32, 64, 128, 256]
    assert report["q_ratio"] == 1
    names = {item["name"] for item in report["missing"]}
    assert names <= {
        "lmdeploy",
        "engine/lmdeploy/pytorch/models/sdar.py",
        "engine/lmdeploy/pytorch/configurations/sdar.py",
    }
    assert report["q_ratio"] == 1


def test_runner_is_the_shared_generic_fifo():
    """Reuse, not a second implementation."""
    assert fifo.__name__.endswith("optimus_lmdeploy_fifo")
    for attr in ("NativeOptimusFifoRunner", "ModelForwardTap", "ModelBatchTap",
                 "PhaseWindow", "DecoderStep"):
        assert hasattr(fifo, attr)


def test_typed_frozen_inputs_drive_the_plan():
    class Frozen:
        ordered_ids = ((11, 12), (21,)) * 45
        output_cap = 512
        seed = 20261206

    plan = HERE.plan_from_frozen_inputs(Frozen())
    warm = HERE.plan_from_frozen_inputs(Frozen(), "warmup")
    assert len(warm) == 256 and warm[0].rid == "sdar-fifo-warm-00000"
    assert plan[0].seed != warm[0].seed
    assert plan[1].input_ids == (21,)
    assert all(r.max_new_tokens == 512 for r in plan)


def test_plan_rejects_untyped_or_empty_ids():
    class NoCap:
        ordered_ids = ((1,),)
        seed = 1

    with pytest.raises(HERE.SdarFifoError):
        HERE.plan_from_frozen_inputs(NoCap())

    class BadIds:
        ordered_ids = ((),)
        output_cap = 512
        seed = 1

    with pytest.raises(HERE.SdarFifoError):
        HERE.plan_from_frozen_inputs(BadIds())


def test_native_scheduler_is_untouched_by_default():
    """No wrapper means the engine's own chunk scheduler is used verbatim."""
    assert HERE.attach_native_scheduler(object()) is None


def test_mounting_a_budget_module_fails_closed_without_the_live_factory():
    class OldOnly:
        pass

    with pytest.raises(fifo.NativeFifoUnavailable):
        HERE.attach_native_scheduler(object(), budget_units=OldOnly())


def test_physical_ledger_uses_the_snapshot_waves_only():
    snapshot = {
        "waves": [
            {"q": 32, "m2t": 8, "active": 1},
            {"q": 64, "m2t": 16, "active": 2},
        ],
        "requests": [
            {"rid": "sdar-0000", "decoder_forwards": 2, "decoder_q": 96,
             "m2t": 24, "output_tokens": 5, "finish_reason": "eos"},
        ],
    }
    ledger = HERE.physical_ledger(snapshot)
    assert ledger["decoder_forwards"] == 2
    assert ledger["physical_decoder_q"] == 96
    assert ledger["m2t_total"] == 24
    assert ledger["active_participations"] == 3
    assert ledger["delivered_tokens"] == 5
    assert ledger["q_ratio"] == 1
    assert ledger["requests"][0]["rid"] == "sdar-0000"


@pytest.mark.parametrize("bad", [None, False, -1, "0"])
def test_unobserved_transition_is_not_a_zero(bad):
    with pytest.raises(HERE.SdarFifoError, match="M2T"):
        HERE.physical_ledger({"waves": [{"q": 4, "active": 1, "m2t": bad}],
                              "requests": [{}]})


def test_observed_zero_is_valid_but_missing_owner_is_not():
    wave = {"q": 5, "active": 1, "m2t": 0, "groups": [{"m2t": 0}]}
    data = {"waves": [wave], "requests": [dict(rid="r", decoder_forwards=1,
            decoder_q=5, m2t=0, output_tokens=0, finish_reason="eos")]}
    assert HERE.physical_ledger(data)["m2t_total"] == 0
    del wave["groups"][0]["m2t"]
    with pytest.raises(HERE.SdarFifoError, match="per-request"):
        HERE.physical_ledger(data)


def test_sdar_generation_options_pin_eos_seed_and_cap():
    request = fifo.PlannedRequest(rid="r", input_ids=(17,), seed=29, max_new_tokens=512)
    assert HERE.generation_kwargs(request, (151645, 151643)) == dict(
        max_new_tokens=512, random_seed=29, do_sample=True, temperature=.6,
        top_k=20, top_p=.95, stop_token_ids=[151645, 151643])


def test_warmup_and_measure_share_live_engine_maker_and_event_loop():
    maker = SimpleNamespace(create_model_inputs=lambda *_: None)
    original = lambda owner: maker
    factory = SimpleNamespace(build_inputs_maker=original)
    events = []

    class Engine:
        def start(self):
            self.loop = asyncio.get_running_loop()
            async def main():
                self.maker = factory.build_inputs_maker(self)
                await asyncio.Event().wait()
            self.req_manager = SimpleNamespace(_loop_task=self.loop.create_task(main()))

        def stop(self):
            self.req_manager._loop_task.cancel()

        async def wait_tasks(self):
            await asyncio.gather(self.req_manager._loop_task, return_exceptions=True)
            events.append("shutdown")

    async def phase(engine, plan, **options):
        assert engine.loop is asyncio.get_running_loop()
        assert options["maker"] is engine.maker is maker
        events.append(options["phase"])
        return {"waves": [dict(q=4, m2t=1, active=1)],
                "requests": [dict(rid="r", decoder_forwards=1, decoder_q=4,
                                  m2t=1, output_tokens=1, finish_reason="length")]}

    asyncio.run(HERE.run_engine_phases(Engine(), [("warmup", []), ("measurement", [])],
                maker_module=factory, batch_size=16, eos_ids=[1], special_ids=[1],
                phase_fn=phase))
    assert events == ["warmup", "measurement", "shutdown"]
    assert factory.build_inputs_maker is original


def test_smoke_plan_takes_the_first_requests_unchanged():
    plan = [fifo.PlannedRequest(rid=f"r{i}", input_ids=(i,), max_new_tokens=512, seed=7)
            for i in range(4)]
    picked = HERE.smoke_plan(plan, 2)
    assert [p.rid for p in picked] == ["r0", "r1"]
    assert all(p.max_new_tokens == 512 and p.seed == 7 for p in picked)


def test_cli_preflight_reports_without_a_gpu(capsys):
    rc = HERE.main(["--mode", "preflight", "--batch-size", "32"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "optimus-sdar-fifo-v1"
    assert payload["batch_sizes"] == [16, 32, 64, 128, 256]
    assert rc in (0, 3)


def test_cli_refuses_an_unfrozen_batch_size(capsys):
    rc = HERE.main(["--mode", "preflight", "--batch-size", "8"])
    assert rc == 2
    assert "batch size must be one of" in capsys.readouterr().out


def test_cli_run_mode_needs_explicit_gpu_permission(capsys):
    rc = HERE.main(["--mode", "smoke", "--gpu", "1", "--batch-size", "32"])
    assert rc == 2
    assert "allow-gpu" in capsys.readouterr().out


def test_frozen_inputs_api_is_typed_and_pinned():
    qualify = importlib.import_module("experiments.sdar-serving.qualify_inputs")
    assert qualify.FROZEN_IDS_SHA256 == (
        "8ebfa62af96cd5551805b5f36dd02e49ace365f0178496128f84f529ebf32310"
    )
    fields = set(qualify.FrozenSdarInputs.__dataclass_fields__)
    assert {"ordered_ids", "output_cap", "seed", "mask_id",
            "generation_eos_ids", "ordered_ids_sha256"} <= fields
    assert callable(qualify.order_frozen_ids)
