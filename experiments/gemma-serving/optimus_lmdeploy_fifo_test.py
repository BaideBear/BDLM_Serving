"""Tests for the native LMDeploy FIFO runner.

F stays honest only if it counts calls to the real decoder batch entry, so the
fakes below reproduce that entry (``create_model_inputs``), the per-forward
mask transition (``update_running``) and the scheduler's ``schedule``.  Wave
shape is checked with the *real* ``fifo_contract`` validators.

No torch, no numpy, no CUDA, no model.
"""
from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optimus_lmdeploy_fifo as fifo  # noqa: E402
import fifo_contract  # noqa: E402


MASKED = fifo.DLLM_MASKED
UNMASKED = fifo.DLLM_UNMASKED


# ----------------------------------------------------------------------
# fakes shaped like the native objects the hooks touch
# ----------------------------------------------------------------------
class FakeSeq:
    def __init__(self, seq_id, session_id, block=8):
        self.seq_id = seq_id
        self.session_id = session_id
        self.mask = [MASKED] * block
        self.history = 0
        self.done = False

    def get_dllm_mask_for_iteration(self):
        return list(self.mask)

    def unmask(self, count):
        left = count
        for index, value in enumerate(self.mask):
            if left <= 0:
                break
            if value == MASKED:
                self.mask[index] = UNMASKED
                left -= 1

    def rollover(self):
        self.mask = [MASKED] * len(self.mask)


class _Tok:
    """.numel() stand-in for the real input_ids tensor."""

    def __init__(self, n):
        self._n = int(n)

    def numel(self):
        return self._n


class FakeModelInputs:
    def __init__(self, seq_length, history_lengths, processing_q_lens,
                 is_decoding, model_metas=None, processing_indices=None):
        self.input_ids = _Tok(sum(seq_length))
        self.seq_length = seq_length
        self.history_lengths = history_lengths
        self.processing_q_lens = processing_q_lens
        self.is_decoding = is_decoding
        self.model_metas = model_metas
        self.processing_indices = processing_indices


class FakeMessages(list):
    pass


def test_dispatch_survives_device_copy_and_rejects_row_swap():
    tap = fifo.ModelBatchTap()
    seqs = [FakeSeq(8, 10), FakeSeq(9, 11)]
    cpu = FakeModelInputs([4, 4], [8, 8], [4, 4], True)
    tap._record(seqs, False, cpu)
    metas = [{fifo.DISPATCH_KEY: (0, s.session_id, s.seq_id)} for s in seqs]
    device_copy = SimpleNamespace(model_metas=metas)
    tap.attach_m2t(device_copy, {8: 2, 9: 3})
    assert tap.m2t_by_forward == {0: {8: 2, 9: 3}}
    device_copy.model_metas = metas[::-1]
    with pytest.raises(fifo.FifoLedgerError, match="order or identity"):
        tap.attach_m2t(device_copy, {9: 3, 8: 2})


class FakeInputsMaker:
    """Mirrors InputsMakerAsync.create_model_inputs (incl. decode padding)."""

    def __init__(self):
        self.padded_to = None      # replicate `full(batch, max_q)` when set
        self.useful = None         # optional per-row processing_q_lens
        self.metas = None          # optional injected model_metas
        self.last = None

    def create_model_inputs(self, messages, is_prefill):
        n = len(messages)
        history = [seq.history for seq in messages]
        if self.padded_to is not None:
            # prefill is padded to the block boundary too, so the padded
            # generated suffix is part of one physical forward
            q = [self.padded_to] * n
        elif is_prefill:
            q = [8 for _ in messages]
        else:
            q = [len(seq.mask) for seq in messages]
        useful = (
            list(q)
            if (self.useful is None or is_prefill)
            else list(self.useful)
        )
        metas = None if self.metas is None else [dict(m) for m in self.metas]
        self.last = FakeModelInputs(
            q, history, useful, not is_prefill,
            model_metas=metas, processing_indices=[0],
        )
        return self.last


class FakeStrategy:
    """Applies a scripted mask transition, keyed by phase.

    Prefill is *not* special-cased: the native ``_update_token_ids_prefill``
    calls ``_update_token_ids_decode``, so a prefill step can accept
    MASK->token on the padded generated suffix.
    """

    def __init__(self, plan):
        # plan: session_id -> {"prefill": [...], "decode": [...]}
        self.plan = plan
        self.cursor = {}

    def peek(self, seq_id, phase):
        steps = self.plan.get(seq_id, {}).get(phase, [])
        index = self.cursor.get((seq_id, phase), 0)
        return None if index >= len(steps) else steps[index]

    @staticmethod
    def apply_copy(mask, step):
        out = list(mask)
        if step is None:
            return out
        if step[0] == "rollover":
            return [MASKED] * len(out)
        left = step[1]
        for i, v in enumerate(out):
            if left <= 0:
                break
            if v == MASKED:
                out[i] = UNMASKED
                left -= 1
        return out

    def update_running(self, running, batched_outputs, model_inputs):
        phase = "decode" if model_inputs.is_decoding else "prefill"
        for seq in running:
            steps = self.plan.get(seq.session_id, {}).get(phase, [])
            index = self.cursor.get((seq.session_id, phase), 0)
            if index >= len(steps):
                continue
            step = steps[index]
            self.cursor[(seq.session_id, phase)] = index + 1
            if step[0] == "unmask":
                seq.unmask(step[1])
            else:
                seq.rollover()
        return None


class FakeSchedulerOutput:
    def __init__(self, running):
        self.running = list(running)


class FakeScheduler:
    def __init__(self):
        self.batches = []

    def schedule(self, is_prefill, prealloc_size=0):
        running = self.batches.pop(0) if self.batches else []
        return FakeSchedulerOutput(running)


class _FakeModelAgent:
    """Mimics the module-level model_forward boundary."""

    def __init__(self):
        self.calls = 0
        self.tap = None
        self.decoder_rows_by_phase = {"prefill": None, "decode": None}

    def model_forward(self, model, inputs, *args, **kwargs):
        self.calls += 1
        if self.tap is not None:
            phase = "decode" if inputs.is_decoding else "prefill"
            width = sum(inputs.seq_length)
            rows = self.decoder_rows_by_phase.get(phase)
            if rows is None:
                rows = width            # decoder covers the whole call by default
            encoder = width if phase == "prefill" else 0
            ids = list(getattr(self, "current_seq_ids", []))
            # real per-request ownership: proportional to each row's own width
            if ids and len(ids) == len(inputs.seq_length) and rows == width:
                ownership = {sid: int(q) for sid, q in zip(ids, inputs.seq_length)}
            else:
                ownership = None
            self.tap.report_decoder(
                fifo.DecoderStep(
                    phase=phase, decoder_rows=rows, encoder_rows=encoder,
                    rows_by_seq=ownership,
                )
            )
        return {"ok": True}


class _FakeExtraOutputs:
    def __init__(self, dllm_mask):
        self.dllm_mask = _Rows(dllm_mask)


class _Rows:
    """Stands in for a (batch, rows) tensor with .view().tolist()."""

    def __init__(self, rows):
        self._rows = rows

    def view(self, batch, _cols):
        return self

    def __iter__(self):
        return iter(_ListRow(r) for r in self._rows)


class _ListRow:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _FakeBatchedOutputs:
    def __init__(self, masks):
        self.extra_outputs = _FakeExtraOutputs(masks)


class FakeOutput:
    def __init__(self, name):
        class _Status:
            def __init__(self, value):
                self.name = value

        self.status = _Status(name)
        self.token_ids = [1]


class FakeEngine:
    """Drives one real-shaped forward per stream step."""

    def __init__(self, steps, plan=None, mask_factory=None):
        self.steps = steps                 # session_id -> decode steps
        self.mask_factory = mask_factory   # () -> initial mask list
        self.scheduler = FakeScheduler()
        self.inputs_maker = FakeInputsMaker()
        self.strategy = FakeStrategy(plan or {})
        self.messages = {}
        self.started = []
        self.forward_log = []
        self.leader = None
        self.forwards_per_step = 1          # loop_count: >1 while decoding
        self.decoder_rows_by_phase = {"prefill": None, "decode": None}
        self.model_agent = _FakeModelAgent()
        self.instance = _FakeInstance(self)

    def seq_for(self, session_id):
        if session_id not in self.messages:
            seq = FakeSeq(session_id, session_id)
            if self.mask_factory is not None:
                seq.mask = list(self.mask_factory())
            self.messages[session_id] = seq
        return self.messages[session_id]

    def active(self):
        return [
            self.messages[sid] for sid in self.started
            if not self.messages[sid].done
        ]

    def forward(self, is_prefill):
        active = self.active()
        self.scheduler.batches.append(list(active))
        self.scheduler.schedule(is_prefill=is_prefill)
        model_inputs = self.inputs_maker.create_model_inputs(active, is_prefill)
        self.model_agent.current_seq_ids = [s.seq_id for s in active]
        repeats = 1 if is_prefill else self.forwards_per_step
        for _ in range(repeats):
            self.model_agent.model_forward(object(), model_inputs)
        phase = "decode" if not is_prefill else "prefill"
        outputs = _FakeBatchedOutputs(
            [
                self.strategy.apply_copy(s.mask, self.strategy.peek(s.seq_id, phase))
                for s in active
            ]
        )
        self.strategy.update_running(active, outputs, model_inputs)
        self.forward_log.append([(s.seq_id, s.session_id) for s in active])
        return active


class _FakeInstance:
    """Lockstep stepping: one leader runs each forward for the whole batch.

    The real engine loop steps every active request once per iteration; a
    per-stream model would make partial waves that the contract rightly
    rejects, and would mis-size the active count.
    """

    def __init__(self, engine):
        self.engine = engine

    async def async_stream_infer(self, session_id, input_ids, gen_config=None):
        engine = self.engine
        engine.seq_for(session_id)
        engine.started.append(session_id)
        await asyncio.sleep(0)          # let the rest of the batch register

        if engine.leader is None:
            engine.leader = session_id
            batch = list(engine.started)
            engine.forward(is_prefill=True)
            steps = max(engine.steps[sid] for sid in batch)
            for _ in range(steps):
                engine.forward(is_prefill=False)
                await asyncio.sleep(0)
            for seq in engine.active():
                seq.done = True
            engine.leader = None

        while not engine.seq_for(session_id).done:
            await asyncio.sleep(0)
        yield FakeOutput("FINISH")


def _plan(count):
    return [
        fifo.PlannedRequest(rid=f"r{i}", input_ids=(10 + i,), max_new_tokens=4)
        for i in range(count)
    ]


def _gen_config(plan):
    return {"max_new_tokens": plan.max_new_tokens}


def _runner(engine, plan, batch_size, **kwargs):
    kwargs.setdefault("gen_config_factory", _gen_config)
    runner = fifo.NativeOptimusFifoRunner(
        engine.instance,
        plan,
        batch_size=batch_size,
        inputs_maker=engine.inputs_maker,
        model_agent_module=engine.model_agent,
        strategy=engine.strategy,
        scheduler=engine.scheduler,
        **kwargs,
    )
    engine.model_agent.tap = runner.forward_tap
    return runner


def _run(engine, plan, batch_size, **kwargs):
    runner = _runner(engine, plan, batch_size, **kwargs)
    return runner, asyncio.run(runner.run())


# ----------------------------------------------------------------------
# F: the batch entry, not schedule()
# ----------------------------------------------------------------------
def test_two_forwards_with_identical_ids_are_two_forwards():
    """Regression: deduping schedule() on repeated ids collapsed real forwards."""
    engine = FakeEngine(steps={1: 3})
    _, snapshot = _run(engine, _plan(1), batch_size=1)

    waves = snapshot["waves"]
    ids = [[g["rid"] for g in wave["groups"]] for wave in waves]
    assert ids == [["r0"], ["r0"], ["r0"], ["r0"]]   # 1 prefill + 3 decodes
    assert snapshot["physical_forwards"] == 4
    assert snapshot["hooks"]["schedule_calls"] == 4


def test_one_scheduler_step_can_contain_several_real_forwards():
    """loop_count>1 while decoding: input dispatches would undercount."""
    engine = FakeEngine(steps={1: 1})
    engine.forwards_per_step = 2
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["physical_forwards"] == 3      # 1 prefill + 1 step x 2
    assert snapshot["model_calls"] == 3
    assert len(snapshot["waves"]) == 3


def test_physical_rows_come_from_the_model_boundary_not_the_maker():
    engine = FakeEngine(steps={1: 1})
    engine.inputs_maker.padded_to = 256
    engine.inputs_maker.useful = [192]
    runner, snapshot = _run(engine, _plan(1), batch_size=1)
    for wave in snapshot["waves"]:
        assert wave["q"] == 256          # what the model consumed
        assert wave["token_rows"] == 256
        assert wave["rows_agree"] is True
    assert snapshot["forward_tap_errors"] if "forward_tap_errors" in snapshot else True


def test_physical_forward_count_matches_the_batch_entry_calls():
    engine = FakeEngine(steps={1: 2, 2: 2})
    _, snapshot = _run(engine, _plan(2), batch_size=2)
    assert snapshot["physical_forwards"] == len(engine.forward_log)


def test_decode_padding_is_charged_to_physical_q_only():
    engine = FakeEngine(steps={1: 1})
    engine.inputs_maker.padded_to = 256
    engine.inputs_maker.useful = [192]
    _, snapshot = _run(engine, _plan(1), batch_size=1)

    decode = snapshot["waves"][-1]
    assert decode["is_prefill"] is False
    assert decode["q"] == 256
    assert decode["useful_q"] == 192
    assert decode["padded_q"] == 64
    assert decode["groups"][0]["padded_q"] == 64
    assert snapshot["padding_q_total"] == 64


def test_prefill_is_charged_as_encoder_work():
    engine = FakeEngine(steps={1: 1})
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    prefill = snapshot["waves"][0]
    assert prefill["is_prefill"] is True
    assert prefill["encoder_calls"] == 1
    assert prefill["encoder_q"] == prefill["q"]
    assert snapshot["waves"][1]["encoder_calls"] == 0


def test_identity_agrees_with_injected_model_metas():
    """The independent identity module writes model_metas; we only cross-check."""
    maker = FakeInputsMaker()
    maker.metas = [{"seq_id": 0, "session_id": 1}]
    tap = fifo.ModelBatchTap()
    tap.install(maker)
    maker.create_model_inputs([FakeSeq(0, 1)], False)
    assert tap.identity_rows == 1
    assert tap.identity_mismatches == []
    assert tap.records[0].rows[0].session_id == 1
    tap.uninstall()


def test_identity_disagreement_is_reported_not_silently_preferred():
    maker = FakeInputsMaker()
    maker.metas = [{"seq_id": 0, "session_id": 99}]   # wrong session
    tap = fifo.ModelBatchTap()
    tap.install(maker)
    maker.create_model_inputs([FakeSeq(0, 1)], False)
    assert tap.identity_mismatches == [(0, (0, 99), (0, 1))]
    # scheduler messages stay authoritative for the ledger
    assert tap.records[0].rows[0].session_id == 1
    tap.uninstall()


def test_identity_mismatch_fails_reconciliation():
    engine = FakeEngine(steps={1: 1})
    engine.inputs_maker.metas = [{"seq_id": 1, "session_id": 42}]
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["reconciliation"]["ok"] is False
    assert any("disagrees with scheduler messages" in p
               for p in snapshot["reconciliation"]["problems"])
    assert snapshot["hooks"]["identity"]["rows_with_meta_identity"] >= 1


def test_absent_model_metas_is_not_a_failure():
    engine = FakeEngine(steps={1: 1})
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["hooks"]["identity"]["rows_with_meta_identity"] == 0
    assert snapshot["hooks"]["identity"]["mismatches"] == []
    assert snapshot["reconciliation"]["ok"] is True


def test_identity_can_be_read_from_a_nested_container():
    maker = FakeInputsMaker()
    maker.metas = [{"bdlm_request_identity": {"seq_id": 0, "session_id": 1}}]
    tap = fifo.ModelBatchTap(identity_container="bdlm_request_identity")
    tap.install(maker)
    maker.create_model_inputs([FakeSeq(0, 1)], False)
    assert tap.identity_rows == 1
    assert tap.identity_mismatches == []
    tap.uninstall()


def test_partial_identity_in_model_metas_is_ignored():
    maker = FakeInputsMaker()
    maker.metas = [{"seq_id": 0}]        # session_id missing
    tap = fifo.ModelBatchTap()
    tap.install(maker)
    maker.create_model_inputs([FakeSeq(0, 1)], False)
    assert tap.identity_rows == 0
    assert tap.identity_mismatches == []
    tap.uninstall()


def test_tap_never_mutates_model_inputs_side_structures():
    maker = FakeInputsMaker()
    maker.metas = [{"seq_id": 0, "session_id": 1}]
    tap = fifo.ModelBatchTap()
    tap.install(maker)
    out = maker.create_model_inputs([FakeSeq(0, 1)], False)

    metas_before = json.dumps(out.model_metas, sort_keys=True)
    lenses = out.processing_q_lens
    indices = out.processing_indices
    assert tap.records[0].rows[0].q == lenses[0]

    assert json.dumps(out.model_metas, sort_keys=True) == metas_before
    assert out.processing_q_lens is lenses          # not replaced
    assert out.processing_q_lens == lenses          # not rewritten
    assert out.processing_indices is indices
    assert out.processing_indices == [0]
    tap.uninstall()


def test_processing_lens_above_seq_length_is_clamped_and_recorded():
    tap = fifo.ModelBatchTap()
    tap._record(
        [FakeSeq(0, 1)], False, FakeModelInputs([64], [0], [128], True)
    )
    assert tap.records[0].rows[0].useful_q == 64
    assert tap.records[0].rows[0].padded == 0
    assert tap.errors and "exceeded seq_length" in tap.errors[0]


# ----------------------------------------------------------------------
# M2T: mask transition, excluding prompt and rollover
# ----------------------------------------------------------------------
def test_m2t_counts_only_newly_unmasked_tokens():
    engine = FakeEngine(
        steps={1: 3},
        plan={1: {"decode": [("unmask", 2), ("unmask", 3), ("unmask", 1)]}},
    )
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    m2t = [wave["m2t"] for wave in snapshot["waves"]]
    # prompt-only prefill accepts nothing, then 2, 3, 1 newly unmasked tokens
    assert m2t == [0, 2, 3, 1]
    assert snapshot["m2t_complete"] is True


def test_prefill_accepts_the_padded_generated_suffix():
    """Prefill pads to the block boundary and then runs the decode update.

    Four prompt rows are already unmasked; the four padded rows are MASKED and
    accept tokens during the prefill forward.  Those must be counted.
    """
    engine = FakeEngine(
        steps={1: 1},
        plan={1: {"prefill": [("unmask", 3)], "decode": [("unmask", 1)]}},
        mask_factory=lambda: [UNMASKED] * 4 + [MASKED] * 4,
    )
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    prefill, decode = snapshot["waves"]
    assert prefill["is_prefill"] is True
    assert prefill["m2t"] == 3          # padded suffix, not the prompt
    assert decode["m2t"] == 1
    assert snapshot["m2t_complete"] is True


def test_a_prefill_only_run_is_never_dropped():
    """The only forward accepts tokens at prefill: m2t must still be complete."""
    engine = FakeEngine(
        steps={1: 0},
        plan={1: {"prefill": [("unmask", 2)]}},
        mask_factory=lambda: [MASKED] * 8,
    )
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["physical_forwards"] == 1
    assert snapshot["waves"][0]["is_prefill"] is True
    assert snapshot["waves"][0]["m2t"] == 2
    assert snapshot["m2t_complete"] is True
    assert snapshot["hooks"]["prefill_steps_observed"] == 1
    assert snapshot["hooks"]["prompt_only_steps"] == 0


def test_prompt_only_prefill_counts_zero_but_is_still_observed():
    engine = FakeEngine(steps={1: 1})
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["waves"][0]["m2t"] == 0        # prompt contributes nothing
    assert snapshot["hooks"]["prefill_steps_observed"] == 1
    assert snapshot["hooks"]["prompt_only_steps"] == 1
    assert snapshot["physical_forwards"] == 2


def test_rollover_remasking_is_not_counted_as_unmasking():
    engine = FakeEngine(
        steps={1: 2},
        plan={1: {"decode": [("unmask", 2), ("rollover",)]}},
    )
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["waves"][1]["m2t"] == 2
    assert snapshot["waves"][2]["m2t"] == 0     # block re-masked, not unmasked


def test_m2t_is_per_request_not_batch_wide():
    engine = FakeEngine(
        steps={1: 1, 2: 1},
        plan={
            1: {"decode": [("unmask", 5)]},
            2: {"decode": [("unmask", 1)]},
        },
    )
    _, snapshot = _run(engine, _plan(2), batch_size=2)
    decode = snapshot["waves"][-1]
    per_rid = {g["rid"]: g["m2t"] for g in decode["groups"]}
    assert per_rid == {"r0": 5, "r1": 1}


# ----------------------------------------------------------------------
# encoder / decoder accounting
# ----------------------------------------------------------------------
def test_encoder_only_prefill_produces_no_decoder_wave():
    """Prefill that only runs the encoder must not count as a decoder F."""
    engine = FakeEngine(steps={1: 1})
    engine.model_agent.decoder_rows_by_phase["prefill"] = 0
    _, snapshot = _run(engine, _plan(1), batch_size=1)

    assert snapshot["model_calls"] == 2          # prefill + one decode
    assert snapshot["physical_forwards"] == 1    # only the decode is a decoder F
    assert snapshot["encoder_only_forwards"] == 1
    assert all(wave["is_prefill"] is False for wave in snapshot["waves"])


def test_prefill_with_decoder_suffix_reports_both_sides():
    """Prefill runs the encoder AND a padded decoder suffix: two row counts."""
    engine = FakeEngine(steps={1: 1})
    engine.inputs_maker.padded_to = 256
    engine.model_agent.decoder_rows_by_phase["prefill"] = 64
    _, snapshot = _run(engine, _plan(1), batch_size=1)

    prefill = snapshot["waves"][0]
    assert prefill["is_prefill"] is True
    assert prefill["q"] == 64                    # decoder rows, not input rows
    assert prefill["input_rows"] == 256
    assert prefill["decoder_q"] == 64
    assert prefill["encoder_calls"] == 1
    assert prefill["encoder_q"] == 256


def test_decode_forwards_never_claim_encoder_work():
    engine = FakeEngine(steps={1: 2})
    _, snapshot = _run(engine, _plan(1), batch_size=1)
    for wave in snapshot["waves"][1:]:
        assert wave["encoder_calls"] == 0
        assert wave["encoder_q"] == 0
        assert wave["decoder_q"] is None or wave["decoder_q"] >= 0


# ----------------------------------------------------------------------
# identity + admission reconciliation
# ----------------------------------------------------------------------
def test_admission_order_matches_fifo_and_scheduler():
    engine = FakeEngine(steps={1: 2, 2: 2, 3: 2})
    _, snapshot = _run(engine, _plan(3), batch_size=2)
    assert snapshot["fifo_admission_ok"] is True
    assert snapshot["admitted"] == ["r0", "r1", "r2"]
    assert snapshot["reconciliation"]["ok"] is True


def test_eos_removes_the_request_from_later_forwards():
    engine = FakeEngine(steps={1: 2})
    runner, snapshot = _run(engine, _plan(1), batch_size=1)
    assert snapshot["reconciliation"]["ok"] is True
    assert [g["rid"] for w in snapshot["waves"] for g in w["groups"]] == ["r0"] * 3


def _inject_stale_forward(runner, *, seq_id, session_id):
    """Append one extra real-forward record plus its batch-side partner."""
    batch_index = len(runner.batch_tap.records)
    batch = fifo.ObservedForward(
        index=batch_index,
        is_prefill=False,
        rows=(fifo.ObservedRow(seq_id=seq_id, session_id=session_id, q=8, useful_q=8, history=0),),
    )
    runner.batch_tap.records.append(batch)
    runner.batch_tap.pending_after.append(0)
    inputs_id = id(object())
    runner.batch_tap.index_by_inputs[inputs_id] = batch_index
    forward_index = len(runner.forward_tap.records)
    runner.forward_tap.records.append(
        fifo.ModelForwardRecord(
            index=forward_index,
            inputs_id=inputs_id,
            is_decoding=True,
            physical_rows=8,
            token_rows=8,
            seq_length=[8],
            processing_rows=None,
        )
    )
    runner.forward_tap.decoder_by_forward[forward_index] = fifo.DecoderStep(
        phase="decode", decoder_rows=8, encoder_rows=0
    )


def test_a_finished_request_reappearing_is_a_reconciliation_failure():
    engine = FakeEngine(steps={1: 1})
    runner, snapshot = _run(engine, _plan(1), batch_size=1)
    # Inject a real model forward that still contains the finished session.
    _inject_stale_forward(runner, seq_id=1, session_id=1)
    late = runner.snapshot()
    assert late["reconciliation"]["ok"] is False
    assert any("after EOS" in p for p in late["reconciliation"]["problems"])


def test_forward_referencing_an_unadmitted_session_is_rejected():
    engine = FakeEngine(steps={1: 1})
    runner = _runner(engine, _plan(1), batch_size=1)
    asyncio.run(runner.run())
    _inject_stale_forward(runner, seq_id=9, session_id=99)
    with pytest.raises(fifo.FifoLedgerError):
        runner.build_waves()


# ----------------------------------------------------------------------
# hooks are read-only and removable
# ----------------------------------------------------------------------
def test_batch_tap_returns_the_original_object_and_is_removable():
    maker = FakeInputsMaker()
    original = maker.create_model_inputs
    tap = fifo.ModelBatchTap()
    tap.install(maker)
    seq = FakeSeq(0, 7)
    out = maker.create_model_inputs([seq], False)
    assert isinstance(out, FakeModelInputs)
    assert len(tap.records) == 1
    tap.uninstall()
    assert maker.create_model_inputs == original


def test_batch_tap_keeps_distinct_forwards_beyond_consecutive_identical_ones():
    maker = FakeInputsMaker()
    tap = fifo.ModelBatchTap()
    tap.install(maker)
    seq = FakeSeq(0, 7)
    for _ in range(3):
        maker.create_model_inputs([seq], False)
    assert len(tap.records) == 3
    tap.uninstall()


def test_admission_tap_never_inputs_into_forward_count():
    scheduler = FakeScheduler()
    scheduler.batches.extend([[FakeSeq(0, 1)], [FakeSeq(0, 1)]])
    tap = fifo.AdmissionTap()
    tap.install(scheduler)
    scheduler.schedule(is_prefill=False)
    scheduler.schedule(is_prefill=False)
    assert len(tap.calls) == 2
    assert not hasattr(tap, "records")      # it cannot report forwards
    tap.uninstall()


def test_hook_refuses_objects_it_cannot_wrap():
    class Slotted:
        __slots__ = ()

        def create_model_inputs(self, messages, is_prefill):
            return None

    with pytest.raises(fifo.NativeFifoUnavailable):
        fifo.ModelBatchTap().install(Slotted())


def test_unmask_tap_skips_requests_without_the_mask_getter():
    class NoGetter:
        __slots__ = ("seq_id", "session_id", "mask")

    tap = fifo.DllmUnmaskTap(fifo.ModelBatchTap())
    assert tap._mask_list(NoGetter()) is None


# ----------------------------------------------------------------------
# ledger ↔ contract
# ----------------------------------------------------------------------
def test_waves_are_accepted_by_the_real_contract_validators():
    engine = FakeEngine(steps={1: 2, 2: 2, 3: 1})
    _, snapshot = _run(engine, _plan(3), batch_size=2)
    waves = [w for w in snapshot["waves"] if w["is_prefill"] is False]
    for wave in waves:
        for group in wave["groups"]:
            group["m2t"] = 0 if group["m2t"] is None else group["m2t"]
    views = [fifo_contract._expected_wave_view(i, w) for i, w in enumerate(waves)]
    fifo_contract._validate_occupancy(waves, views, 2)


def test_contract_rejects_a_partial_wave_claiming_leftover_work():
    bad = [
        {
            "groups": [{"rid": "a", "q": 256, "m2t": 256}],
            "active": 1,
            "physical_forward": 1,
            "encoder_calls": 0,
            "encoder_q": 0,
            "work_remaining_after": 5,
        }
    ]
    views = [fifo_contract._expected_wave_view(0, bad[0])]
    with pytest.raises(fifo_contract.ResultRejected):
        fifo_contract._validate_occupancy(bad, views, 2)


def test_formal_result_requires_m2t_and_reconciliation():
    engine = FakeEngine(steps={1: 1})
    # strategy=None means the unmask hook is not installed at all -> no m2t
    runner = fifo.NativeOptimusFifoRunner(
        engine.instance,
        _plan(1),
        batch_size=1,
        inputs_maker=engine.inputs_maker,
        model_agent_module=engine.model_agent,
        scheduler=engine.scheduler,
        gen_config_factory=_gen_config,
    )
    engine.model_agent.tap = runner.forward_tap
    asyncio.run(runner.run())
    with pytest.raises(fifo.FifoLedgerError):
        runner.to_contract_result(contract_sha256="x", warmup={}, requests=[])
    result = runner.to_contract_result(
        contract_sha256="x", warmup={}, requests=[], allow_incomplete_m2t=True
    )
    assert result["status"] == "complete"


def test_stream_failure_is_recorded_not_hidden():
    class BrokenInstance:
        async def async_stream_infer(self, session_id, input_ids, gen_config=None):
            yield FakeOutput("INTERNAL_ENGINE_ERROR")

    runner = fifo.NativeOptimusFifoRunner(
        BrokenInstance(), _plan(1), batch_size=1, gen_config_factory=_gen_config
    )
    snapshot = asyncio.run(runner.run())
    assert snapshot["runner_errors"]
    with pytest.raises(fifo.FifoLedgerError):
        runner.to_contract_result(
            contract_sha256="x", warmup={}, requests=[], allow_incomplete_m2t=True
        )


# ----------------------------------------------------------------------
# native chunk budget: mount only, never compute
# ----------------------------------------------------------------------
class FakeNativeChunkScheduler:
    """Mimics the native integer scheduler (BS64 really is 17..23, not a tier)."""

    def __init__(self, values):
        self.values = values
        self.calls = []

    def schedule(self, batch_size):
        self.calls.append(batch_size)
        return self.values[batch_size]


class FakeBudgetUnits:
    """Stands in for optimus_budget_units.from_live_scheduler."""

    def __init__(self, factor=8):
        self.factor = factor
        self.calls = []

    def from_live_scheduler(self, native, calibration=None):
        self.calls.append((native, calibration))
        factor = self.factor
        values = native.values

        class Wrapped:
            def schedule(self, batch_size):
                return values[batch_size] * factor

        return Wrapped()


def _fake_inputs_maker_module(native):
    class Maker:
        chunked_decode_scheduler = native

    def build_inputs_maker(engine):
        return Maker()

    class _Module:
        pass

    module = _Module()
    module.build_inputs_maker = build_inputs_maker
    return module, Maker


def test_budget_object_is_mounted_on_the_live_maker():
    native = FakeNativeChunkScheduler({64: 21})      # a real intermediate value
    module, Maker = _fake_inputs_maker_module(native)
    units = FakeBudgetUnits()
    mount = fifo.ChunkedBudgetMount(units, calibration={"k": 1})
    mount.install(module)

    maker = module.build_inputs_maker(object())

    assert units.calls == [(native, {"k": 1})]
    assert mount.live_inputs_maker is maker
    assert maker.chunked_decode_scheduler is mount.mounted
    assert maker.chunked_decode_scheduler.schedule(64) == 168   # 21 x 8, done upstream
    assert mount.errors == []
    snap = mount.snapshot()
    assert snap["mounted"] is True
    assert snap["native_source_type"] == "FakeNativeChunkScheduler"
    mount.uninstall()


def test_runner_never_calls_schedule_itself():
    native = FakeNativeChunkScheduler({64: 17})
    module, _ = _fake_inputs_maker_module(native)
    units = FakeBudgetUnits()
    mount = fifo.ChunkedBudgetMount(units)
    mount.install(module)
    module.build_inputs_maker(object())

    engine = FakeEngine(steps={1: 1})
    runner, _ = _run(engine, _plan(1), batch_size=1, budget_mount=mount)
    # only the fake's own probe call, never a runner call
    assert native.calls == []
    assert mount.mounted is not None
    mount.uninstall()


def test_missing_native_scheduler_fails_closed():
    module, _ = _fake_inputs_maker_module(None)
    units = FakeBudgetUnits()
    mount = fifo.ChunkedBudgetMount(units)
    mount.install(module)
    with pytest.raises(fifo.NativeFifoUnavailable) as excinfo:
        module.build_inputs_maker(object())
    assert "chunked_decode_scheduler is None" in str(excinfo.value)
    assert mount.mounted is None
    assert units.calls == []
    mount.uninstall()


def test_budget_module_without_the_live_factory_is_refused():
    class Bad:
        pass

    with pytest.raises(fifo.NativeFifoUnavailable):
        fifo.ChunkedBudgetMount(Bad()).install(object())


def test_old_path_signature_is_never_called_with_a_live_object():
    """Regression: from_original(source: Path, calibration: Path) must not run."""

    class OnlyOld:
        calls = 0

        def from_original(self, source, calibration=None):
            OnlyOld.calls += 1
            raise TypeError("expected Path")

    with pytest.raises(fifo.NativeFifoUnavailable) as excinfo:
        fifo.ChunkedBudgetMount(OnlyOld()).install(object())
    assert "from_live_scheduler" in str(excinfo.value)
    assert OnlyOld.calls == 0


def test_factory_failure_fails_closed():
    class Boom:
        def from_live_scheduler(self, native, calibration=None):
            raise ValueError("bad calibration")

    native = FakeNativeChunkScheduler({8: 9})
    module, _ = _fake_inputs_maker_module(native)
    mount = fifo.ChunkedBudgetMount(Boom())
    mount.install(module)
    with pytest.raises(fifo.NativeFifoUnavailable) as excinfo:
        module.build_inputs_maker(object())
    assert "bad calibration" in str(excinfo.value)
    assert mount.mounted is None
    mount.uninstall()


def test_factory_returning_none_fails_closed():
    class NoneFactory:
        def from_live_scheduler(self, native, calibration=None):
            return None

    native = FakeNativeChunkScheduler({8: 9})
    module, _ = _fake_inputs_maker_module(native)
    mount = fifo.ChunkedBudgetMount(NoneFactory())
    mount.install(module)
    with pytest.raises(fifo.NativeFifoUnavailable):
        module.build_inputs_maker(object())
    mount.uninstall()


def test_factory_returning_no_schedule_fails_closed():
    class Bad:
        def from_live_scheduler(self, native, calibration=None):
            return object()

    native = FakeNativeChunkScheduler({8: 9})
    module, _ = _fake_inputs_maker_module(native)
    mount = fifo.ChunkedBudgetMount(Bad())
    mount.install(module)
    with pytest.raises(fifo.NativeFifoUnavailable):
        module.build_inputs_maker(object())
    mount.uninstall()


def test_expected_source_type_mismatch_fails_closed():
    class Native:
        pass

    module, _ = _fake_inputs_maker_module(Native())
    units = FakeBudgetUnits()
    mount = fifo.ChunkedBudgetMount(units, expected_source_type=FakeNativeChunkScheduler)
    mount.install(module)
    with pytest.raises(fifo.NativeFifoUnavailable):
        module.build_inputs_maker(object())
    mount.uninstall()


def test_mount_is_removable_and_restores_the_native_builder():
    native = FakeNativeChunkScheduler({8: 9})
    module, _ = _fake_inputs_maker_module(native)
    original = module.build_inputs_maker
    mount = fifo.ChunkedBudgetMount(FakeBudgetUnits())
    mount.install(module)
    assert module.build_inputs_maker is not original
    mount.uninstall()
    assert module.build_inputs_maker == original


def test_engine_config_flags_request_the_native_scheduler_path():
    flags = fifo.chunked_decode_overrides(block_length=256, chunk_size=256)
    assert flags == {
        # required by PytorchEngineConfig.__post_init__ for chunked decode
        "dllm_enable_delayed_cache": True,
        "dllm_chunked_decode_enabled": True,
        "dllm_chunk_size": 256,
        "dllm_chunked_decode_use_scheduler": True,
    }


def test_native_dllm_kwargs_match_the_historical_ibsign_config():
    kwargs = fifo.native_dllm_kwargs(256, 256)
    assert kwargs["dllm_enable_delayed_cache"] is True
    assert kwargs["dllm_chunked_decode_enabled"] is True
    assert kwargs["dllm_chunked_decode_use_scheduler"] is True
    assert kwargs["dllm_chunk_size"] == 256
    assert kwargs["dllm_denoising_steps"] == 256
    assert kwargs["dllm_confidence_threshold"] == 0.9
    assert kwargs["dllm_unmasking_strategy"] == "low_confidence_dynamic"
    assert kwargs["dllm_track"] is True


def test_real_pytorch_engine_config_accepts_the_flags():
    """CPU construction of the actual config; skips where lmdeploy is absent."""
    messages = pytest.importorskip("lmdeploy.messages")
    cfg = messages.PytorchEngineConfig(
        dllm_block_length=256, **fifo.native_dllm_kwargs(256, 256)
    )
    assert cfg.dllm_enable_delayed_cache is True
    assert cfg.dllm_chunked_decode_enabled is True
    assert cfg.dllm_chunk_size == 256
    assert cfg.dllm_denoising_steps == 256


def test_chunked_decode_without_delayed_cache_really_fails():
    """The assertion this fix exists for, reproduced on the real config."""
    messages = pytest.importorskip("lmdeploy.messages")
    with pytest.raises(AssertionError):
        messages.PytorchEngineConfig(
            dllm_block_length=256,
            dllm_chunked_decode_enabled=True,
            dllm_chunk_size=256,
            dllm_enable_delayed_cache=False,
        )


def test_absent_budget_module_raises_instead_of_substituting_a_selector():
    with pytest.raises(fifo.NativeFifoUnavailable):
        fifo.load_budget_units("definitely_not_installed_budget_units")


# ----------------------------------------------------------------------
# guards + CLI
# ----------------------------------------------------------------------
@pytest.mark.parametrize("gpu", [0, 4])
def test_reserved_gpus_are_refused_by_default(gpu):
    with pytest.raises(fifo.FifoGuardError):
        fifo.validate_gpu(gpu, allow_reserved=False)
    fifo.validate_gpu(gpu, allow_reserved=True)


@pytest.mark.parametrize("gpu", [1, 2, 3])
def test_unreserved_gpus_are_allowed(gpu):
    fifo.validate_gpu(gpu, allow_reserved=False)


def test_run_mode_requires_explicit_permission():
    with pytest.raises(fifo.FifoGuardError):
        fifo.require_run_permission(allow_gpu=False)
    fifo.require_run_permission(allow_gpu=True)


def test_cli_run_requires_allow_gpu(capsys):
    assert fifo.main(["--mode", "run", "--gpu", "1"]) == 2
    assert "allow-gpu" in json.loads(capsys.readouterr().out)["error"]


def test_cli_run_refuses_reserved_gpu(capsys):
    rc = fifo.main(
        [
            "--mode", "run", "--gpu", "0", "--allow-gpu",
            "--model-path", "/x", "--corpus", "/x", "--output", "/tmp/never",
        ]
    )
    assert rc == 2
    assert "reserved" in capsys.readouterr().out


def test_cli_preflight_requires_native_python():
    with pytest.raises(SystemExit):
        fifo.main(["--mode", "preflight"])


# ----------------------------------------------------------------------
# execution CLI: dependency gate, phases, geometry adapter
# ----------------------------------------------------------------------
import optimus_lmdeploy_cli as cli  # noqa: E402


def test_run_mode_requires_an_explicit_optimus_source(tmp_path, capsys):
    rc = cli.main(["--mode", "run", "--gpu", "1", "--allow-gpu",
                   "--output", str(tmp_path / "out.json")])
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    assert "--optimus-source" in payload["error"]
    assert not (tmp_path / "out.json").exists()


def test_run_mode_stops_on_controller_mismatch_before_anything_else(tmp_path, capsys):
    """A tree that cannot be verified must stop the run before the engine."""
    rc = cli.main(["--mode", "run", "--gpu", "1", "--allow-gpu",
                   "--optimus-source", str(tmp_path),
                   "--output", str(tmp_path / "out.json")])
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    assert payload["stage"] == "pre_engine"
    assert "controller verification failed" in payload["error"]
    assert not (tmp_path / "out.json").exists()


def test_run_mode_reports_missing_dependencies_instead_of_failing(
    tmp_path, capsys, monkeypatch
):
    import optimus_row_check

    monkeypatch.setattr(
        optimus_row_check, "verify_loaded_controller", lambda source, controls=None: {}
    )
    rc = cli.main(["--mode", "run", "--gpu", "1", "--allow-gpu",
                   "--optimus-source", str(tmp_path),
                   "--output", str(tmp_path / "out.json")])
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "blocked"
    names = {item["name"] for item in payload["missing_dependencies"]}
    assert "--model-path" in names and "--corpus" in names
    assert not (tmp_path / "out.json").exists()


def test_run_mode_still_refuses_a_reserved_gpu(capsys):
    rc = cli.main(["--mode", "run", "--gpu", "0", "--allow-gpu",
                   "--model-path", "/x", "--corpus", "/x", "--output", "/tmp/never"])
    assert rc == 2
    assert "reserved" in capsys.readouterr().out


def test_dependency_gate_separates_present_from_missing(tmp_path):
    corpus = tmp_path / "samples.json"
    corpus.write_text("{}")
    gate = cli.check_dependencies(model_path=None, corpus=corpus)
    assert gate["ready"] is False
    missing = {m["name"] for m in gate["missing"]}
    assert "--model-path" in missing
    assert "--corpus" not in missing


def test_geometry_adapter_forwards_the_shared_helper():
    class Split:
        prompt_rows = 4

    class Helper:
        @staticmethod
        def read_initial_prefill(seq, prompt, *, masked, unmasked):
            assert prompt == (1, 2, 3, 4, 5)
            return Split()

    geometry = cli.build_prefill_geometry(
        Helper, prompt_lookup={1: (1, 2, 3, 4, 5)}.get
    )
    encoder_rows, _, exact = geometry(0, [FakeSeq(0, 1)], object())
    assert encoder_rows == 4 and exact is True


def test_geometry_adapter_is_inexact_when_the_helper_rejects():
    class Helper:
        @staticmethod
        def read_initial_prefill(*args, **kwargs):
            raise ValueError("not a fresh prefill")

    geometry = cli.build_prefill_geometry(Helper, prompt_lookup={1: (1,)}.get)
    encoder_rows, _, exact = geometry(0, [FakeSeq(0, 1)], object())
    assert encoder_rows == 0 and exact is False


def test_phase_reset_clears_every_counter():
    engine = FakeEngine(steps={1: 1})
    runner, _ = _run(engine, _plan(1), batch_size=1)
    assert runner.forward_tap.records
    cli._reset(runner)
    assert runner.forward_tap.records == []
    assert runner.forward_tap.model_calls == 0
    assert runner.batch_tap.records == []
    assert runner.admission_tap.calls == []
    assert runner.unmask_tap.forward_steps == 0


# ----------------------------------------------------------------------
# time windows + per-phase seed binding
# ----------------------------------------------------------------------
def _seeded_plan(count, base=1000):
    return [
        fifo.PlannedRequest(
            rid=f"r{i}", input_ids=(10 + i,), max_new_tokens=4, seed=base + i
        )
        for i in range(count)
    ]


def test_phase_window_binds_seeds_and_measures_wall_time():
    engine = FakeEngine(steps={1: 2})
    runner = _runner(engine, _seeded_plan(1), batch_size=1)
    runner.begin_phase("warmup")
    asyncio.run(runner.run())
    window = runner.end_phase()

    assert window["phase"] == "warmup"
    assert window["seeds"] == {"r0": 1000}
    assert window["wall_seconds"] is not None and window["wall_seconds"] >= 0
    # decoder F counts real decoder executions (prefill + 2 decodes here)
    assert window["decoder_forwards"] == 3
    assert window["forwards"] == 3
    assert window["decoder_forwards"] == len(runner.build_waves())


def test_phase_window_counts_decoder_rows_not_input_rows():
    engine = FakeEngine(steps={1: 1})
    engine.inputs_maker.padded_to = 256
    engine.model_agent.decoder_rows_by_phase["decode"] = 64
    runner = _runner(engine, _seeded_plan(1), batch_size=1)
    runner.begin_phase("measurement")
    asyncio.run(runner.run())
    window = runner.end_phase()
    decode_waves = [w for w in runner.build_waves() if not w["is_prefill"]]
    assert window["decoder_rows"] == sum(w["q"] for w in runner.build_waves())
    assert decode_waves and decode_waves[0]["q"] == 64
    assert decode_waves[0]["input_rows"] == 256


def test_phase_window_m2t_sums_every_forward():
    engine = FakeEngine(
        steps={1: 2},
        plan={1: {"decode": [("unmask", 2), ("unmask", 3)]}},
    )
    runner = _runner(engine, _seeded_plan(1), batch_size=1)
    runner.begin_phase("measurement")
    asyncio.run(runner.run())
    window = runner.end_phase()
    assert window["m2t_total"] == 5            # 2 + 3, one native output each


def test_two_phases_do_not_leak_into_each_other():
    """Each phase gets its own runner and its own window (same as the CLI)."""
    first_engine = FakeEngine(steps={1: 1})
    first_runner = _runner(first_engine, _seeded_plan(1), batch_size=1)
    first_runner.begin_phase("warmup")
    asyncio.run(first_runner.run())
    first = first_runner.end_phase()

    second_engine = FakeEngine(steps={1: 1})
    second_runner = _runner(second_engine, _seeded_plan(1), batch_size=1)
    second_runner.begin_phase("measurement")
    asyncio.run(second_runner.run())
    second = second_runner.end_phase()

    assert first["phase"] == "warmup"
    assert second["phase"] == "measurement"
    assert first["decoder_forwards"] == second["decoder_forwards"] == 2
    # the measurement window only ever reports its own forwards
    assert second["forwards"] == 2


def test_reset_counters_clears_phase_scoped_observations():
    engine = FakeEngine(steps={1: 1})
    runner = _runner(engine, _seeded_plan(1), batch_size=1)
    runner.begin_phase("warmup")
    asyncio.run(runner.run())
    runner.end_phase()
    runner.reset_counters()
    assert runner.forward_tap.records == []
    assert runner.forward_tap.decoder_by_forward == {}
    assert runner.forward_tap.encoder_only_forwards == 0
    assert runner.batch_tap.records == []


# ----------------------------------------------------------------------
# frozen contract inputs: raw ids only, never re-rendered
# ----------------------------------------------------------------------
def test_cli_source_never_renders_or_uses_the_lmdeploy_tokenizer():
    source = Path(cli.__file__).read_text()
    assert "lmdeploy.tokenizer" not in source
    assert "load_extension90_snapshot" not in source
    assert "build_fifo_contract" not in source
    assert "load_frozen_contract(args.corpus, args.model_path, args.batch_size)" in source


def test_dependency_gate_requires_load_frozen_contract(tmp_path, monkeypatch):
    corpus = tmp_path / "samples.json"
    corpus.write_text("{}")
    fake = type(sys)("qualify_inputs")      # importable, no loader
    monkeypatch.setitem(sys.modules, "qualify_inputs", fake)
    gate = cli.check_dependencies(model_path=str(tmp_path), corpus=corpus)
    names = {m["name"] for m in gate["missing"]}
    assert "qualify_inputs.load_frozen_contract" in names


def test_dependency_gate_accepts_a_present_loader(tmp_path, monkeypatch):
    corpus = tmp_path / "samples.json"
    corpus.write_text("{}")
    fake = type(sys)("qualify_inputs")
    fake.load_frozen_contract = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "qualify_inputs", fake)
    gate = cli.check_dependencies(model_path=str(tmp_path), corpus=corpus)
    assert "qualify_inputs.load_frozen_contract" in gate["present"]


class _RecordingInstance:
    def __init__(self):
        self.seen = []

    async def async_stream_infer(self, session_id, input_ids, gen_config=None):
        self.seen.append((session_id, list(input_ids)))
        yield FakeOutput("FINISH")


class _RunPhaseEngine:
    def __init__(self):
        self.instance = _RecordingInstance()
        self.inputs_maker = FakeInputsMaker()
        self.inputs_maker.model_agent_strategy = SimpleNamespace(make_stopping_criteria=lambda seqs: None)
        self.model_agent = _FakeModelAgent()
        self.strategy = FakeStrategy({})
        self.scheduler = FakeScheduler()

    def create_instance(self):
        return self.instance


def test_run_phase_submits_the_frozen_raw_ids_unchanged():
    engine = _RunPhaseEngine()
    frozen = (11, 12, 13, 21, 22)
    request = fifo.PlannedRequest(
        rid="r0", input_ids=frozen, max_new_tokens=4, seed=7
    )
    snapshot = cli.run_phase(
        engine,
        [request],
        batch_size=1,
        phase="measurement",
        inputs_maker_module=engine.inputs_maker,
        model_agent_module=engine.model_agent,
        gen_config_factory=_gen_config,
    )
    assert engine.instance.seen == [(1, list(frozen))]
    assert snapshot["seeds"] == {"r0": 7}
    assert snapshot["phase"] == "measurement"
    assert "window" in snapshot


def test_native_engine_and_both_phases_share_loop_and_live_maker():
    maker = FakeInputsMaker()
    released = []
    mount = SimpleNamespace(live_inputs_maker=None, uninstall=lambda: released.append(True))
    manager = SimpleNamespace()
    loops = []

    async def engine_loop():
        loops.append(asyncio.get_running_loop())
        mount.live_inputs_maker = maker
        await asyncio.Event().wait()

    def start():
        manager._loop_task = asyncio.create_task(engine_loop())

    engine = SimpleNamespace(req_manager=manager, start=start, stop=lambda: manager._loop_task.cancel())
    async def phase():
        loops.append(asyncio.get_running_loop())
        assert not manager._loop_task.done()

    with cli.native_phase_loop(engine, mount) as kw:
        assert kw["inputs_maker_module"] is maker
        for _ in range(2):
            kw["run_coroutine"](phase())
    assert loops[0] is loops[1] is loops[2]
    assert released == [True] and manager._loop_task.cancelled()


# ----------------------------------------------------------------------
# controller verification: pre-engine and first decoder callback
# ----------------------------------------------------------------------
def _verifier(calls, fail=False):
    def verify(source, controls=None):
        calls.append((Path(str(source)).name, str(controls)))
        if fail:
            raise ValueError("non-native Optimus sequence.py: deadbeef")
        return {"lmdeploy.pytorch.strategies.dllm.sequence": {"path": "x", "sha256": "y"}}

    return verify


def test_controller_is_verified_before_the_engine_is_created(tmp_path):
    calls = []
    tap = fifo.ModelForwardTap(
        optimus_source=tmp_path, controls=tmp_path / "controls.json",
        verify_controller=_verifier(calls),
    )
    record = tap.check_controller("pre_engine")
    assert record["status"] == "ok"
    assert record["stage"] == "pre_engine"
    assert calls and calls[0][0] == tmp_path.name


def test_controller_is_reverified_at_the_first_decoder_callback(tmp_path):
    calls = []
    tap = fifo.ModelForwardTap(
        optimus_source=tmp_path, verify_controller=_verifier(calls)
    )
    tap.check_controller("pre_engine")
    assert len(calls) == 1
    assert tap.controller_check["stages"]["pre_engine"]["stage"] == "pre_engine"

    tap._current_index = 0
    tap.report_decoder(fifo.DecoderStep(phase="decode", decoder_rows=8))
    # the second call happens at the first real decoder callback
    assert len(calls) == 2
    assert tap.controller_check["stages"]["first_decoder"]["stage"] == "first_decoder"
    assert set(tap.controller_check["stages"]) == {"pre_engine", "first_decoder"}


def test_first_decoder_callback_verifies_when_pre_engine_did_not():
    calls = []
    tap = fifo.ModelForwardTap(optimus_source="/tmp/x", verify_controller=_verifier(calls))
    tap._current_index = 0
    tap.report_decoder(fifo.DecoderStep(phase="prefill", decoder_rows=4))
    assert len(calls) == 1
    assert tap.controller_check["stages"]["first_decoder"]["stage"] == "first_decoder"


def test_controller_mismatch_stops_the_run_at_pre_engine(tmp_path):
    tap = fifo.ModelForwardTap(
        optimus_source=tmp_path, verify_controller=_verifier([], fail=True)
    )
    with pytest.raises(fifo.NativeFifoUnavailable) as excinfo:
        tap.check_controller("pre_engine")
    assert "controller verification failed" in str(excinfo.value)
    assert tap.controller_check["status"] == "failed"
    assert "non-native Optimus" in tap.controller_check["stages"]["pre_engine"]["error"]


def test_controller_mismatch_stops_at_first_decoder_callback(tmp_path):
    calls = []
    tap = fifo.ModelForwardTap(
        optimus_source=tmp_path, verify_controller=_verifier(calls, fail=True)
    )
    tap._current_index = 0
    with pytest.raises(fifo.NativeFifoUnavailable):
        tap.report_decoder(fifo.DecoderStep(phase="decode", decoder_rows=8))


def test_verification_is_required_once_a_source_is_given():
    tap = fifo.ModelForwardTap(optimus_source="/tmp/x", verify_controller=_verifier([]))
    assert tap.require_controller is True


def test_no_source_means_no_verification_for_plain_unit_runs():
    tap = fifo.ModelForwardTap()
    assert tap.require_controller is False
    assert tap.check_controller("pre_engine")["status"] == "not_required"


def test_required_but_missing_source_fails_closed():
    tap = fifo.ModelForwardTap(require_controller=True)
    with pytest.raises(fifo.NativeFifoUnavailable) as excinfo:
        tap.check_controller("pre_engine")
    assert "explicit Optimus source" in str(excinfo.value)


def test_runner_records_the_controller_check_in_its_snapshot(tmp_path):
    calls = []
    engine = FakeEngine(steps={1: 1})
    runner = fifo.NativeOptimusFifoRunner(
        engine.instance,
        _plan(1),
        batch_size=1,
        inputs_maker=engine.inputs_maker,
        model_agent_module=engine.model_agent,
        strategy=engine.strategy,
        scheduler=engine.scheduler,
        gen_config_factory=_gen_config,
        optimus_source=tmp_path,
        forward_tap=fifo.ModelForwardTap(
            optimus_source=tmp_path, verify_controller=_verifier(calls)
        ),
    )
    engine.model_agent.tap = runner.forward_tap
    snapshot = asyncio.run(runner.run())
    assert snapshot["hooks"]["controller_check"]["status"] == "ok"
    assert (
        snapshot["hooks"]["controller_check"]["stages"]["first_decoder"]["stage"]
        == "first_decoder"
    )
    assert len(calls) == 1


def test_runner_verify_before_engine_is_the_explicit_call_site(tmp_path):
    calls = []
    runner = fifo.NativeOptimusFifoRunner(
        object(), _plan(1), batch_size=1,
        forward_tap=fifo.ModelForwardTap(
            optimus_source=tmp_path, verify_controller=_verifier(calls)
        ),
    )
    record = runner.verify_before_engine()
    assert record["status"] == "ok" and record["stage"] == "pre_engine"


# ----------------------------------------------------------------------
# Gemma-config engine construction
# ----------------------------------------------------------------------
class _FakeGemmaConfig:
    BLOCK = 256

    def __init__(self):
        self.install_calls = []
        self.policy_calls = []
        self.engine_calls = []

    def install(self, *, adapter_class=None, adapter_file=None):
        self.install_calls.append(adapter_class)
        return object()

    class Policy:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.logical_blocks = 7

    def engine_config(self, policy, **kwargs):
        self.policy_calls.append(policy.kwargs)
        self.engine_calls.append(kwargs)
        cfg = SimpleNamespace(
            max_batch_size=policy.kwargs.get("max_batches"),
            dllm_block_length=256, dllm_unmasking_strategy=kwargs.get("dllm_unmasking_strategy"),
            dllm_chunked_decode_enabled=kwargs.get("dllm_chunked_decode_enabled"),
            dllm_chunk_size=kwargs.get("dllm_chunk_size"),
            dllm_chunked_decode_use_scheduler=kwargs.get("dllm_chunked_decode_use_scheduler"),
            block_size=32, session_len=1024, num_gpu_blocks=7, max_prefill_token_num=4096,
            cache_block_seq_len=None,
        )
        return cfg


def test_engine_is_built_through_install_and_engine_config(monkeypatch):
    fake = _FakeGemmaConfig()
    calls = {}

    class FakeEngine:
        @staticmethod
        def from_pretrained(model_path, engine_config=None):
            calls["model_path"] = model_path
            calls["config"] = engine_config
            return object()

    engine, cfg, mount, installation = fifo.build_native_engine(
        "/ckpt",
        batch_size=8,
        gemma_config=fake,
        adapter_class=object(),
        engine_factory=FakeEngine,
    )
    assert fake.install_calls and fake.install_calls[0] is not None
    assert fake.policy_calls[0]["max_batches"] == 8
    assert fake.policy_calls[0]["cache_owner"] == "hf"
    assert cfg.dllm_block_length == 256
    assert cfg.dllm_chunked_decode_use_scheduler is True
    assert cfg.dllm_unmasking_strategy == "low_confidence_dynamic"
    assert calls["model_path"] == "/ckpt"
    assert mount is None


def test_engine_build_rejects_a_block_length_that_is_not_the_gemma_block():
    with pytest.raises(fifo.NativeFifoUnavailable):
        fifo.build_native_engine(
            "/ckpt", batch_size=4, block_length=128, gemma_config=_FakeGemmaConfig(),
            adapter_class=object(),
        )


def test_native_dllm_kwargs_never_carry_bounded_policy_keys():
    kwargs = fifo.native_dllm_kwargs(256, 256)
    bounded = {"max_batch_size", "session_len", "block_size", "num_gpu_blocks",
               "num_cpu_blocks", "dllm_block_length", "eager_mode",
               "max_prefill_token_num", "cache_block_seq_len"}
    assert not (set(kwargs) & bounded)


# ----------------------------------------------------------------------
# smoke mode: isolated, non-formal
# ----------------------------------------------------------------------
def test_smoke_output_is_physically_separate(tmp_path):
    formal = tmp_path / "result.json"
    target = cli.assert_smoke_isolated(formal)
    assert target != formal
    assert target.parent != formal.parent or target.name != formal.name
    assert ".smoke" in str(target)


def test_smoke_requests_take_the_first_n_and_cap_tokens():
    class Req:
        def __init__(self, rid, tokens):
            self.rid = rid
            self.input_ids = (1, 2)
            self.max_new_tokens = tokens
            self.seed = 42

    contract = SimpleNamespace(
        measurement_requests=[Req("a", 64), Req("b", 900), Req("c", 32), Req("d", 16)]
    )
    picked = cli.smoke_requests(contract, 2)
    assert [r.rid for r in picked] == ["a", "b"]
    assert picked[1].max_new_tokens == 512      # capped, not 900
    assert all(r.seed == 42 for r in picked)    # seeds untouched


def test_smoke_mode_is_not_a_formal_result(tmp_path, capsys):
    rc = cli.main(["--mode", "smoke", "--gpu", "1", "--output", str(tmp_path / "r.json")])
    assert rc == 2          # needs --allow-gpu first
    payload = json.loads(capsys.readouterr().out)
    assert "smoke" in payload["error"]


# ----------------------------------------------------------------------
# engine lifecycle glue: bound per phase, never encoder-only by default
# ----------------------------------------------------------------------
class _FakeBridge:
    def __init__(self):
        self.glue_calls = []
        self.attached = []

    def bind_engine_glue(self, glue):
        self.glue_calls.append(glue)

    def attach(self, forward_tap):
        self.attached.append(forward_tap)


class _FakeGlue:
    instances = []

    def __init__(self, bridge, *, prompt_by_session=None, seed_by_session=None):
        self.bridge = bridge
        self.prompt_by_session = prompt_by_session
        self.seed_by_session = seed_by_session
        self.bound_runner = None
        self.attached_tap = None
        self.prefill_events = []
        self.unmask_tap = SimpleNamespace(unmask_events=[], commit_events=[])
        _FakeGlue.instances.append(self)

    def bind_runner(self, runner):
        self.bound_runner = runner
        runner.batch_tap = fifo.ModelBatchTap()
        runner.unmask_tap = SimpleNamespace(
            install=lambda strategy: None, uninstall=lambda: None,
            forward_steps=0, prefill_steps=0, prompt_only_steps=0, errors=[],
        )
        self.bridge.bind_engine_glue(self)

    def attach_forward_tap(self, forward_tap):
        self.attached_tap = forward_tap
        self.bridge.attach(forward_tap)


def _install_fake_glue(monkeypatch):
    """Inject a stub module: the real glue imports numpy, unavailable here."""
    fake = type(sys)("optimus_engine_glue")
    fake.EngineLifecycleGlue = _FakeGlue
    monkeypatch.setitem(sys.modules, "optimus_engine_glue", fake)
    _FakeGlue.instances = []


def test_run_phase_binds_the_lifecycle_glue(monkeypatch):
    _install_fake_glue(monkeypatch)

    engine = _RunPhaseEngine()
    bridge = _FakeBridge()
    request = fifo.PlannedRequest(
        rid="r0", input_ids=(11, 12), max_new_tokens=4, seed=99
    )
    snapshot = cli.run_phase(
        engine, [request], batch_size=1, phase="smoke",
        inputs_maker_module=engine.inputs_maker,
        model_agent_module=engine.model_agent,
        gen_config_factory=_gen_config,
        bridge=bridge,
    )

    glue = _FakeGlue.instances[-1]
    assert bridge.glue_calls == [glue]              # bind_engine_glue called
    assert bridge.attached and bridge.attached[-1] is glue.attached_tap
    assert glue.seed_by_session(1) == 99
    assert glue.prompt_by_session(1) == (11, 12)
    assert snapshot["lifecycle_glue"]["status"] == "bound"


def test_each_phase_gets_a_fresh_glue(monkeypatch):
    _install_fake_glue(monkeypatch)
    bridge = _FakeBridge()
    request = fifo.PlannedRequest(rid="r0", input_ids=(1,), max_new_tokens=4, seed=7)

    for phase in ("warmup", "measurement"):
        engine = _RunPhaseEngine()
        cli.run_phase(
            engine, [request], batch_size=1, phase=phase,
            inputs_maker_module=engine.inputs_maker,
            model_agent_module=engine.model_agent,
            gen_config_factory=_gen_config,
            bridge=bridge,
        )
    assert len(_FakeGlue.instances) == 2
    first, second = _FakeGlue.instances
    assert first is not second                      # session/seed state resets


def test_run_phase_without_a_bridge_does_not_bind_a_glue(monkeypatch):
    _install_fake_glue(monkeypatch)
    engine = _RunPhaseEngine()
    snapshot = cli.run_phase(
        engine, [fifo.PlannedRequest(rid="r0", input_ids=(1,), max_new_tokens=2)],
        batch_size=1, phase="measurement",
        inputs_maker_module=engine.inputs_maker,
        model_agent_module=engine.model_agent,
        gen_config_factory=_gen_config,
    )
    assert _FakeGlue.instances == []
    assert snapshot["lifecycle_glue"] == {"status": "absent"}


class _GraphRunner:
    """Mirrors backends/graph_runner.GraphRunner: the real model lives on .model."""

    def __init__(self, model):
        self.model = model


def _engine_with(patched_model):
    agent = SimpleNamespace(patched_model=patched_model)
    return SimpleNamespace(executor=SimpleNamespace(model_agent=agent))


def test_bridge_resolution_unwraps_the_graph_runner_to_the_live_instance():
    bridge = _FakeBridge()
    engine = _engine_with(_GraphRunner(bridge))
    found, reason, trail = cli.resolve_engine_bridge(engine)
    assert found is bridge and reason == "ok"
    paths = [step["path"] for step in trail]
    assert paths[0] == "engine.executor.model_agent.patched_model"
    assert paths[1] == "engine.executor.model_agent.patched_model.model"


def test_bridge_resolution_accepts_the_model_instance_directly():
    bridge = _FakeBridge()
    found, reason, _ = cli.resolve_engine_bridge(_engine_with(bridge))
    assert found is bridge and reason == "ok"


def test_adapter_class_is_rejected_as_a_type_false_positive():
    """Installation.adapter_class is a class; binding it would hit the class."""

    class BridgeClass:
        bound = []

        @classmethod
        def bind_engine_glue(cls, glue):
            BridgeClass.bound.append(glue)

    installation = SimpleNamespace(adapter_class=BridgeClass)
    engine = _engine_with(None)
    found, reason, trail = cli.resolve_engine_bridge(engine, installation)
    assert found is None
    assert "no live bridge instance" in reason
    class_step = [s for s in trail if s["path"] == "installation.adapter_class"]
    assert class_step and class_step[0]["accepted"] is False
    assert "is a class" in class_step[0]["reason"]
    assert BridgeClass.bound == []          # never bound


def test_a_class_with_the_method_is_rejected_even_as_patched_model():
    class BridgeClass:
        @classmethod
        def bind_engine_glue(cls, glue):
            raise AssertionError("must never be called")

    found, reason, trail = cli.resolve_engine_bridge(_engine_with(BridgeClass))
    assert found is None
    assert trail[0]["accepted"] is False
    assert "is a class" in trail[0]["reason"]


def test_an_instance_without_the_method_is_rejected():
    found, reason, trail = cli.resolve_engine_bridge(_engine_with(object()))
    assert found is None
    assert "no callable bind_engine_glue" in trail[0]["reason"]


def test_missing_executor_is_reported_without_crashing():
    found, reason, trail = cli.resolve_engine_bridge(SimpleNamespace())
    assert found is None and trail == []




# ----------------------------------------------------------------------
# real delivery + timing + summarisable result
# ----------------------------------------------------------------------
class _StreamEngine:
    """Yields cumulative-style SUCCESS chunks then FINISH, like the native API."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.seen = []

    async def async_stream_infer(self, session_id, input_ids, gen_config=None):
        self.seen.append((session_id, list(input_ids)))
        for chunk in self.outputs.get(session_id, []):
            yield FakeOutput2("SUCCESS", chunk)
        yield FakeOutput2("FINISH", [])


class FakeOutput2:
    def __init__(self, name, token_ids):
        class _S:
            def __init__(self, v):
                self.name = v

        self.status = _S(name)
        self.token_ids = list(token_ids)


def test_incremental_chunks_are_accumulated_into_the_full_output():
    assert fifo.accumulate_stream([[1], [2, 3], [4]]) == [1, 2, 3, 4]


def test_repeated_prefix_delta_is_not_misread_as_cumulative():
    """engine_instance slices token_ids[output_offset:]; deltas stay deltas.

    The second chunk coincidentally extends the first exactly like a cumulative
    payload would, which is what the old heuristic got wrong.
    """
    assert fifo.accumulate_stream([[5], [5, 6]]) == [5, 5, 6]
    assert fifo.accumulate_stream([[7], [7], [7]]) == [7, 7, 7]


def test_cumulative_mode_is_only_used_when_explicitly_requested():
    assert fifo.accumulate_stream([[1], [1, 2], [1, 2, 3]], mode="cumulative") == [
        1, 2, 3
    ]


def test_cumulative_mode_refuses_a_non_prefix_stream():
    with pytest.raises(fifo.TapContractError):
        fifo.accumulate_stream([[1], [1, 2], [9, 9, 9]], mode="cumulative")


def test_unknown_stream_mode_is_refused():
    with pytest.raises(fifo.TapContractError):
        fifo.accumulate_stream([[1]], mode="guess")


def test_delivery_row_records_output_eos_and_timings():
    plan = [fifo.PlannedRequest(rid="r0", input_ids=(5, 6), max_new_tokens=8, seed=3)]
    engine = _StreamEngine({1: [[11], [12, 13]]})
    runner = fifo.NativeOptimusFifoRunner(
        engine, plan, batch_size=1, gen_config_factory=_gen_config
    )
    snapshot = asyncio.run(runner.run())
    row = snapshot["requests"][0]
    assert row["output_ids"] == [11, 12, 13]
    assert row["output_tokens"] == 3
    assert row["finish_reason"] == "eos"
    assert row["cap_hit"] is False
    assert row["stream_semantics"] == "incremental"
    assert row["arrival_ns"] is not None and row["finish_ns"] >= row["arrival_ns"]
    assert row["latency_seconds"] is not None


def test_cap_reached_is_reported_as_length_stop():
    plan = [fifo.PlannedRequest(rid="r0", input_ids=(5,), max_new_tokens=3)]
    engine = _StreamEngine({1: [[7], [8], [9]]})
    runner = fifo.NativeOptimusFifoRunner(
        engine, plan, batch_size=1, gen_config_factory=_gen_config
    )
    row = asyncio.run(runner.run())["requests"][0]
    assert row["output_tokens"] == 3
    assert row["finish_reason"] == "length"
    assert row["cap_hit"] is True


def test_phase_clock_stops_at_the_last_completion_not_at_snapshot():
    engine = FakeEngine(steps={1: 1})
    runner = _runner(engine, _seeded_plan(1), batch_size=1)
    runner.begin_phase("measurement")
    asyncio.run(runner.run())
    completions = [a.finish_ns for a in runner._admissions.values()]
    window = runner.end_phase()
    assert window["wall_seconds"] is not None
    # window end is the last real completion, not "now" after reconcile
    last = runner.phase_windows[-1]
    assert last.ended_ns is not None
    assert last.ended_ns <= max(completions) or last.ended_ns == runner.run_finished_ns


# ----------------------------------------------------------------------
# the formal path produces a result summarize_fifo_result accepts
# ----------------------------------------------------------------------
def _tiny_contract():
    """Minimal stand-in with the attributes summarize_fifo_result reads."""
    import fifo_contract as fc

    reqs = [
        fc.FifoRequest(
            rid=f"r{i}", phase="measurement", ordinal=i, task_index=i,
            dataset="d", task_id=f"t{i}", prompt="p", input_ids=(1, 2),
            input_ids_sha256="x", prompt_sha256="y", seed=10 + i,
            max_new_tokens=8, template_kind="k",
        )
        for i in range(2)
    ]
    warm = [
        fc.FifoRequest(
            rid=f"w{i}", phase="warmup", ordinal=i, task_index=i,
            dataset="d", task_id=f"t{i}", prompt="p", input_ids=(1, 2),
            input_ids_sha256="x", prompt_sha256="y", seed=1,
            max_new_tokens=8, template_kind="k",
        )
        for i in range(2)
    ]
    contract = fc.FifoContract.__new__(fc.FifoContract)
    object.__setattr__(contract, "batch_size", 2)
    object.__setattr__(contract, "measurement_requests", reqs)
    object.__setattr__(contract, "warmup_requests", warm)
    object.__setattr__(contract, "generation_cap", 512)
    object.__setattr__(contract, "contract_sha256", "deadbeef")
    object.__setattr__(contract, "warmup_input_sha256", "w")
    object.__setattr__(contract, "measurement_input_sha256", "m")
    object.__setattr__(contract, "cohort", "extension90")
    object.__setattr__(contract, "workload_seed", 1)
    object.__setattr__(contract, "schema", "gemma-serving-fifo-contract-v2")
    return contract


def test_real_phase_output_is_accepted_by_summarize_fifo_result():
    contract = _tiny_contract()
    engine = FakeEngine(steps={1: 1, 2: 1}, plan={
        1: {"decode": [("unmask", 2)]}, 2: {"decode": [("unmask", 1)]},
    })
    runner = _runner(engine, _seeded_plan(2), batch_size=2)
    runner.begin_phase("measurement")
    snapshot = asyncio.run(runner.run())
    window = runner.end_phase()

    warm_engine = FakeEngine(steps={1: 1, 2: 1})
    warm_plan = [
        fifo.PlannedRequest(rid=r.rid, input_ids=(1, 2), max_new_tokens=8, seed=1)
        for r in contract.warmup_requests
    ]
    warm_runner = _runner(warm_engine, warm_plan, batch_size=2)
    warm_runner.begin_phase("warmup")
    asyncio.run(warm_runner.run())
    warm_runner.end_phase()

    import fifo_contract as fc

    # the same summariser the CLI calls, no synthetic short-circuit
    summary = fc.summarize_fifo_result(
        contract,
        {
            "status": "complete",
            "batch_size": 2,
            "contract_sha256": contract.contract_sha256,
            "started_monotonic_ns": window["started_ns"],
            "finished_monotonic_ns": window["ended_ns"],
            "warmup": warm_runner.phase_receipt("warmup"),
            "waves": snapshot["waves"],
            "requests": snapshot["requests"],
        },
    )
    assert summary["accepted"] is True
    assert summary["status"] == "accepted"
    assert summary["measurement_count"] == 2
    assert summary["decoder_forward_count"] >= 1
    assert summary["physical_decoder_q"]["total"] > 0
    assert summary["output_ledger"]["committed_tokens"] >= 2


# ----------------------------------------------------------------------
# FINISH semantics, special-id filtering, seed plumbing
# ----------------------------------------------------------------------
class _NoFinishEngine:
    async def async_stream_infer(self, session_id, input_ids, gen_config=None):
        yield FakeOutput2("SUCCESS", [1])
        yield FakeOutput2("SUCCESS", [2])


def test_stream_without_finish_is_an_error_not_a_length_stop():
    plan = [fifo.PlannedRequest(rid="r0", input_ids=(1,), max_new_tokens=8)]
    runner = fifo.NativeOptimusFifoRunner(
        _NoFinishEngine(), plan, batch_size=1, gen_config_factory=_gen_config
    )
    snapshot = asyncio.run(runner.run())
    row = snapshot["requests"][0]
    assert row["finish_reason"] is None
    assert "without FINISH" in (row["error"] or "")
    assert row["cap_hit"] is False


def test_special_ids_are_excluded_from_delivery_but_kept_raw():
    plan = [fifo.PlannedRequest(rid="r0", input_ids=(1,), max_new_tokens=8)]
    engine = _StreamEngine({1: [[11], [2, 12], [1, 13]]})
    runner = fifo.NativeOptimusFifoRunner(
        engine, plan, batch_size=1, gen_config_factory=_gen_config,
        special_ids=(1, 2),
    )
    row = asyncio.run(runner.run())["requests"][0]
    assert row["output_ids"] == [11, 12, 13]          # delivered only
    assert row["output_tokens"] == 3
    assert row["raw_output_ids"] == [11, 2, 12, 1, 13]
    assert row["raw_output_tokens"] == 5
    assert row["special_filtered"] is True
    assert row["finish_reason"] == "eos"


def test_tokens_are_not_counted_as_special_when_no_filter_is_configured():
    plan = [fifo.PlannedRequest(rid="r0", input_ids=(1,), max_new_tokens=8)]
    engine = _StreamEngine({1: [[1], [2]]})
    runner = fifo.NativeOptimusFifoRunner(
        engine, plan, batch_size=1, gen_config_factory=_gen_config
    )
    row = asyncio.run(runner.run())["requests"][0]
    assert row["special_filtered"] is False
    assert row["output_tokens"] == 2


def test_cap_stop_with_special_tokens_is_flagged_when_counts_disagree():
    plan = [fifo.PlannedRequest(rid="r0", input_ids=(1,), max_new_tokens=3)]
    engine = _StreamEngine({1: [[9], [1], [8]]})
    runner = fifo.NativeOptimusFifoRunner(
        engine, plan, batch_size=1, gen_config_factory=_gen_config,
        special_ids=(1,),
    )
    row = asyncio.run(runner.run())["requests"][0]
    assert row["finish_reason"] == "length"
    assert row["raw_output_tokens"] == 3
    assert row["output_tokens"] == 2
    # stop basis validated: the raw stream hit the cap exactly
    assert row["cap_exact"] is True
    assert row["delivery_audit"]["special_removed"] == [1]


def test_request_seed_reaches_the_generation_config(monkeypatch):
    captured = {}

    class FakeGenConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class GenConfigModule:
        GenerationConfig = FakeGenConfig

    import sys as _sys

    monkeypatch.setitem(_sys.modules, "lmdeploy.messages", GenConfigModule)
    runner = fifo.NativeOptimusFifoRunner(object(), _plan(1), batch_size=1)
    runner._gen_config(fifo.PlannedRequest(
        rid="r0", input_ids=(1,), max_new_tokens=16, seed=4242
    ))
    assert captured["random_seed"] == 4242
    assert captured["max_new_tokens"] == 16


def test_missing_seed_does_not_inject_a_random_seed():
    captured = {}

    class FakeGenConfig:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class GenConfigModule:
        GenerationConfig = FakeGenConfig

    import sys as _sys
    _sys.modules["lmdeploy.messages"] = GenConfigModule
    try:
        runner = fifo.NativeOptimusFifoRunner(object(), _plan(1), batch_size=1)
        runner._gen_config(fifo.PlannedRequest(
            rid="r0", input_ids=(1,), max_new_tokens=4
        ))
        assert "random_seed" not in captured
    finally:
        _sys.modules.pop("lmdeploy.messages", None)


# ----------------------------------------------------------------------
# special-id resolution + delivery audit at the measurement point
# ----------------------------------------------------------------------
def test_special_ids_come_from_the_contract_when_declared():
    contract = SimpleNamespace(special_ids=[2, 1])
    ids, source = cli.resolve_special_ids("/ckpt", contract)
    assert ids == (2, 1)          # exact installed list, not sorted/deduped
    assert source == "contract.special_ids"


def test_special_ids_fall_back_to_the_installed_tokenizer():
    class Tok:
        all_special_ids = [8, 0]

    ids, source = cli.resolve_special_ids("/ckpt", None, tokenizer=Tok())
    assert ids == (8, 0)          # order preserved exactly
    assert source == "tokenizer.all_special_ids"


def test_special_ids_are_never_silently_empty():
    class Tok:
        all_special_ids = []

    with pytest.raises(fifo.NativeFifoUnavailable):
        cli.resolve_special_ids("/nope", None, tokenizer=Tok())


def test_missing_tokenizer_and_model_path_is_an_error():
    with pytest.raises(fifo.NativeFifoUnavailable):
        cli.resolve_special_ids(None, None)


def test_delivery_audit_recomputes_the_delivered_stream():
    audit = fifo.audit_delivery(raw=[11, 2, 12, 1], delivered=[11, 12], special_ids=(1, 2))
    assert audit["delivered_matches_filter"] is True
    assert audit["special_removed"] == [2, 1]
    assert audit["raw_tokens"] == 4 and audit["delivered_tokens"] == 2
    assert audit["cap_basis"] == "raw"


def test_delivery_audit_detects_a_wrong_delivered_stream():
    audit = fifo.audit_delivery(raw=[11, 2], delivered=[11, 2], special_ids=(2,))
    assert audit["delivered_matches_filter"] is False


def test_run_phase_audits_and_records_special_ids():
    plan_engine = _StreamEngine({1: [[11], [2, 12]]})
    runner = fifo.NativeOptimusFifoRunner(
        plan_engine, _plan(1), batch_size=1, gen_config_factory=_gen_config,
        special_ids=(2,),
    )
    snapshot = asyncio.run(runner.run())
    row = snapshot["requests"][0]
    assert row["output_ids"] == [11, 12]
    assert row["raw_output_ids"] == [11, 2, 12]
    assert row["delivery_audit"]["delivered_matches_filter"] is True
    assert row["delivery_audit"]["special_removed"] == [2]


def test_a_broken_filter_fails_closed_at_the_measurement_point():
    class BadRunner(fifo.NativeOptimusFifoRunner):
        pass

    engine = _StreamEngine({1: [[11]]})
    runner = BadRunner(engine, _plan(1), batch_size=1, gen_config_factory=_gen_config,
                       special_ids=(2,))
    original = fifo.audit_delivery
    fifo.audit_delivery = lambda raw, delivered, specs: {
        "raw_tokens": len(raw), "delivered_tokens": len(delivered),
        "special_removed": [], "special_ids_applied": list(specs),
        "delivered_matches_filter": False, "cap_basis": "raw",
    }
    try:
        snapshot = asyncio.run(runner.run())
    finally:
        fifo.audit_delivery = original
    row = snapshot["requests"][0]
    assert "do not match the special-id filter" in (row["error"] or "")


def test_contract_accepts_a_length_stop_when_raw_reached_the_cap():
    """Delivered non-special may be < cap while the raw stream hit it."""
    import fifo_contract as fc

    contract = _tiny_contract()
    row = {
        "rid": "r0", "phase": "measurement", "output_tokens": 2,
        "output_ids": [1, 2], "raw_output_tokens": 512,
        "raw_output_ids": [1, 2] + [7] * 510,
        "finish_reason": "length", "decoder_forwards": 1, "decoder_q": 8,
        "m2t": 1, "encoder_calls": 0, "encoder_q": 0,
    }
    rid, view = _validate(row)
    assert rid == "r0" and view["output_tokens"] == 2


def test_contract_still_rejects_a_length_stop_below_the_cap_without_raw():
    import fifo_contract as fc

    contract = _tiny_contract()
    row = {
        "rid": "r0", "phase": "measurement", "output_tokens": 2,
        "output_ids": [1, 2], "finish_reason": "length",
        "decoder_forwards": 1, "decoder_q": 8, "m2t": 1,
        "encoder_calls": 0, "encoder_q": 0,
    }
    with pytest.raises(fc.ResultRejected):
        fc._validate_request(
            contract, {"r0": contract.measurement_requests[0]},
            Counter({"r0": 1}), Counter({"r0": 8}), Counter({"r0": 1}), 0, row,
        )


# ----------------------------------------------------------------------
# cap+1 convention and forged/incorrect payload regressions
# ----------------------------------------------------------------------
def _cap_row(**over):
    row = {
        "rid": "r0", "phase": "measurement", "output_tokens": 2,
        "output_ids": [1, 2], "finish_reason": "length",
        "decoder_forwards": 1, "decoder_q": 8, "m2t": 1,
        "encoder_calls": 0, "encoder_q": 0,
        "raw_output_tokens": 512, "raw_output_ids": [1, 2] + [7] * 510,
    }
    row.update(over)
    return row


def _validate(row, *, permit_eos=False, special_ids=None):
    import fifo_contract as fc

    contract = _tiny_contract()
    object.__setattr__(contract, "generation_cap", 512)
    return fc._validate_request(
        contract, {"r0": contract.measurement_requests[0]},
        Counter({"r0": 1}), Counter({"r0": 8}), Counter({"r0": 1}), 0, row,
        special_ids=special_ids,
    )





def test_raw_carrying_row_must_supply_raw_output_ids():
    row = _cap_row()
    row.pop("raw_output_ids")
    with pytest.raises(Exception) as excinfo:
        _validate(row, permit_eos=False)
    assert "raw token count disagrees with raw_output_ids" in str(excinfo.value)


def test_raw_stream_may_not_exceed_the_frozen_cap_at_all():
    row = _cap_row(raw_output_tokens=513, raw_output_ids=[1, 2] + [7] * 511)
    with pytest.raises(Exception) as excinfo:
        _validate(row, permit_eos=False)
    assert "raw stream exceeded generation cap" in str(excinfo.value)


def test_forged_raw_count_is_rejected():
    row = _cap_row(raw_output_tokens=600, raw_output_ids=[1, 2] + [7] * 510)
    with pytest.raises(Exception) as excinfo:
        _validate(row)
    assert "raw token count disagrees with raw_output_ids" in str(excinfo.value)


def test_audit_flags_raw_tokens_that_do_not_reproduce_the_delivered_ids():
    audit = fifo.audit_delivery(raw=[11, 2, 12], delivered=[11, 12], special_ids=(2,))
    assert audit["delivered_matches_filter"] is True
    forged = fifo.audit_delivery(raw=[11, 2, 12], delivered=[11, 99], special_ids=(2,))
    assert forged["delivered_matches_filter"] is False
    assert forged["delivered_recomputed"] == [11, 12]


def test_runner_records_the_recomputed_delivery():
    engine = _StreamEngine({1: [[9], [1]]})
    runner = fifo.NativeOptimusFifoRunner(
        engine, _plan(1), batch_size=1, gen_config_factory=_gen_config,
        special_ids=(1,),
    )
    row = asyncio.run(runner.run())["requests"][0]
    assert row["delivery_audit"]["delivered_recomputed"] == [9]
    assert row["output_ids"] == [9]
    # no invented EOS evidence: a trailing special is not an EOS witness
    assert "final_eos_witnessed" not in row
    assert "final_eos_witnessed" not in row["delivery_audit"]


def test_low_level_gemma_client_stop_receipt(tmp_path):
    import optimus_lmdeploy_cli as cli
    (tmp_path / "generation_config.json").write_text('{"eos_token_id":[1,106,50]}')
    stops = cli.gemma_stop_ids(tmp_path)
    assert cli.audit_gemma_stops([{"rid": "r", "raw_output_ids": [9, 106]}], stops)[
        "streams_ending_in_eos"] == 1
    with pytest.raises(ValueError, match="past a generated EOS"):
        cli.audit_gemma_stops([{"rid": "r", "raw_output_ids": [9, 106, 1]}], stops)


def test_stop_origin_is_prompt_not_padded_canvas():
    from types import SimpleNamespace
    import torch
    from optimus_lmdeploy_cli import gemma_stop_boundary

    class Strategy:
        def make_stopping_criteria(self, seqs):
            return SimpleNamespace(output_start_pos=torch.tensor([256] * len(seqs)))

    s = Strategy()
    seq = SimpleNamespace(session_id=1, num_valid_ids=256, num_new_tokens=135)
    with gemma_stop_boundary(s, {1: range(121)}):
        assert s.make_stopping_criteria([seq]).output_start_pos.tolist() == [121]
        seq.num_new_tokens += 1
        with pytest.raises(ValueError, match="output origin"):
            s.make_stopping_criteria([seq])
    assert s.make_stopping_criteria([seq]).output_start_pos.tolist() == [256]


def test_gemma_native_commit_uses_first_generated_stop_before_length():
    from types import SimpleNamespace as NS
    import torch
    from optimus_engine_glue import gemma_commit_stops, DLLM_UNMASKED, DLLM_MASKED

    ids = torch.tensor([[106, 8, 1, 106], [5, 106, 9, 50],
                        [5, 106, 9, 50], [5, 9, 8, 106]])
    masks = torch.full_like(ids, DLLM_UNMASKED)
    masks[2, 0] = DLLM_MASKED
    outputs = NS(next_token_ids=ids, extra_outputs=NS(dllm_mask=masks),
                 stopped=torch.tensor([False, True, False, True]),
                 stop_pos=torch.tensor([0, 3, 0, 1]))
    rows = [dict(history_start=0, mask=range(12), num_valid_ids=10)]
    rows.extend(dict(history_start=16, mask=range(4), num_valid_ids=16) for _ in range(3))
    assert gemma_commit_stops(rows, outputs, 4, (1, 106, 50)) == 2
    assert outputs.stopped.tolist() == [True, True, False, True]
    assert outputs.stop_pos.tolist() == [2, 1, 0, 1]
