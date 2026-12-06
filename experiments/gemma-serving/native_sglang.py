"""Native generate coroutines rendezvousing at real SGLang decoder forwards.

Every request runs the pinned, unmodified HF generate implementation. Only the
model's decoder-forward leaf is intercepted. The parent combines full B256
canvases into one SRT ForwardBatch/ModelRunner.forward. Encoder, multinomial,
acceptance/renoise, self-conditioning, native stopping and EOS remain upstream.
This does not instantiate a FixedRequest or a Mixed-Q sampling controller.
"""
from __future__ import annotations

from contextlib import nullcontext
from queue import Queue
from threading import RLock, Thread, local
from types import SimpleNamespace

from .native_fifo import NativeResult, NativeWave
from .native_request import validate_generation_config, verify_native_runtime


class _Abort(RuntimeError):
    pass


def memory_policy(mode="v4"):
    """The executed v4 comparison is the default; bounded is unqualified."""
    if mode not in ("v4", "bounded"):
        raise ValueError("native memory mode must be v4 or bounded")
    bounded = mode == "bounded"
    return dict(
        mode=mode, experimental=bounded,
        variable_private_leases=bounded, deferred_vocabulary_projection=bounded,
        bounded_conditioning=bounded, release_borrowed_conditioning_early=bounded,
        gpu_evidence="not GPU validated" if bounded else "v4 short qualification; BS64 warmup OOM",
    )


def native_dense_receipt(rid, base, slot_base, epoch):
    """All 256 rows are recomputed; no prior canvas KV can be read as a shortcut."""
    from bdlm_serving.runtime.mixedq_gemma import GemmaRequestReceipt
    from bdlm_serving.runtime.mixedq_plan import ResidentSlot, WriteSlot

    positions = tuple(range(base, base + 256))
    return GemmaRequestReceipt(
        rid, 256, positions, base, base + 256, base, epoch,
        tuple(WriteSlot(p, slot_base + p) for p in positions),
        tuple(ResidentSlot(p, slot_base + p, epoch, read_only=True) for p in range(base)),
    )


class _Lane:
    def __init__(self, backend, request, slot):
        import torch

        self.backend, self.request, self.slot = backend, request, slot
        if backend.slots is None:
            self.slot_base, self.slot_stop = slot * backend.span, (slot + 1) * backend.span
        else:
            self.slot_base, self.slot_stop = backend.slots.acquire(
                request.rid, len(request.input_ids) + request.max_new_tokens)
        self.ready, self.reply = Queue(1), Queue(1)
        self.events, self.pending, self.previous_base = [], None, None
        self.m2t_steps = []
        self.cpu_rng = torch.Generator(device="cpu").manual_seed(request.seed).get_state()
        self.cuda_rng = torch.Generator(device=backend.model.device).manual_seed(request.seed).get_state()
        self.thread = Thread(target=self._run, name=f"native-{request.rid}", daemon=True)
        self.segment = False

    def _raise_error(self):
        if self.pending[0] == "error":
            raise self.pending[1]

    def enter(self):
        import torch

        self.backend.lock.acquire()
        self.saved_cpu = torch.random.get_rng_state()
        self.saved_cuda = torch.cuda.get_rng_state(self.backend.model.device)
        torch.random.set_rng_state(self.cpu_rng)
        torch.cuda.set_rng_state(self.cuda_rng, self.backend.model.device)
        self.segment = True

    def leave(self):
        import torch

        if self.segment:
            self.cpu_rng = torch.random.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state(self.backend.model.device)
            torch.random.set_rng_state(self.saved_cpu)
            torch.cuda.set_rng_state(self.saved_cuda, self.backend.model.device)
            self.segment = False
            self.backend.lock.release()

    def decoder(self, kwargs):
        self.events.append(("decoder", 256))
        self.leave()
        self.ready.put(("decoder", kwargs))
        answer = self.reply.get(timeout=self.backend.timeout)
        if isinstance(answer, BaseException):
            raise answer
        self.enter()
        return SimpleNamespace(logits=answer.unsqueeze(0))

    def _run(self):
        import torch

        self.backend.context.lane = self
        try:
            with torch.inference_mode(), torch.cuda.stream(self.backend.stream):
                self.enter()
                request = self.request
                ids = torch.tensor([request.input_ids], dtype=torch.long, device=self.backend.model.device)
                output = self.backend.model.generate(input_ids=ids, max_new_tokens=request.max_new_tokens)
                if tuple(output.sequences[0, :len(request.input_ids)].tolist()) != request.input_ids:
                    raise RuntimeError("native generation changed its prompt")
                from bdlm_serving.runtime.diffusiongemma import account

                cfg = self.backend.model.generation_config
                tokens, bill = account(
                    self.events, output.sequences[0, len(request.input_ids):].tolist(),
                    len(request.input_ids), 256, request.max_new_tokens, set(cfg.eos_token_id),
                    self.backend.special_ids, cfg.pad_token_id, output.tokens_per_forward.item())
                if validate_generation_config(cfg) != self.backend.config:
                    raise RuntimeError("shared native generation config mutated")
                result = NativeResult(
                    request.rid, tuple(tokens), bill["output_tokens"],
                    "eos" if bill["eos"] else "cap", bill["decoder_forwards"],
                    bill["decoder_query_rows"], bill["reencode_forwards"],
                    bill["reencode_query_rows"], bill["prefill_rows"],
                    decoder_m2t=sum(self.m2t_steps))
                if len(self.m2t_steps) != bill["decoder_forwards"]:
                    raise RuntimeError("native acceptance callbacks and decoder forwards disagree")
                del output
                self.leave()
                self.ready.put(("done", result))
        except BaseException as exc:
            self.leave()
            self.ready.put(("error", exc))
        finally:
            self.backend.context.lane = None


class NativeSGLangBackend:
    """Dense native B256 SRT backend; max_active is a limit, never an occupancy claim."""

    def __init__(self, runner, *, max_active, span, special_ids, timeout=180,
                 qualification_leaf=False, audit_logits=False, memory_mode="v4"):
        self.memory = memory_policy(memory_mode)
        self.bounded_memory = self.memory["experimental"]
        import torch

        if type(max_active) is not int or not 1 <= max_active <= 64:
            raise ValueError("max_active must be in 1..64")
        self.runner, self.model = runner, runner.model.hf_model
        identity = verify_native_runtime(self.model)
        self.config = validate_generation_config(self.model.generation_config)
        self.max_active, self.span, self.special_ids = max_active, span, set(special_ids)
        self.timeout, self.lock, self.context = timeout, RLock(), local()
        self.qualification_leaf, self.audit_logits = qualification_leaf, audit_logits
        self.logit_audit = []
        self.stream = torch.cuda.current_stream(self.model.device)
        self.free, self.live, self.wave_records = list(range(max_active)), {}, []
        from .native_slots import NativeSlotPool
        self.slots = NativeSlotPool(max_active * span) if self.bounded_memory else None
        self.identity = dict(identity, backend="sglang_dense_native_generate",
                             execution="SRT ModelRunner.forward; full B256; upstream native generate",
                             max_active_supported=max_active, sglang_native_dense=True,
                             bs64_qualified=False, decoder_m2t_available=True,
                             attention_route=vars(runner.model._packed_decoder.route),
                             memory_policy=self.memory,
                             logit_storage=("deferred full-vocabulary native B256 projection"
                                            if self.bounded_memory else "shared"),
                             conditioning_chunk_rows=256,
                             forward_cuda_boundary=(
                                 "SRT dense trunk plus all B256 LM-head projections; excludes sampler"
                                 if self.bounded_memory else "CUDA events around SRT ModelRunner.forward"))
        bank = runner.model._packed_decoder
        bank.logit_storage = "shared"
        bank.conditioning_chunk_rows = 256
        from integrations.sglang.gemma_expert_groups import install_expert_groups
        install_expert_groups(self.model)
        self.original_forward = self.model.forward
        self.encoder_hook = self.model.model.encoder.register_forward_pre_hook(
            self._observe_encoder, with_kwargs=True)
        self.model.forward = self._decoder
        from .native_acceptance import M2T_BOUNDARY, observe_acceptance
        self.identity["m2t_boundary"] = dict(M2T_BOUNDARY)
        self.acceptance_hook = observe_acceptance(self.model, self._observe_acceptance)
        self.acceptance_hook.__enter__()

    def _observe_acceptance(self, kwargs, count):
        lane = getattr(self.context, "lane", None)
        if lane is None:
            raise RuntimeError("acceptance observed outside an owned native lane")
        lane.m2t_steps.append(count)

    def _audit_pair(self, lane, reference, rows):
        diff = rows - reference
        self.logit_audit.append(dict(
            rid=lane.request.rid, request_step=len(lane.m2t_steps),
            max_abs=float(diff.abs().max()), mean_abs=float(diff.abs().mean()),
            argmax_different_rows=int((rows.argmax(-1) != reference.argmax(-1)).sum()),
            actual_q=256, native_and_srt_input_identical=True))

    def _observe_encoder(self, module, args, kwargs):
        lane = getattr(self.context, "lane", None)
        if lane is not None:
            b, q = kwargs["input_ids"].shape
            if b != 1:
                raise RuntimeError("native request encoder must remain batch one")
            lane.events.append(("encoder", q))

    def _decoder(self, *args, **kwargs):
        lane = getattr(self.context, "lane", None)
        if lane is None or args:
            raise RuntimeError("native model leaf called outside an owned generation lane")
        ids = kwargs["decoder_input_ids"]
        if tuple(ids.shape) != (1, 256):
            raise RuntimeError("native decoder must project the complete B256 canvas")
        return lane.decoder(kwargs)

    def open(self, request):
        if not self.free or len(request.input_ids) + request.max_new_tokens > self.span:
            raise ValueError("native request exceeds its private slot lease")
        slot = self.free.pop(0)
        # Install the handle before starting so failures are always recoverable.
        try:
            lane = _Lane(self, request, slot)
        except BaseException:
            if self.slots is not None and request.rid in self.slots.leases:
                self.slots.release(request.rid)
            self.free.insert(0, slot)
            raise
        self.live[request.rid] = lane
        try:
            lane.thread.start()
            lane.pending = lane.ready.get(timeout=self.timeout)
            lane._raise_error()
        except BaseException:
            self.release(lane)
            raise
        return lane

    def _payload(self, lanes):
        import torch
        from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, build_plan
        from bdlm_serving.runtime.mixedq_gemma_packed import GemmaConditioningRows
        from integrations.sglang.gemma_runner import GemmaForwardPayload

        receipts, caches, inputs, conditioning = [], {}, [], []
        for lane in lanes:
            lane._raise_error()
            if lane.pending[0] != "decoder":
                raise RuntimeError("native lane did not rendezvous at a decoder")
            kw = lane.pending[1]
            cache = kw["past_key_values"]
            base = cache.get_seq_length()
            if cache.is_compileable or base < len(lane.request.input_ids):
                raise ValueError("expected the request's native dynamic encoder cache")
            positions = kw["decoder_position_ids"].reshape(-1).tolist()
            if positions != list(range(base, base + 256)):
                raise ValueError("native absolute positions differ from the encoder epoch")
            epoch = 1 + (base - len(lane.request.input_ids)) // 256
            receipts.append(native_dense_receipt(lane.request.rid, base, lane.slot_base, epoch))
            if lane.previous_base != base:
                caches[lane.request.rid] = cache
            lane.previous_base = base
            inputs.append(kw["decoder_input_ids"][0])
            signal = kw.get("self_conditioning_logits")
            conditioning.extend([None] * 256 if signal is None else signal[0].unbind(0))
        plan = build_plan(GemmaReceipt(tuple(receipts), max_query_rows=self.max_active * 256))
        if plan.flat_size != 256 * len(lanes):
            raise RuntimeError("dense physical row count mismatch")
        sc = GemmaConditioningRows(tuple(conditioning)) if any(x is not None for x in conditioning) else None
        return GemmaForwardPayload(plan, caches, sc), torch.cat(inputs)

    def advance(self, active):
        import torch
        from integrations.sglang.gemma_runner import make_forward_batch
        from integrations.sglang.gemma_expert_groups import expert_groups
        from .native_projection import native_projection_scope

        if any(self.live.get(x.request.rid) is not x for x in active):
            raise ValueError("foreign native lane")
        if self.qualification_leaf:
            # Qualification-only control: same rendezvous/RNG isolation, exact
            # original decoder leaf. Never label this path SGLang throughput.
            completed, counts = [], []
            with torch.inference_mode(), torch.cuda.stream(self.stream):
                for lane in active:
                    before = len(lane.m2t_steps)
                    rows = self.original_forward(**lane.pending[1]).logits[0]
                    lane.reply.put(rows)
                    lane.pending = lane.ready.get(timeout=self.timeout)
                    lane._raise_error()
                    if len(lane.m2t_steps) != before + 1:
                        raise RuntimeError("native control did not settle exactly one step")
                    counts.append(lane.m2t_steps[-1])
                    if lane.pending[0] == "done":
                        completed.append(lane.pending[1])
            return NativeWave(tuple(completed), len(active) * 256,
                              (1,) * len(active), sum(counts))
        payload, ids = self._payload(active)
        total_q = plan_q(payload)
        before = self.runner.forward_pass_id
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            # Pair identical inputs/caches/self-conditioning. These extra
            # forwards exist only in qualification and are never timed as FIFO.
            references = ([self.original_forward(**lane.pending[1]).logits[0]
                           for lane in active] if self.audit_logits else [])
            batch = make_forward_batch(payload, ids)
            begin.record()
            scope = (native_projection_scope(self.runner.model._packed_decoder, self.model)
                     if self.bounded_memory else nullcontext())
            with scope:
                with expert_groups(self.model, ((256,),) * len(active), backend="hf_grouped") as experts:
                    output, graph = self.runner.forward(batch, skip_attn_backend_init=True)
            end.record()
            # The trunk has consumed prior self-conditioning. Release its
            # borrowed row references before resuming any sampler, so old/new
            # B256 signals need not coexist for the entire batch.
            if self.bounded_memory:
                del payload, batch
            if graph or self.runner.forward_pass_id != before + 1:
                raise RuntimeError("native wave must execute exactly one eager ModelRunner.forward")
            logits = output.full_logits
            if logits is None or tuple(logits.shape) != (len(active) * 256, self.model.config.text_config.vocab_size):
                raise RuntimeError("missing full native decoder logits")
            if self.audit_logits and not self.bounded_memory:
                # Preserve v4's original comparison-before-sampling order.
                for lane, reference, rows in zip(active, references, logits.split(256)):
                    self._audit_pair(lane, reference, rows)
                del references
            completed = []
            m2t = []
            for i, (lane, rows) in enumerate(zip(active, logits.split(256))):
                if self.audit_logits and self.bounded_memory:
                    self._audit_pair(lane, references[i], rows)
                before_steps = len(lane.m2t_steps)
                lane.reply.put(rows)
                lane.pending = lane.ready.get(timeout=self.timeout)
                lane._raise_error()
                if len(lane.m2t_steps) != before_steps + 1:
                    raise RuntimeError("one physical decoder row group must settle one sampler step")
                m2t.append(lane.m2t_steps[-1])
                if lane.pending[0] == "done":
                    completed.append(lane.pending[1])
            end.synchronize()
            forward_ms = begin.elapsed_time(end)
            if self.bounded_memory:
                if logits.projection_events:
                    logits.projection_events[-1][1].synchronize()
                forward_ms += sum(a.elapsed_time(b) for a, b in logits.projection_events)
        self.wave_records.append(dict(
            physical_forward=1, active=len(active), request_ids=[x.request.rid for x in active],
            actual_q=[256] * len(active), total_q=total_q, forward_cuda_ms=forward_ms,
            runner_forward_pass_id=self.runner.forward_pass_id, expert_calls=experts.expert_group_calls,
            native_control="upstream generate", m2t=sum(m2t), request_m2t=m2t))
        return NativeWave(tuple(completed), len(active) * 256, (len(active),), sum(m2t))

    def release(self, lane):
        if self.live.get(lane.request.rid) is not lane:
            raise ValueError("cannot release foreign native lane")
        if lane.thread.is_alive():
            lane.reply.put(_Abort("native FIFO cancelled; discard request cache"), timeout=self.timeout)
            lane.thread.join(timeout=self.timeout)
            if lane.thread.is_alive():
                raise RuntimeError("native request failed to leave its decoder rendezvous")
        self.runner.model._packed_decoder.release_request(
            lane.request.rid, lane.slot_base, lane.slot_stop)
        if self.slots is not None:
            self.slots.release(lane.request.rid)
        del self.live[lane.request.rid]
        self.free.append(lane.slot)
        lane.pending = None

    def synchronize(self):
        import torch
        torch.cuda.synchronize(self.model.device)

    def close(self):
        try:
            for lane in tuple(self.live.values()):
                self.release(lane)
        finally:
            self.model.forward = self.original_forward
            self.encoder_hook.remove()
            self.acceptance_hook.__exit__(None, None, None)


def plan_q(payload):
    return payload.plan.flat_size
