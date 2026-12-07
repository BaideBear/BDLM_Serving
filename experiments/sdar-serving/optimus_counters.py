"""Qualification-only counters at the packed native SDAR model boundary."""
from importlib import import_module
from time import monotonic_ns

fifo = import_module("experiments.gemma-serving.optimus_lmdeploy_fifo")


def flat(values):
    if hasattr(values, "reshape"):
        return values.reshape(-1).tolist()
    return list(values)


class BatchTap(fifo.ModelBatchTap):
    def __init__(self, prompts):
        super().__init__()
        self.prompts = prompts
        self.pending_positions = {}

    def _record(self, messages, is_prefill, inputs):
        super()._record(messages, is_prefill, inputs)
        batch = self.records[-1]
        # Pinned ModelInputs.to_device() preserves this per-dispatch list by
        # reference. Keep it alive until the matching call; never write it.
        metas = inputs.model_metas
        if len(metas) != len(batch.rows) or id(metas) in self.pending_positions:
            raise ValueError("missing or shared native dispatch identity")
        gather = getattr(inputs, "processing_indices", None)
        packed = flat(gather) if gather is not None else None
        sizes = flat(inputs.processing_q_lens) if packed is not None else None
        if sizes is not None and len(sizes) != len(batch.rows):
            raise ValueError("native packed lengths differ from request count")
        expected = []
        start = 0
        for i, row in enumerate(batch.rows):
            n = row.q if sizes is None else sizes[i]
            local = range(n) if packed is None else packed[start:start+n]
            if len(local) != n or any(not 0 <= j < row.q for j in local):
                raise ValueError("invalid native packed indices")
            expected.append(tuple(row.history + j for j in local))
            start += n
        if packed is not None and start != len(packed):
            raise ValueError("native packed lengths disagree with indices")
        self.pending_positions[id(metas)] = (metas, batch, expected)


def observed_geometry(batch, output, expected, prompts):
    lengths = flat(output["seq_length"])
    positions = flat(output["position_ids"])
    if any(n < 0 for n in lengths) or sum(lengths) != len(positions):
        raise ValueError("model output position count differs from packed Q")
    if output["hidden_states"].shape[-2] != len(positions):
        raise ValueError("SDAR hidden-state rows differ from model position count")
    if len(batch.rows) != len(lengths) or len(expected) != len(lengths):
        raise ValueError("model packed lengths differ from dispatch request count")
    offset = prompt_rows = 0
    owned = {}
    for row, n, selected in zip(batch.rows, lengths, expected):
        packed = positions[offset:offset+n]
        if tuple(packed) != selected:
            raise ValueError(f"physical row order differs for native seq {row.seq_id}")
        prompt = sum(pos < prompts[row.session_id] for pos in packed) if batch.is_prefill else 0
        prompt_rows += prompt
        owned[row.seq_id] = n - prompt
        offset += n
    return fifo.DecoderStep("prefill" if batch.is_prefill else "decode",
                            sum(owned.values()), prompt_rows, rows_by_seq=owned)


class ForwardTap(fifo.ModelForwardTap):
    def __init__(self, batches):
        super().__init__()
        self.batches = batches
        self.prompt_rows = 0
        self.packed_rows = 0

    def install(self, module):
        original = module.model_forward
        self._module, self._original = module, original

        def observed(model, inputs, *args, **kwargs):
            started = monotonic_ns()
            output = original(model, inputs, *args, **kwargs)
            ended = monotonic_ns()
            try:
                index = len(self.records)
                metas, batch, expected = self.batches.pending_positions.pop(id(inputs.model_metas))
                if metas is not inputs.model_metas:
                    raise ValueError("native model input no longer belongs to dispatch")
                step = observed_geometry(batch, output, expected, self.batches.prompts)
                self.prompt_rows += step.encoder_rows
                self.packed_rows += step.encoder_rows + step.decoder_rows
                if step.decoder_rows:
                    self.decoder_by_forward[index] = step
                # Retain the original dense input-row audit as a separate check.
                self._record(inputs, index, started, ended)
                self.records[index].dispatch_rows = tuple(
                    (batch.index, row.session_id, row.seq_id) for row in batch.rows)
            except Exception as exc:
                self.errors.append(f"packed SDAR forward: {type(exc).__name__}: {exc}")
            return output

        module.model_forward = observed

    def audit(self, snapshot):
        if self.errors or self.batches.errors:
            raise ValueError(f"native observation error: {(self.errors + self.batches.errors)[:2]}")
        if (not self.records or self.batches.pending_positions
                or len(self.records) != len(self.batches.records)):
            raise ValueError("unmatched native dispatch and model call")
        m2t = 0
        for dispatch in self.batches.records:
            observed = self.batches.m2t_by_forward.get(dispatch.index, {})
            if set(observed) != {row.seq_id for row in dispatch.rows}:
                raise ValueError("missing native update for a dispatched request")
            m2t += sum(observed.values())
        waves = snapshot["waves"]
        decoder = sum(w["q"] for w in waves)
        if decoder + self.prompt_rows != self.packed_rows or m2t != sum(w["m2t"] for w in waves):
            raise ValueError("packed Q or M2T not conserved between model calls and waves")
        return dict(model_calls=len(self.records), packed_model_rows=self.packed_rows,
                    prompt_rows=self.prompt_rows, decoder_rows=decoder, m2t=m2t,
                    decoder_forwards=len(waves))


class UnmaskTap(fifo.DllmUnmaskTap):
    @staticmethod
    def _mask_list(seq):
        # In IBS prefill the native update applies the returned mask to the
        # LAST B rows of the padded prompt; in decode the active window is B.
        return list(map(int, seq.dllm_mask[-int(seq.dllm_block_length):]))


class NativeCountAudit(UnmaskTap):
    """Smoke only: compare each dispatch with Optimus' own GPU unmask count."""

    def __init__(self, batch_tap):
        super().__init__(batch_tap)
        self.calls = {}

    def install(self, strategy):
        super().install(strategy)
        observed = strategy.update_running

        def checked(running, batched_outputs, model_inputs):
            count = batched_outputs.decode_unmasked_token_counts
            index = self.batch_tap.dispatch_index(fifo._dispatch_rows(model_inputs),
                                                  id(model_inputs))
            result = observed(running, batched_outputs, model_inputs)
            if count is None or index is None or index in self.calls:
                raise ValueError("missing native count or ambiguous dispatch")
            self.calls[index] = int(count.item() if hasattr(count, "item") else count)
            return result

        strategy.update_running = checked

    def summary(self):
        observed = self.batch_tap.m2t_by_forward
        if set(self.calls) != set(observed) or len(self.calls) != len(self.batch_tap.records):
            raise ValueError("incomplete independent M2T audit")
        diffs = [i for i, n in self.calls.items() if n != sum(observed[i].values())]
        return dict(calls=len(self.calls), native_m2t=sum(self.calls.values()),
                    ledger_m2t=sum(sum(x.values()) for x in observed.values()),
                    mismatched_calls=len(diffs), first_mismatch=diffs[:1])


class Runner(fifo.NativeOptimusFifoRunner):
    def _admission_order_problems(self, first_seen):
        """Check the FIFO at the client; physical decode order is engine-owned."""
        planned = [p.rid for p in self.plan]
        if self.admit_order != planned or set(first_seen) != set(planned):
            return ["client FIFO order or decoder request coverage differs from the plan"]
        active = set()
        admitted = []
        for dispatch in self.client_dispatches:
            new, done = dispatch["admitted"], dispatch["completed"]
            if len(set(new)) != len(new) or active.intersection(new):
                return ["duplicate live admission"]
            admitted.extend(new)
            active.update(new)
            if (dispatch["pending"] != len(planned) - len(admitted)
                    or len(active) != dispatch["active_before_wait"]
                    or len(active) != min(self.batch_size, len(planned) - len(admitted) + len(active))
                    or len(set(done)) != len(done) or not done or not set(done) <= active):
                return ["invalid FIFO refill, completion or live concurrency"]
            active.difference_update(done)
        if active or admitted != planned:
            return ["incomplete client FIFO history"]
        return []

    def build_waves(self):
        waves = super().build_waves()
        for wave in waves:
            groups = wave["groups"]
            if any(g["m2t"] != 0 for g in groups if not g["q"]):
                raise ValueError("prompt-only participant has unaccounted M2T")
            # Pure-prompt participants in a mixed prefill are not decoder
            # participations. Count their work in the prompt-row ledger.
            wave["groups"] = [g for g in groups if g["q"]]
            wave["active"] = len(wave["groups"])
            for g in wave["groups"]:
                g["useful_q"] = g["q"]
                g["padded_q"] = 0
            wave.update(useful_q=wave["q"], padded_q=0)
        return waves
