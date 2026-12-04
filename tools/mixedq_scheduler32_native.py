"""Native LLaDA 2.1 block decoding in the same fixed-length FIFO protocol."""
from argparse import ArgumentParser
from collections import Counter
from itertools import cycle, islice
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import torch

from bdlm_serving.runtime.batch import ForwardBatcher
from bdlm_serving.runtime.mixedq_timedb import fingerprint
from bdlm_serving.runtime.serial import SerialKernel, install_llada_rectangular_mask
from tools.mixedq_scheduler32 import B, CAP, COUNTS, MEASURED, WARMUP, dump, elapsed, workload


class BatchedNative(SerialKernel):
    def __init__(self, model, batch_size):
        super().__init__(model, "llada21")
        self.batcher = ForwardBatcher(model, "llada21", batch_size)
        self.paid = None

    def _forward(self, state, q_start, q_end, store, phase):
        expected_state, expected_call, prefix, logits = self.paid
        if expected_state is not state or expected_call != (q_start, q_end, store, phase):
            raise RuntimeError("native state requested a different forward from the physical batch")
        self.paid = None
        self.complete_forward(state, q_start, q_end, store, phase, prefix)
        return logits

    @staticmethod
    def quote(state):
        start = state.block * B
        if state.phase == "prefill":
            return (0, start, True, "prefill") if start else None
        close = state.phase == "commit" or (state.post_steps >= state.config["max_post_steps"]
                 and state.events[-1].get("masked_after") == 0)
        return start, start+B, close, "commit" if close else "denoise"

    def execute(self, group, clock):
        planned = []
        for owner in group:
            call = self.quote(owner.state)
            if call is None:
                self.step(owner.state)
                continue
            inputs, kwargs, prefix = self.forward_inputs(owner.state, *call[:3])
            previous_mask = (inputs == owner.state.mask_id) if call[-1] == "denoise" else None
            job = self.batcher.prepare_job(owner, (inputs,), kwargs)
            planned.append((owner, call, prefix, previous_mask, job))
        if not planned:
            return None, []

        clock[0].record()
        self.batcher.execute([job for *_, job in planned])
        clock[1].record()
        bills = []
        for owner, call, prefix, previous_mask, job in planned:
            s = owner.state
            self.paid = s, call, prefix, job["future"].result().logits
            self.step(s)
            if self.paid is not None:
                raise RuntimeError("native state did not consume its batched forward")
            m2t = 0 if previous_mask is None else int((previous_mask &
                  (s.x[:, call[0]:call[1]] != s.mask_id)).sum())
            bills.append(dict(rid=owner.request_id, actual_rows=job["q"], m2t=m2t, paid_phase=call[-1],
                              offer=None, predicted_m2t=None))
        clock[1].synchronize()
        return dict(self.batcher.physical_calls[-1], cuda_ms=clock[0].elapsed_time(clock[1])), bills


def qualify(model, ids, seed):
    cfg = dict(confidence_threshold=.5, editing_threshold=.5, max_post_steps=16)
    direct, paid = SerialKernel(model, "llada21"), BatchedNative(model, 1)
    prompt = torch.tensor([ids], device=model.device, dtype=torch.long)
    states = [engine.create(prompt, cfg, CAP, seed, 156895, [156892], cached=True)
              for engine in (direct, paid)]
    clock = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    owner = SimpleNamespace(request_id="qualification", state=states[1], calls=[])
    calls = 0
    for _ in range(12):
        if states[0].phase == "done":
            break
        direct.step(states[0])
        paid.execute([owner], clock)
        a, b = states
        calls += 1
        if (not torch.equal(a.x, b.x) or a.phase != b.phase or a.events != b.events
                or a.committed_end != b.committed_end):
            raise RuntimeError(f"native batch-one forward disagrees with direct SerialKernel at step {calls}")
    return dict(steps=calls, output_and_transition_equal=True)


def run(model, prompts, special, n, seed, folder):
    cfg = dict(confidence_threshold=.5, editing_threshold=.5, max_post_steps=16)
    engine = BatchedNative(model, n)
    clock = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    active, completed, rounds, warmup = [], [], [], []
    queue = enumerate(cycle(prompts))

    def inv():
        return [dict(rid=r.request_id, committed=r.committed, head=r.state.block*B,
                     phase=r.state.phase, blocks_committed=r.state.context_version) for r in active]

    def fill():
        new = []
        for offset, (i, ids) in islice(queue, n-len(active)):
            prompt = torch.tensor([ids], device=model.device, dtype=torch.long)
            state = engine.create(prompt, cfg, CAP, seed+offset, 156895, [156892], cached=True)
            owner = SimpleNamespace(request_id=f"fifo-{offset:04d}-task-{i:03d}", state=state, calls=[],
                                    committed=0)
            new.append(owner)
            active.append(owner)
        physical = []
        for start in range(0, len(new), 16):
            bill, _ = engine.execute(new[start:start+16], clock)
            if bill:
                physical.append(bill)
        return [(r.request_id, r.state.prompt_length) for r in new], physical

    tick = perf_counter_ns()
    initial, initial_bills = fill()
    torch.cuda.synchronize(model.device)
    initial_ms = elapsed(tick)
    for i in range(WARMUP+MEASURED):
        if i == WARMUP:
            window_start = perf_counter_ns()
            before = inv()
        start = perf_counter_ns()
        admitted, prefill = fill()
        prefill_ms = elapsed(start)
        physical, bills = engine.execute(active, clock)
        if not physical or len(bills) != len(active) or physical["qpad"] != B:
            raise RuntimeError("native decoder wave is not one full-block physical forward")
        finished = []
        for r, bill in zip(active, bills, strict=True):
            state = r.state
            tokens = None
            delta = 0
            if bill["paid_phase"] == "commit":
                block = state.x[0, max(state.prompt_length, state.committed_end-B):
                                    min(state.committed_end, state.prompt_length+CAP)].tolist()
                upto = block.index(156892) if 156892 in block else len(block)
                delta = sum(t not in special for t in block[:upto])
                r.committed += delta
                if state.phase == "done":
                    tokens = engine.output(state)[0].tolist()
                    finished.append(dict(rid=r.request_id, after_round=i-WARMUP, output_ids=tokens,
                                         committed=r.committed, reason="eos" if 156892 in tokens else "cap"))
            bill["committed"] = delta
        active[:] = [r for r in active if r.state.phase != "done"]
        completed.extend(finished)
        torch.cuda.synchronize(model.device)
        (warmup if i < WARMUP else rounds).append(dict(round=i-WARMUP, n_actual=len(bills), decoder_F=1,
            actual_Q=physical["actual_query_rows"], committed=sum(b["committed"] for b in bills),
            M2T=sum(b["m2t"] for b in bills), forward_cuda_ms=physical["cuda_ms"], wall_ms=elapsed(start),
            prefill_F=len(prefill), prefill_Q=sum(p["actual_query_rows"] for p in prefill),
            admitted=admitted, prefill_ms=prefill_ms, completed=len(finished), requests=bills, scheduler_ms=None))
    window_ms = elapsed(window_start)
    count = sum(r["committed"] for r in rounds)
    summary = dict(status="complete", n_target=n, decoder_F=len(rounds), wall_ms=window_ms,
                   committed=count, committed_tps=count/(window_ms/1000),
                   M2T=sum(r["M2T"] for r in rounds), actual_Q=sum(r["actual_Q"] for r in rounds),
                   forward_cuda_ms=sum(r["forward_cuda_ms"] for r in rounds),
                   prefill_F=sum(r["prefill_F"] for r in rounds), prefill_Q=sum(r["prefill_Q"] for r in rounds),
                   active_hist=dict(Counter(r["n_actual"] for r in rounds)), warmup=warmup,
                   inventory_before=before, inventory_after=inv(), completed=completed,
                   initial_prefill=dict(admitted=initial, wall_ms=initial_ms, forwards=initial_bills))
    folder.mkdir()
    with (folder/"rounds.jsonl").open("x") as file:
        for row in rounds:
            print(json.dumps(row, allow_nan=False), file=file)
    return summary


def main():
    from tools.mixedq_llada_hf_reference import checkpoint_info, load_native

    parser = ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "corpus", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--count", choices=COUNTS, required=True, type=int)
    parser.add_argument("--seed", default=20261203, type=int)
    parser.add_argument("--cohort", choices=("frozen90", "extension90"), default="frozen90")
    args = parser.parse_args()
    prompts, special = workload(args.corpus, args.checkpoint, args.seed, args.cohort)
    config, identity = checkpoint_info(args.checkpoint)
    model, native = load_native(args, config, identity, stage_on_cpu=True)
    mask = install_llada_rectangular_mask(model)
    with torch.inference_mode():
        qualification = qualify(model, prompts[0][1], args.seed)
        summary = run(model, prompts, special, args.count, args.seed, args.out)
    dump(args.out/"environment.json", dict(method="native", framework="Transformers cached SerialKernel",
         native=native, checkpoint_staging="cpu_then_cuda", mask=mask,
         cap=CAP, seed=args.seed, cohort=args.cohort, warmup_decoder_F=WARMUP, decoder_F=MEASURED,
         qualification=qualification,
         queue_sha256=fingerprint(prompts), prompt_order=[[i, len(p)] for i, p in prompts],
         fifo="cyclic registered90 with unique ids", rng="temperature zero checkpoint sampler",
         timing="synchronous native physical batch, including serial state transitions and KV bookkeeping"))
    dump(args.out/"summary.json", summary)


if __name__ == "__main__":
    main()
