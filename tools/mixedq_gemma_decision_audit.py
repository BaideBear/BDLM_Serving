"""Compare Gemma decoder decisions on exactly the same live Q512 request state."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from copy import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
from experiments.t2t.serving_slots.gemma_fixed_dual import B, Canvas
from experiments.t2t.serving_slots.gemma_verified_eos import verified_end
from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV
from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import CombinedRequest
from integrations.sglang.gemma_cohort import _Exchange, _tick
from integrations.sglang.gemma_expert_groups import expert_groups, install_expert_groups
from integrations.sglang.gemma_fixed import open_fixed_runner_request
from integrations.sglang.gemma_runner import make_forward_batch, open_gemma_runner, packed_payload
from integrations.sglang.gemma_runner_probe import check_environment

FA2, FA3 = "flashinfer_fa2", "sgl_fa3"
EXPERTS = "sglang_fused_tanh"
CASES = (0, 10, 20, 31, 62, 5, 15, 25)
CAP = 768


def fork_sampler(source):
    """Mutable token state is private; existing SC tensors are read-only inputs."""
    target = copy(source)
    target.ids = source.ids.clone()
    target.accepted = source.accepted.clone()
    target.rng = source.rng.clone_state()
    target.sc = source.sc.copy()
    target._sealed = source._sealed.copy()
    return target


def transition(before, positions, logits, event, origin, eos, *, live=None):
    changes, ids, terminal = [], [], None
    for part in event["parts"]:
        ordinal, phase = part["ordinal"], part["phase"]
        base = origin + B*ordinal
        sampler = fork_sampler(before[ordinal])
        if phase == "sample":
            rows = part["sampled"]
            old = sampler.ids[0, rows]
            score = logits[[positions.index(base+i) for i in rows]][None]
            result = sampler.consume(rows, score)
            changed = [i for i, yes in zip(rows, (old != sampler.ids[0, rows]).tolist(), strict=True) if yes]
            row = dict(admitted=list(result.admitted), edited=list(result.edited),
                       revoked=list(result.revoked), input_changed=changed)
            if live is not None:
                actual = live[ordinal]
                if (any(part[k] != v for k, v in row.items()) or
                        not torch.equal(actual.ids[0, rows], sampler.ids[0, rows]) or
                        not torch.equal(actual.accepted[0, rows], sampler.accepted[0, rows]) or
                        not torch.equal(actual.rng.get_state(), sampler.rng.get_state())):
                    raise RuntimeError("baseline sampler replay did not reproduce the frozen event")
            changes.append(row)
            ids.append((ordinal, sampler.ids[0, rows].tolist()))
        if phase == "verify":
            start, stop = event["verify_range"]
            selected = tuple(range(start, stop))
            if not start:
                sampler.begin_close()
            score = logits[[positions.index(base+i) for i in selected]][None]
            sampler.close_chunk(selected, lambda *_: score)
            sealed = [sampler._sealed[p] for p in range(stop)]
            if live is not None and sealed != event["verified_head_ids"]:
                raise RuntimeError("baseline verify replay did not reproduce the frozen head")
            terminal = dict(ids=sealed, eos=verified_end(sampler._sealed, 0, stop, eos))
            if live is not None and terminal["eos"] != event.get("verified_eos_end"):
                raise RuntimeError("baseline verify replay did not reproduce the frozen EOS")
    return changes, ids, terminal


def decision_summary(value, reference):
    moves, ids, terminal = value
    other_ids = reference[1]
    other = reference[-1]
    if tuple(o for o, _ in ids) != tuple(o for o, _ in other_ids):
        raise RuntimeError("same-state replay sampled different canvases")
    return dict(exact=value == reference, m2t=sum(len(p["admitted"]) for p in moves),
                t2t=sum(len(p["edited"]) for p in moves), revoked=sum(len(p["revoked"]) for p in moves),
                sampled_token_diff=sum(a != b for (_, left), (_, right) in zip(ids, other_ids, strict=True)
                                       for a, b in zip(left, right, strict=True)),
                verify_token_diff=None if terminal is None else sum(a != b for a, b in
                    zip(terminal["ids"], other["ids"], strict=True)),
                verified_eos_end=None if terminal is None else terminal["eos"])


class WaveAudit:
    def __init__(self, runner):
        self.forward = runner.forward
        self.model = runner.model.hf_model
        self.bank = runner.model._packed_decoder

    def shadow_forward(self, route, batch, shapes, **kwargs):
        self.bank.route = GemmaAttentionRoute(route)
        with expert_groups(self.model, shapes, backend=EXPERTS):
            output, graph = self.forward(batch, **kwargs)
        if graph or output.full_logits is None:
            raise RuntimeError("expected complete Gemma logits")
        return output.full_logits

    def collect(self, active, index, batch, **kwargs):
        req, adapter, lane = active[index]
        payload, inputs = lane.ready.result()
        positions = payload.plan.flat_positions
        shapes = [item.ready.result()[0].plan.group_qlens for _, _, item in active]
        slices = [sum(shape) for shape in shapes]
        start, stop = sum(slices[:index]), sum(slices[:index+1])
        if (payload.plan.flat_size != stop-start or any(len(g.query_positions) != B
                or any(set(r.resident_positions) - set(positions) for r in g.layer_reads)
                for g in payload.plan.groups)):
            raise RuntimeError("same-state audit requires complete projected canvases")
        canvases = [Canvas(req.ordinal, req.rows, req.sampler)]
        if len(payload.plan.groups) == 2:
            if req.tail is None:
                raise RuntimeError("missing second live sampler")
            canvases.append(req.tail)
        expected = torch.cat([c.sampler.ids[0] for c in canvases])
        if not torch.equal(inputs, expected):
            raise RuntimeError("HF and SGLang did not receive identical canvas tokens")
        live = {c.ordinal: c.sampler for c in canvases}
        before = {ordinal: fork_sampler(sampler) for ordinal, sampler in live.items()}
        # Let the advancing arm perform the actual first import on a new epoch.
        baseline = self.forward(batch, **kwargs)
        variants = {f"{FA2}/batch": baseline[0].full_logits[start:stop].cpu()}
        batch_plan = packed_payload(batch, batch.input_ids, batch.positions).plan
        written = self.bank._indices(batch_plan.writes.slots)
        slabs = [tensor for pair in self.bank._slabs for tensor in pair]
        saved = [tensor.index_select(0, written) for tensor in slabs]
        native = copy(req)
        native.bank = WaveKV(B)
        try:
            variants["transformers"] = Context().run(CombinedRequest._project, native, canvases, positions)[0].cpu()
            solo = make_forward_batch(payload, inputs)
            for route in (FA2, FA3):
                variants[f"{route}/solo"] = Context().run(self.shadow_forward, route, solo,
                                                           [shapes[index]], **kwargs).cpu()
            trial = Context().run(self.shadow_forward, FA3, batch, shapes, **kwargs)
            variants[f"{FA3}/batch"] = trial[start:stop].cpu()
            del trial
        finally:
            self.bank.route = GemmaAttentionRoute(FA2)
            for tensor, keys in zip(slabs, saved, strict=True):
                tensor.index_copy_(0, written, keys)
        self.capture = (adapter.rid, req.origin, frozenset(req.eos), positions, before, live, variants)
        return baseline

    def summarize(self, event):
        rid, origin, eos, positions, before, live, variants = self.capture
        self.capture = None
        device = next(iter(before.values())).ids.device
        transitions, choices = {}, {}
        for name, values in variants.items():
            scores = values.to(device)
            bounds = torch.aminmax(scores)
            if (scores.shape != (len(positions), self.model.config.text_config.vocab_size)
                    or scores.dtype != torch.float32 or not (torch.isfinite(bounds.min) & torch.isfinite(bounds.max)).item()):
                raise RuntimeError(f"invalid selected Gemma logits for {name}")
            transitions[name] = transition(before, positions, scores, event, origin, eos,
                                           live=live if name == f"{FA2}/batch" else None)
            choices[name] = scores.argmax(-1)
            del scores
        native = transitions["transformers"]
        reference = choices["transformers"]
        arms = {}
        for name, value in transitions.items():
            arms[name] = dict(**decision_summary(value, native),
                              top1_diff_vs_hf=(reference != choices[name]).sum().item())
        for route in (FA2, FA3):
            arms[f"{route}/batch"]["exact_vs_solo"] = transitions[f"{route}/batch"] == transitions[f"{route}/solo"]
        cross = {mode: decision_summary(transitions[f"{FA3}/{mode}"], transitions[f"{FA2}/{mode}"])
                 for mode in ("batch", "solo")}
        return dict(id=rid, origin=origin, ordinal=event["ordinal"], route=event["route"],
                    offer=event["offer"], q=len(positions),
                    conditional_rows=sum(len(s.sc) for s in before.values()), sampled=len(event["sampled_absolute"]),
                    verified=event.get("verify_range"), arms=arms, fa3_vs_fa2=cross)


@torch.inference_mode()
def run(args):
    from transformers import AutoProcessor
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from integrations.sglang.gemma_entry import HF_VERSION, SRT_PIN

    check_environment(args.checkpoint, args.checkout)
    tasks = load_tasks(args.corpus)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    result = dict(schema="mixedq-gemma-decision-audit-v1", experts=EXPERTS, seed_cases=CASES,
                  corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(), sglang=SRT_PIN,
                  checkpoint_config_sha256=hashlib.sha256((args.checkpoint/"config.json").read_bytes()).hexdigest(),
                  transformers=HF_VERSION, cap=CAP, gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                  cohorts=[])
    with open_gemma_runner(args.checkpoint, route=GemmaAttentionRoute(FA2)) as runner:
        model = runner.model.hf_model
        bank = runner.model._packed_decoder
        bank.logit_storage = "shared"
        bank.reuse_canonical_plan = bank.share_encoder_requirements = True
        install_expert_groups(model)
        stream = torch.cuda.current_stream(model.device)
        for n in args.counts:
            cohort = dict(n=n, waves=[])
            result["cohorts"].append(cohort)
            active, private = [], {}
            start = 0
            for i, task_id in enumerate(CASES[:n]):
                task = tasks[task_id]
                data = tokenize_prompt(processor, task["prompt"], device=str(model.device))
                lane, rid = _Exchange(), f"case-{task_id}"
                req, adapter = open_fixed_runner_request(runner, data, request_id=rid, q=2*B, seed=task["seed"],
                                                          cap=CAP, slot_base=start, exchange=lane)
                start += req.origin+CAP
                private[rid] = (adapter.start, start)
                active.append((req, adapter, lane))
            bank._reserve(start)
            audit = WaveAudit(runner)
            with ThreadPoolExecutor(max_workers=n) as executor:
                for wave in range(args.waves):
                    if not active:
                        break
                    closing = [i for i, (req, _, _) in enumerate(active)
                               if not Canvas(req.ordinal, req.rows, req.sampler).can_sample]
                    probes = closing or (0, len(active)//2, len(active)-1)
                    index = probes[wave % len(probes)]
                    with patch.object(runner, "forward", lambda batch, **kw: audit.collect(active, index, batch, **kw)):
                        events, bill = _tick(runner, active, executor, stream, expert_backend=EXPERTS)
                    decision = audit.summarize(events[index])
                    cohort["waves"].append(dict(tick=wave, n=len(active), S=sum(bill["actual_q"]), **decision))
                    next_live = []
                    for req, adapter, lane in active:
                        if req.status == "ready":
                            next_live.append((req, adapter, lane))
                        else:
                            bank.release_request(adapter.rid, *private.pop(adapter.rid))
                    active = next_live
                    print(f"Gemma n={n} wave {wave+1}: Q{decision['q']}, {decision['route']}", flush=True)
            for rid, extent in private.items():
                bank.release_request(rid, *extent)
            if bank._canvas or any(bank._encoder):
                raise RuntimeError("Gemma decision probe leaked residency")
    waves = [w for cohort in result["cohorts"] for w in cohort["waves"]]
    result["coverage"] = {q: dict(states=sum(w["q"] == q for w in waves),
                                verifies=sum(w["q"] == q and w["verified"] is not None for w in waves),
                                eos=sum(w["q"] == q and w["arms"][f"{FA2}/batch"]["verified_eos_end"] is not None
                                        for w in waves)) for q in (B, 2*B)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=(4, 8))
    parser.add_argument("--waves", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= min(args.counts) <= max(args.counts) <= len(CASES) or args.waves < 1:
        parser.error("expected positive wave and cohort sizes within the fixed case list")
    if args.out.exists() or args.out.is_symlink():
        parser.error("output must be fresh")
    result = run(args)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
