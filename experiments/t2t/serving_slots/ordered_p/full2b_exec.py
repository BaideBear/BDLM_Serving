"""Torch/GPU execution adapters for the direct two-block (2B) arm.

The adapters do not introduce a new sampling rule.  They drive the registered
``dense_joint`` branches and fail closed unless the observed forward really is
both complete physical canvases with a block-causal mask:

* LLaDA: ``LLaDABudgetRequest(ablation='00')`` at Q64.  Its ``_ablation_plan``
  returns ``dense_joint`` before any tail gate is evaluated.
* Gemma: ``AblationRequest(ablation='00', top_gate='eager')`` at Q512.  No
  FlowBlock spawn threshold is installed.

Every projection layer is checked.  A single head row seeing a successor row,
or a successor row missing a head row, aborts the run.
"""
from __future__ import annotations

import functools
import json
from hashlib import sha256

import torch

from bdlm_serving.evaluation import scoring
from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.ordered_p import full2b_common as common

LLADA_B = 32
GEMMA_B = 256
GEMMA_CAP = 2048


def _ids_sha(ids) -> str:
    return sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


@functools.lru_cache(maxsize=None)
def llada_request_class():
    """Import and define the LLaDA wrapper only in the LLaDA environment."""
    from bdlm_serving.methods.t2t.llada_budget_request import LLaDABudgetRequest

    class Full2BLLaDARequest(LLaDABudgetRequest):
        """Q64 dense_joint request with a per-forward gate/row carrier.

        The parent already has the exact dense_joint branch at ``q == 2 * B``.
        This subclass only records what happened and rejects a non-dense route;
        it does not alter rows, sampling, debt or stopping.
        """

        def __init__(self, *args, **kwargs):
            if kwargs.get("ablation") != "00":
                raise ValueError("full2b LLaDA requires ablation='00'")
            if kwargs.get("cross") is not None:
                raise ValueError("full2b LLaDA requires cross=None (no tail gate)")
            if kwargs.get("tail_rule", "eager") != "eager":
                raise ValueError("full2b LLaDA requires tail_rule='eager'")
            self.full2b_events = []
            self._full2b_plan = None
            super().__init__(*args, **kwargs)

        def _ablation_plan(self, q):
            self._full2b_plan = None
            carrier = None
            if q == 2 * LLADA_B and not self.stopping:
                lo = max(self.head, self.origin)
                split = self.head + LLADA_B
                head_ids = self.x[0, lo:min(split, self.end)].tolist()
                has_next = split < self.end and self.eos_ids.isdisjoint(head_ids)
                end = min(self.end, split + LLADA_B if has_next else split)
                dirty = {int(p) for p in self.dirty}
                expected = common.dense_joint_rows(
                    head_start=self.head,
                    origin=self.origin,
                    end=end,
                    block=LLADA_B,
                    dirty=dirty,
                )
                carrier = dict(
                    head_start=int(self.head),
                    lo=int(lo),
                    split=int(split),
                    end=int(end),
                    has_next=bool(has_next),
                    head_masks=int(sum(t == self.mask_id for t in head_ids)),
                    head_width=int(len(head_ids)),
                    dirty=sorted(dirty),
                    expected_rows=list(expected),
                )
            plan, sampled, phase, cap = super()._ablation_plan(q)
            if carrier is not None:
                carrier.update(
                    phase=phase,
                    rows=list(plan.rows),
                    sampled=list(sampled),
                    cap=int(cap),
                )
                self._full2b_plan = carrier
            return plan, sampled, phase, cap

        def step(self, q):
            was_stopping = bool(self.stopping)
            event = super().step(q)
            carrier = self._full2b_plan
            self._full2b_plan = None
            if carrier is None:
                return event
            if q == 2 * LLADA_B and not was_stopping and carrier.get("phase") != "dense_joint":
                raise RuntimeError("full2b LLaDA took a non-dense route at Q=2B")
            rows = [int(p) for p in event["rows"]]
            expected = [int(p) for p in carrier["expected_rows"]]
            if rows != expected:
                raise RuntimeError(
                    "full2b LLaDA rows differ from the dense A+B contract: "
                    f"rows={len(rows)} expected={len(expected)}"
                )
            carrier = dict(carrier, rows=rows, expected_rows=expected)
            event["full2b"] = carrier
            self.full2b_events.append(carrier)
            return event

    return Full2BLLaDARequest


class LLaDALayerProbe:
    """Audit every LLaDA decoder layer's additive block-causal bias."""

    def __init__(self, model, block: int = LLADA_B):
        self.model = model
        self.block = block
        self.records = []
        self._handles = []
        self._forward_key = None
        self._reference = None

    def _hook(self, layer: int, module, args, kwargs):
        pos = kwargs.get("position_ids")
        bias = kwargs.get("attention_mask")
        if pos is None:
            return
        pos = [int(v) for v in pos[0].tolist()]
        if bias is None:
            raise RuntimeError("full2b LLaDA forward has no attention mask")
        keys = list(range(int(bias.shape[-1])))
        key = (tuple(pos), int(bias.shape[-1]))
        if key != self._forward_key:
            self._forward_key = key
            self._reference = bias.detach().clone()
            violations = common.audit_additive_visibility(
                bias, pos, keys, self.block, anchor=0
            )
            audited = True
        elif torch.equal(bias, self._reference):
            violations, audited = [], False
        else:
            violations = common.audit_additive_visibility(
                bias, pos, keys, self.block, anchor=0
            )
            audited = True
        self.records.append(
            dict(layer=int(layer), q=len(pos), rows=pos, audited=audited,
                 violations=violations)
        )
        if violations:
            raise RuntimeError(
                f"full2b LLaDA layer {layer} is not block-causal: {violations[:4]}"
            )

    def __enter__(self):
        for index, layer in enumerate(self.model.model.layers):
            handle = layer.attention.register_forward_pre_hook(
                functools.partial(self._hook, index), with_kwargs=True
            )
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        return False

    def summary(self) -> dict:
        layers = sorted({r["layer"] for r in self.records})
        bad = [r for r in self.records if r["violations"]]
        return dict(
            checks=len(self.records),
            layers=layers,
            complete_layers=len(layers) == len(self.model.model.layers),
            violations=bad,
            ok=not bad and len(layers) == len(self.model.model.layers),
        )


class GemmaWaveProbe:
    """Audit the live suffix of every ``WaveKV`` block-causal mask."""

    def __init__(self, origin: int, layers: int, block: int = GEMMA_B):
        self.origin = int(origin)
        self.layers = int(layers)
        self.block = int(block)
        self.records = []
        self._original = None
        self._forward_key = None
        self._reference = None

    def _extend(self, bank, layer, q, k, v, mask=None):
        out = self._original(bank, layer, q, k, v, mask)
        _, _, mask_new = out
        prefix_len = int(k.shape[-2] - q.shape[-2])
        positions = [int(p) for p in bank.positions]
        live = [int(p) for p in bank.live]
        live_mask = mask_new[..., prefix_len:] if prefix_len else mask_new
        key = (tuple(positions), tuple(live))
        if key != self._forward_key:
            self._forward_key = key
            self._reference = live_mask.detach().clone()
            violations = common.audit_bool_visibility(
                live_mask, positions, live, self.block, anchor=self.origin
            )
            audited = True
        elif (live_mask.shape == self._reference.shape
              and torch.equal(live_mask, self._reference)):
            violations, audited = [], False
        else:
            violations = common.audit_bool_visibility(
                live_mask, positions, live, self.block, anchor=self.origin
            )
            audited = True
        if not bank.causal:
            violations = violations + [dict(kind="causal_flag", got=False)]
        self.records.append(
            dict(
                layer=int(layer),
                q=len(positions),
                rows=positions,
                live=live,
                prefix_len=prefix_len,
                causal=bool(bank.causal),
                audited=audited,
                violations=violations,
            )
        )
        if violations:
            raise RuntimeError(
                f"full2b Gemma layer {layer} breaks block-causal visibility: "
                f"{violations[:4]}"
            )
        return out

    def __enter__(self):
        from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV

        self._original = WaveKV.extend

        def extend(bank, layer, q, k, v, mask=None):
            return self._extend(bank, layer, q, k, v, mask)

        WaveKV.extend = extend
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._original is not None:
            from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV

            WaveKV.extend = self._original
            self._original = None
        return False

    def summary(self) -> dict:
        layers = sorted({r["layer"] for r in self.records})
        bad = [r for r in self.records if r["violations"]]
        return dict(
            checks=len(self.records),
            layers=layers,
            complete_layers=len(layers) == self.layers,
            violations=bad,
            ok=not bad and len(layers) == self.layers,
        )


def _assert_llada_executor(request_cls) -> None:
    names = [cls.__name__.lower() for cls in request_cls.__mro__]
    if any("flow" in name or "w2" in name for name in names):
        raise RuntimeError(f"full2b LLaDA resolved to a Flow/W2 class: {names}")
    common.assert_not_gated_w2(route="dense_joint")


def _assert_gemma_executor() -> None:
    from experiments.t2t.serving_slots import gemma_fixed_dual_eval as gemma_eval

    names = [cls.__name__.lower() for cls in gemma_eval.AblationRequest.__mro__]
    if any("flow" in name or "w2" in name for name in names):
        raise RuntimeError(f"full2b Gemma resolved to a Flow/W2 class: {names}")
    common.assert_not_gated_w2(top_gate="eager", policy={"top_gate": "eager"})


def eval_llada(handle: dict, task: dict, prompt, *, require_dual: bool,
               moe_meta: dict | None = None) -> dict:
    """Run one frozen LLaDA task through the direct Q64 dense_joint arm."""
    from experiments.t2t.serving_slots import llada_fixed_family_eval as llada_eval

    request_cls = llada_request_class()
    _assert_llada_executor(request_cls)
    model, tok = handle["model"], handle["tok"]
    with LLaDALayerProbe(model) as layer_probe:
        row = llada_eval.evaluate_fixed(
            model,
            tok,
            task,
            prompt,
            2 * LLADA_B,
            Law(),
            ablation="00",
            request_cls=request_cls,
        )
    origin = len(prompt)
    end = origin + llada_eval.CAP
    probe = common.aggregate(
        "llada21", row["trace"], origin, end, require_dual=require_dual
    )
    probe["layer_mask"] = layer_probe.summary()
    if not probe["ok"] or not probe["layer_mask"]["ok"]:
        raise RuntimeError(f"full2b LLaDA admission probe failed: {probe}")
    if row.get("projection_modules") != 20:
        raise RuntimeError("full2b LLaDA did not observe all 20 projection modules")
    attention_mask_verified = bool(probe["ok"] and probe["layer_mask"]["ok"])
    return dict(
        model="llada21",
        index=int(task["index"]),
        dataset=task["dataset"],
        task_id=task["task_id"],
        seed=int(task["seed"]),
        offer=2 * LLADA_B,
        correct=bool(row["correct"]),
        N=int(row["N"]),
        F=int(row["F"]),
        Q=int(row["Q"]),
        decoder_Q=int(row["decoder_Q"]),
        decoder_F=int(row["F"]),
        encoder_F=0,
        encoder_Q=0,
        TPF=float(row["TPF"]),
        TE=(int(row["N"]) / int(row["decoder_Q"])) if row["decoder_Q"] else None,
        max_decoder_Q=int(row["max_decoder_Q"]),
        output_ids=list(row["output_ids"]),
        output_ids_sha256=_ids_sha(row["output_ids"]),
        failure=row.get("failure"),
        attention_mask_verified=attention_mask_verified,
        logits_equality=dict(
            checked=False,
            bitwise_equal=None,
            reason="attention-mask verification is separate from full-model logits equality",
        ),
        moe_isolation=dict(moe_meta) if moe_meta else dict(enabled=False),
        probe=probe,
        trace=row["trace"],
    )


def eval_gemma(handle, task: dict, *, require_dual: bool) -> dict:
    """Run one frozen Gemma task through the direct Q512 eager dense_joint arm."""
    from experiments.t2t.serving_slots import gemma_fixed_dual_eval as gemma_eval

    _assert_gemma_executor()
    model, proc = handle.model, handle.processor
    data = proc.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(handle.device)
    origin = int(data["input_ids"].shape[1])
    with GemmaWaveProbe(origin, len(model.model.decoder.layers)) as wave_probe:
        row = gemma_eval.audited(
            model,
            data,
            seed=int(task["seed"]),
            q=2 * GEMMA_B,
            ablation="00",
            policy={"top_gate": "eager"},
            law=Law(),
        )
    probe = common.aggregate(
        "gemma", row["trace"], origin, origin + GEMMA_CAP, require_dual=require_dual
    )
    probe["wave_mask"] = wave_probe.summary()
    if not probe["ok"] or not probe["wave_mask"]["ok"]:
        raise RuntimeError(f"full2b Gemma admission probe failed: {probe}")
    bad_routes = sorted(
        {e.get("route") for e in row["trace"]}
        & set(common._GATED_ROUTES)
    )
    if bad_routes:
        raise RuntimeError(f"full2b Gemma took gated/W2 routes: {bad_routes}")
    if row.get("projection_modules") != 85:
        raise RuntimeError("full2b Gemma did not observe all 85 projection modules")
    ids = list(row["output_ids"])
    tok = proc.tokenizer
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    special = set(tok.all_special_ids) | eos | {model.generation_config.pad_token_id}
    n = sum(i not in special for i in ids)
    score = scoring.score(tok.decode(ids, skip_special_tokens=True), task)
    decoder_q = int(row["decoder_Q"])
    attention_mask_verified = bool(probe["ok"] and probe["wave_mask"]["ok"])
    return dict(
        model="gemma",
        index=int(task["index"]),
        dataset=task["dataset"],
        task_id=task["task_id"],
        seed=int(task["seed"]),
        offer=2 * GEMMA_B,
        correct=bool(score["correct"]),
        N=int(n),
        F=int(row["F"]),
        Q=int(row["Q"]),
        decoder_Q=decoder_q,
        decoder_F=int(row["decoder_F"]),
        encoder_F=int(row["encoder_F"]),
        encoder_Q=int(row["encoder_Q"]),
        TPF=(n / row["F"]) if row["F"] else None,
        TE=(n / decoder_q) if decoder_q else None,
        max_decoder_Q=int(row["max_decoder_Q"]),
        output_ids=ids,
        output_ids_sha256=_ids_sha(ids),
        score=score,
        attention_mask_verified=attention_mask_verified,
        logits_equality=dict(
            checked=False,
            bitwise_equal=None,
            reason="attention-mask verification is separate from full-model logits equality",
        ),
        probe=probe,
        trace=row["trace"],
    )
