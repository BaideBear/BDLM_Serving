"""Compare the first frozen Q64 denoising event against serial ModelRunner."""
from __future__ import annotations

from copy import copy, deepcopy
from hashlib import sha256
from unittest.mock import patch

import torch
from torch.overrides import TorchFunctionMode


PROMPT = "List the integers from 1 to 300 in order, one integer per line. Do not skip any."
Q, SEED, CAP = 64, 20261202, 512
_ARMS = ("frozen", "srt")


def _rng_receipt(state):
    return sha256(bytes(state.tolist())).hexdigest()


class _Draws(TorchFunctionMode):
    """Observe only the two real request-generator draws, without redrawing."""

    def __init__(self, generator):
        self.generator = generator
        self.draws = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        result = func(*args, **kwargs)
        if kwargs.get("generator") is self.generator and func in (torch.multinomial, torch.randint):
            self.draws.append((func, result.detach().clone()))
        return result


def _consume_native(sampler, consume, rows, logits, **kwargs):
    with _Draws(sampler.rng) as observed:
        changes = consume(rows, logits, **kwargs)
    if [func for func, _ in observed.draws] != [torch.multinomial, torch.randint]:
        raise RuntimeError("expected one native candidate draw followed by one renoise draw")
    sampled, noise = (value.flatten().tolist() for _, value in observed.draws)
    return dict(
        clock=changes.clock,
        sampled_ids=sampled,
        renoise_ids=noise,
        accepted_mask=sampler.accepted[0, list(rows)].tolist(),
        next_ids=sampler.ids[0, list(rows)].tolist(),
        admitted=list(changes.admitted),
        edited=list(changes.edited),
        revoked=list(changes.revoked),
        rng_after=_rng_receipt(sampler.rng.get_state()),
    ), changes


def _capture(req):
    """Run the original request step once; intercept only instance boundaries."""
    sampler, book = req.sampler, req.rows
    project, consume = req._project, sampler.consume
    capture = {
        "initial_ids": sampler.ids.clone(),
        "initial_seed": sampler.rng.initial_seed(),
        "initial_rng": sampler.rng.get_state().clone(),
    }
    if req.ordinal != 0 or req.tick != 0 or sampler.age != 0 or sampler.sc or req.bank.live:
        raise RuntimeError("expected a fresh ordinal-zero request")

    def observe_project(states, positions):
        if "projection" in capture or len(states) != 1 or states[0].sampler is not sampler:
            raise RuntimeError("expected one head projection")
        result = project(states, positions)
        capture["positions"] = tuple(positions)
        capture["projection"] = result.detach().clone()
        return result

    def observe_consume(rows, logits, **kwargs):
        if "pre_rng" in capture or kwargs or not torch.equal(logits, capture["projection"]):
            raise RuntimeError("expected the first sample to consume the entire measured projection")
        capture["sample_rows"] = tuple(rows)
        capture["pre_rng"] = sampler.rng.get_state().clone()
        prototype = capture["prototype"] = copy(sampler)
        # Use the original class method in replay, not this instance's tap.
        prototype.__dict__.pop("consume", None)
        prototype.ids = sampler.ids.clone()
        prototype.accepted = sampler.accepted.clone()
        prototype.temp = deepcopy(sampler.temp)
        prototype.sc = dict(sampler.sc)
        capture["book"] = copy(book)
        capture["book"]._stamps = book._stamps.copy()
        sample, changes = _consume_native(sampler, consume, rows, logits)
        capture["observed"] = sample
        return changes

    with patch.object(req, "_project", observe_project), patch.object(sampler, "consume", observe_consume):
        event = req.step()
    if (
        "observed" not in capture
        or event["decoder_F"] != 1 or event["encoder_F"] != 0
        or event["q"] != Q or event["offer"] != Q or event["decoder_Q"] != Q
        or capture["positions"] != tuple(req.origin + row for row in capture["sample_rows"])
        or capture["positions"] != tuple(event["positions"])
        or len(capture["sample_rows"]) != Q
    ):
        raise RuntimeError("expected one cold Q64 forward and sample, without an encoder commit")
    capture["observed"]["dirty"] = sorted(book.dirty)
    capture["event"] = event
    return capture


def _replay(common, logits, rng_state):
    sampler = copy(common["prototype"])
    sampler.ids = sampler.ids.clone()
    sampler.accepted = sampler.accepted.clone()
    sampler.sc = dict(sampler.sc)
    sampler.temp = deepcopy(sampler.temp)
    sampler.rng = torch.Generator(device=sampler.ids.device)
    sampler.rng.set_state(rng_state)
    book = copy(common["book"])
    book._stamps = book._stamps.copy()
    rows = common["sample_rows"]
    idx = list(rows)
    before = sampler.ids[0, idx].clone()
    outcome, _ = _consume_native(sampler, sampler.consume, rows, logits.clone())
    book.finish(
        book._pending,
        accepted_after=outcome["accepted_mask"],
        input_changed=(before != sampler.ids[0, idx]).tolist(),
    )
    outcome["dirty"] = sorted(book.dirty)
    return outcome


def _arm_difference(left, right, positions, rows):
    """Per-stage differences in absolute coordinates."""
    fields = ("sampled_ids", "accepted_mask", "renoise_ids", "next_ids")
    if any(len(left[key]) != len(positions) or len(right[key]) != len(positions) for key in fields):
        raise RuntimeError("sample receipt did not cover the measured rows")
    out = {
        field: [p for p, a, b in zip(positions, left[field], right[field]) if a != b]
        for field in fields
    }
    absolute = dict(zip(rows, positions))
    for field in ("admitted", "edited", "revoked", "dirty"):
        out[field] = [absolute[row] for row in sorted(set(left[field]) ^ set(right[field]))]
    out["rng_after_equal"] = left["rng_after"] == right["rng_after"]
    return out


def _diagnose(captures):
    left, right = (captures[name] for name in _ARMS)
    positions, rows = left["positions"], left["sample_rows"]
    initial = {
        "initial_ids_equal": torch.equal(left["initial_ids"], right["initial_ids"]),
        "initial_seed_equal": left["initial_seed"] == right["initial_seed"],
        "initial_rng_equal": torch.equal(left["initial_rng"], right["initial_rng"]),
        "positions_equal": positions == right["positions"],
        "sample_rows_equal": rows == right["sample_rows"],
        "pre_sample_rng_equal": torch.equal(left["pre_rng"], right["pre_rng"]),
    }
    for arm in (left, right):
        sampler = arm["prototype"]
        if not torch.equal(sampler.ids, arm["initial_ids"]) or sampler.accepted.any():
            raise RuntimeError("first projection changed the cold sampler inputs")
    if not all(value for key, value in initial.items() if key != "pre_sample_rng_equal"):
        raise RuntimeError(f"frozen and serial SRT did not start from matched first-event inputs: {initial}")

    x, y = left["projection"], right["projection"]
    if (
        x.shape != y.shape or x.dtype != torch.float32 or y.dtype != torch.float32
        or not torch.isfinite(x).all() or not torch.isfinite(y).all()
    ):
        raise RuntimeError("invalid measured logits on the first event")
    top1 = {name: captures[name]["projection"].argmax(-1)[0].tolist() for name in _ARMS}
    top1_diff = [p for p, a, b in zip(positions, top1["frozen"], top1["srt"]) if a != b]
    replay = {
        logit_arm: {
            rng_arm: _replay(left, captures[logit_arm]["projection"], captures[rng_arm]["pre_rng"])
            for rng_arm in _ARMS
        }
        for logit_arm in _ARMS
    }
    diagonal = {name: replay[name][name] == captures[name]["observed"] for name in _ARMS}
    if not all(diagonal.values()):
        raise RuntimeError(f"native replay did not reproduce the actual first samples: {diagonal}")

    actual = _arm_difference(left["observed"], right["observed"], positions, rows)
    fields = sorted(key for key in left["event"].keys() | right["event"].keys()
                    if left["event"].get(key) != right["event"].get(key))
    first = next((field for field in ("sampled_ids", "accepted_mask", "renoise_ids", "next_ids", "dirty")
                  if actual[field]), None)
    if not initial["pre_sample_rng_equal"]:
        first = "pre_sample_rng"
    elif first is None and not actual["rng_after_equal"]:
        first = "rng_after"
    return dict(
        checks=initial,
        initial_ids=left["initial_ids"][0].tolist(),
        positions=list(positions),
        sample_rows=list(rows),
        projected_ids=left["initial_ids"][0, list(rows)].tolist(),
        differing_positions_coordinates="absolute",
        first_event_difference=0 if fields else None,
        event_fields_changed=fields,
        first_sampling_difference=first,
        first_sampling_difference_position=actual[first][0] if first in actual and first != "rng_after_equal" else None,
        logits=dict(shape=list(x.shape), dtype=str(x.dtype),
                    bitwise_equal=torch.equal(x.view(torch.int32), y.view(torch.int32)),
                    max_abs=(x - y).abs().max().item(),
                    top1=top1, top1_different_positions=top1_diff),
        arms={
            name: dict(
                event=captures[name]["event"],
                rng_after_init=_rng_receipt(captures[name]["initial_rng"]),
                rng_pre_sample=_rng_receipt(captures[name]["pre_rng"]),
                observed=captures[name]["observed"],
            ) for name in _ARMS
        },
        # First key is measured projection, second is the actual pre-sample RNG.
        replay=replay,
        replay_matches_observed=diagonal,
        differences=dict(
            observed=actual,
            logits_with_same_rng={
                rng: _arm_difference(replay["frozen"][rng], replay["srt"][rng], positions, rows)
                for rng in _ARMS
            },
            rng_with_same_logits={
                name: _arm_difference(replay[name]["frozen"], replay[name]["srt"], positions, rows)
                for name in _ARMS
            },
        ),
    )


def first_event(runner, checkpoint):
    """Return a JSON-ready first-step receipt; no additional model forwards for replay."""
    from transformers import AutoProcessor
    from bdlm_serving.methods.t2t.fixed_request_v1 import _execution_context
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import open_combined_request
    from .gemma_fixed import open_fixed_runner_request

    model = runner.model.hf_model
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    data = tokenize_prompt(processor, PROMPT, device=str(model.device))
    captures = {}
    for arm in _ARMS:
        before = runner.forward_pass_id
        with _execution_context(model, SEED):
            if arm == "frozen":
                req = open_combined_request(model, data, q=Q, seed=SEED, cap=CAP)
                adapter = None
            else:
                req, adapter = open_fixed_runner_request(
                    runner, data, q=Q, seed=SEED, cap=CAP, request_id="first-event-q64",
                )
            captures[arm] = _capture(req)
            if not torch.equal(req.ids, data["input_ids"]):
                raise RuntimeError("first event changed the committed prompt IDs")
            if runner.forward_pass_id - before != int(arm == "srt") or (
                adapter is not None and (len(adapter.calls) != 1 or adapter.calls[0]["actual_q"] != Q)
            ):
                raise RuntimeError("unaccounted runner forward during first-event capture")
            del req, adapter
    with _execution_context(model, SEED):
        result = _diagnose(captures)
    return dict(
        scope="first Q64 frozen request event vs serial SRT",
        prompt=PROMPT, prompt_ids=data["input_ids"][0].tolist(), q=Q, seed=SEED, cap=CAP,
        sampler_seed=captures["frozen"]["initial_seed"],
        torch_version=str(torch.__version__),
        device=str(model.device), device_name=torch.cuda.get_device_name(model.device),
        **result,
    )
