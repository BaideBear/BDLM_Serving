"""Real Optimus IBS selection with an elastic common offer.

The previous executor called ``open_fixed_runner_request(..., dynamic=True)``,
which selected ``DynamicGemmaRequest``.  That controller applies the Mixed-Q
``projected_visibility`` path, so a common-Q batch was still a Mixed-Q
selection, not Optimus IBS.

This module keeps the archived Gemma IBS request/adapter:

* ``CombinedRequest._execute_offer(q)`` → the real IBS ``choose`` planner
  (``AblationRequest`` / ``FixedFamilyRequest.plan``).
* ``FixedRequestForward.project`` with ``projection_offer is None`` → the fixed
  IBS visibility branch (no ``projected_visibility``).

The only elastic degree of freedom is the common offer passed to each step.
The offer is mapped from the LLaDA IBS chunk by the width ratio ×8; the row
selection, sampler, next canvas and EOS logic remain the archived IBS ones.

No torch/SGLang import happens at module import time.  The request factory
imports the model-side base classes inside the function so the CPU tests and
``--help`` remain importable without a GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import optimus_elastic as oe  # noqa: E402


class ElasticIBSStepMixin:
    """Change the common offer without changing the IBS selection path."""

    elastic_offer: int | None = None
    single_b_observer: Any = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # CombinedRequest initializes the single-B stop only when q==B.
        # Keep that exact reference behavior for a constant non-B Q.
        if self.stop_observer is not None:
            self.single_b_observer = self.stop_observer
        self.elastic_offer = None

    def _advance(self, q: int):
        # This is the only bypass of CombinedRequest's fixed-offer check.
        if q == oe.GEMMA_BLOCK_WIDTH:
            if self.single_b_observer is None:
                self._initialize_single_b_stop()
                self.single_b_observer = self.stop_observer
            self.stop_observer = self.single_b_observer
        else:
            self.stop_observer = None
        # _execute_offer is CombinedRequest's real IBS selection body:
        # ordinary_call/choose, _apply/_close, next canvas and EOS.
        return self._execute_offer(q)

    def step(self, q: int | None = None):
        q = self.fixed_q if q is None else q
        if (
            self.status != "ready"
            or type(q) is not int
            or q not in oe.GEMMA_IBS_TIERS
        ):
            raise ValueError(
                f"expected a ready Gemma request and IBS Q in "
                f"{oe.GEMMA_IBS_TIERS}, got {q!r}"
            )
        old = self.fixed_q
        # FixedRequestForward.project reads req.fixed_q for the physical plan.
        # The planner itself receives q through _advance/_execute_offer.
        self.fixed_q = q
        self.elastic_offer = q
        try:
            return self._ablation_step(q)
        finally:
            self.fixed_q = old
            self.elastic_offer = None

    def _ablation_step(self, q: int):
        raise NotImplementedError


def open_elastic_ibs_request(
    runner: Any,
    data: dict[str, Any],
    *,
    request_id: str,
    q: int,
    seed: int,
    cap: int,
    slot_base: int = 0,
    exchange: Any = None,
    slots: Any = None,
):
    """Open the archived Gemma IBS request with an elastic common offer.

    ``FixedRequestForward`` is used with ``projection_offer`` left as None, so
    its fixed IBS visibility branch runs.  The per-step offer reaches the real
    ``choose`` planner through ``CombinedRequest._execute_offer``.
    """
    from integrations.sglang.gemma_fixed import FixedRequestForward
    from experiments.t2t.serving_slots.gemma_fixed_dual import AblationRequest
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import (
        CombinedRequest,
    )

    adapter = FixedRequestForward(
        runner, request_id, slot_base, exchange=exchange, slots=slots
    )

    class ElasticLeaf(AblationRequest):
        def _project(self, states, positions):
            return adapter.project(self, states, positions)

    class ElasticRequest(ElasticIBSStepMixin, CombinedRequest, ElasticLeaf):
        # Preserve CombinedRequest's expert grouping; its super()._project
        # dispatches to ElasticLeaf, which uses the fixed IBS visibility.
        _project = CombinedRequest._project

        def _ablation_step(self, q):
            return AblationRequest.step(self, q)

    return (
        ElasticRequest(
            runner.model.hf_model,
            data,
            q=q,
            seed=seed,
            cap=cap,
        ),
        adapter,
    )


def normalize_event(event: dict[str, Any]) -> dict[str, Any]:
    """Project an IBS event onto the selection/state fields a reference shares."""
    parts = []
    for part in event.get("parts", ()):
        parts.append(
            {
                key: part.get(key)
                for key in (
                    "ordinal",
                    "phase",
                    "rows",
                    "sampled",
                    "prefix",
                    "dirty_before",
                    "dirty_after",
                    "admitted",
                    "edited",
                    "revoked",
                    "input_changed",
                )
            }
        )
    return {
        "tick": event.get("tick"),
        "ordinal": event.get("ordinal"),
        "route": event.get("route"),
        "offer": event.get("offer"),
        "q": event.get("q"),
        "decoder_Q": event.get("decoder_Q"),
        "decoder_F": event.get("decoder_F"),
        "positions": event.get("positions"),
        "encoded": event.get("encoded"),
        "encoder_F": event.get("encoder_F"),
        "encoder_Q": event.get("encoder_Q"),
        "promoted": event.get("promoted"),
        "discarded": event.get("discarded"),
        "parts": parts,
    }


def compare_traces(
    reference: Sequence[dict[str, Any]],
    candidate: Sequence[dict[str, Any]],
    *,
    reference_tokens: Sequence[int],
    candidate_tokens: Sequence[int],
) -> dict[str, Any]:
    """Compare per-round selected positions, Q, next canvas and EOS."""
    if len(reference) != len(candidate):
        return {
            "match": False,
            "reason": f"round count {len(reference)} != {len(candidate)}",
        }
    for index, (left, right) in enumerate(zip(reference, candidate)):
        if normalize_event(left) != normalize_event(right):
            return {
                "match": False,
                "reason": f"round {index} differs",
                "round": index,
                "reference": normalize_event(left),
                "candidate": normalize_event(right),
            }
    if list(reference_tokens) != list(candidate_tokens):
        return {
            "match": False,
            "reason": "terminal token sequence differs",
            "reference_tokens": list(reference_tokens),
            "candidate_tokens": list(candidate_tokens),
        }
    return {
        "match": True,
        "rounds": len(reference),
        "tokens": list(reference_tokens),
    }
