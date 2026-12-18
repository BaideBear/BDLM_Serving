"""Toggle and verify the native LLaDA prefill check path within one loaded engine."""

from contextlib import contextmanager
import os


OVERLAP = "slo-pd-overlap-prefill"
_STATIC_CHECKS = None


@contextmanager
def defer_prompt_validation(enabled):
    variable = "SCHEDULER_DEFER_LAST_PROMPT_CHECK"
    original = os.environ.get(variable)
    os.environ[variable] = "1" if enabled else "0"
    try:
        yield
    finally:
        if original is None:
            del os.environ[variable]
        else:
            os.environ[variable] = original


def static_audit_active():
    return _STATIC_CHECKS is not None


def note_static_prefill(deferred):
    global _STATIC_CHECKS
    if deferred and _STATIC_CHECKS is not None:
        _STATIC_CHECKS += 1


def prove_overlap(replay):
    global _STATIC_CHECKS
    fingerprints = []
    for enabled in (False, True):
        _STATIC_CHECKS = 0
        try:
            with defer_prompt_validation(enabled):
                rounds, result = replay()
            count = _STATIC_CHECKS
        finally:
            _STATIC_CHECKS = None
        output = result.get("output_per_request", result.get("gap_output_per_request"))
        if len(output or {}) != 8 or not result["allocator_restored"] or bool(count) != enabled:
            raise RuntimeError("LLaDA overlap static replay failed its work or deferred-check contract")
        paths = tuple(tuple(row[k] for k in ("actual_Q", "M2T", "prefill_F", "prefill_Q", "committed"))
                      for row in rounds)
        fingerprints.append((output, result["stop_reasons"], paths))
    if fingerprints[0] != fingerprints[1] or not fingerprints[0][2]:
        raise RuntimeError("LLaDA overlap changed complete output IDs or per-wave work")
    return {"requests": 8, "same_output_and_work": True, "static_prefill_checks": count}
