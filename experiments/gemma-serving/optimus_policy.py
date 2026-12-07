"""CPU decision policies that adapt Optimus 7343a37 to Gemma B=256.

No LMDeploy, torch, CUDA, or model weights are used.  The only inputs are the
calibrated fwd/unmask estimators and the current active batch size.

Two paths are deliberately separate:

* ``GemmaOptimusProxy`` reuses the real LLaDA 2.1-mini calibration and maps
  IBS chunks 4/8/16/32 by width ratio 8 to 32/64/128/256.  It is a decision
  proxy, not a Gemma throughput claim.
* ``GemmaOptimusDirect`` accepts only Gemma-specific artifacts.  If they are
  absent it raises ``MissingCalibration`` instead of using SDAR/LLaDA
  defaults.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import optimus_elastic as oe  # noqa: E402  (same-directory CPU module)


@dataclass(frozen=True)
class GemmaDecision:
    """One batch-wide Optimus decision, with enough provenance to audit it."""

    batch_size: int
    gemma_q: int
    llada_chunk: int | None
    calibration: str
    gemma_calibrated: bool
    trace_unit: str
    fwd_sha256: str | None
    unmask_sha256: str | None
    warnings: tuple[str, ...] = ()
    trace: tuple[oe.ChunkRow, ...] = ()


def active_count(requests: Iterable[Any] | int) -> int:
    """Count active requests from ints, dicts, or objects with ``active``."""
    if isinstance(requests, bool):
        raise TypeError("requests must not be a bool")
    if isinstance(requests, int):
        return requests
    total = 0
    for request in requests:
        if isinstance(request, dict):
            active = bool(request.get("active", True))
        else:
            active = bool(getattr(request, "active", True))
        if active:
            total += 1
    return total


def _validate_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError(f"batch_size must be an int, got {batch_size!r}")
    return batch_size


class GemmaOptimusProxy:
    """LLaDA-calibrated Optimus decision mapped to Gemma B=256.

    This is the only path that can run today without a Gemma calibration.  It
    keeps ``gemma_calibrated=False`` and records the LLaDA source digests.
    """

    calibration_name = "llada21-mini-proxy"

    def __init__(self, calibration: oe.Calibration):
        self.calibration = calibration
        self.scheduler = oe.build_ibs_scheduler(calibration)

    @classmethod
    def from_default_calibration(cls) -> "GemmaOptimusProxy":
        return cls(oe.load_calibration())

    def decide(self, batch_size: int) -> GemmaDecision:
        batch = _validate_batch_size(batch_size)
        llada_chunk = self.scheduler.schedule(batch)
        gemma_q = oe.map_llada_chunk_to_gemma(llada_chunk)
        trace = self.scheduler.trace(batch) if batch > 0 else ()
        warnings = tuple(
            dict.fromkeys(
                self.calibration.warnings
                + (
                    "proxy decision: LLaDA IBS chunk x8; "
                    "Gemma-specific token-total calibration is absent",
                )
            )
        )
        return GemmaDecision(
            batch_size=batch,
            gemma_q=gemma_q,
            llada_chunk=llada_chunk,
            calibration=self.calibration_name,
            gemma_calibrated=False,
            trace_unit="llada_tokens",
            fwd_sha256=self.calibration.fwd_sha256,
            unmask_sha256=self.calibration.unmask_sha256,
            warnings=warnings,
            trace=trace,
        )

    def decide_from_requests(self, requests: Iterable[Any] | int) -> GemmaDecision:
        return self.decide(active_count(requests))


class GemmaOptimusDirect:
    """Gemma-calibrated Optimus decision.

    This is intentionally strict: construct it with explicit estimators, or
    use ``from_directory`` with both Gemma artifacts present.  There is no
    implicit SDAR/LLaDA fallback.
    """

    calibration_name = "gemma-direct"

    def __init__(
        self,
        fwd: oe.LinearForwardTimeEstimator,
        unmask: oe.InterpolatingUnmaskEstimator,
        *,
        warnings: Sequence[str] = (),
    ):
        self.fwd = fwd
        self.unmask = unmask
        self.warnings = tuple(warnings)
        self.scheduler = oe.ChunkedDecodeScheduler(
            fwd,
            unmask,
            min_chunk_size=min(oe.GEMMA_IBS_TIERS),
            max_chunk_size=max(oe.GEMMA_IBS_TIERS),
            chunk_sizes=oe.GEMMA_IBS_TIERS,
        )

    @classmethod
    def from_directory(
        cls,
        estimator_dir: str | Path,
        *,
        tp: int = 1,
        dataset: str = "sharegpt",
    ) -> "GemmaOptimusDirect":
        resolved = oe.resolve_estimator_artifacts(
            estimator_dir,
            model_key="gemma",
            tp=tp,
            dataset=dataset,
            require_model=True,
        )
        fwd, unmask = oe.load_artifact_pair(
            resolved.fwd_path, resolved.unmask_path
        )
        return cls(fwd, unmask)

    def decide(self, batch_size: int) -> GemmaDecision:
        batch = _validate_batch_size(batch_size)
        gemma_q = self.scheduler.schedule(batch)
        trace = self.scheduler.trace(batch) if batch > 0 else ()
        return GemmaDecision(
            batch_size=batch,
            gemma_q=gemma_q,
            llada_chunk=oe.llada_chunk_for_gemma_tier(gemma_q),
            calibration=self.calibration_name,
            gemma_calibrated=True,
            trace_unit="gemma_rows",
            fwd_sha256=self.fwd.provenance.sha256,
            unmask_sha256=self.unmask.provenance.sha256,
            warnings=self.warnings,
            trace=trace,
        )

    def decide_from_requests(
        self, requests: Iterable[Any] | int
    ) -> GemmaDecision:
        return self.decide(active_count(requests))


class FixedGemmaPolicy:
    """A fixed-tier control; useful for same-shape comparisons."""

    calibration_name = "fixed"

    def __init__(self, gemma_q: int, *, allow_2b: bool = False):
        legal = set(oe.GEMMA_IBS_TIERS)
        if allow_2b:
            legal.add(2 * oe.GEMMA_BLOCK_WIDTH)
        if isinstance(gemma_q, bool) or gemma_q not in legal:
            raise ValueError(
                f"fixed Q {gemma_q!r} is not in {sorted(legal)} "
                f"(allow_2b={allow_2b})"
            )
        self.gemma_q = gemma_q
        self.allow_2b = allow_2b

    def decide(self, batch_size: int) -> GemmaDecision:
        batch = _validate_batch_size(batch_size)
        return GemmaDecision(
            batch_size=batch,
            gemma_q=self.gemma_q,
            llada_chunk=oe.llada_chunk_for_gemma_tier(self.gemma_q),
            calibration=self.calibration_name,
            gemma_calibrated=False,
            trace_unit="fixed",
            fwd_sha256=None,
            unmask_sha256=None,
            warnings=() if not self.allow_2b else ("fixed 2B tier is not an IBS tier",),
            trace=(),
        )

    def decide_from_requests(
        self, requests: Iterable[Any] | int
    ) -> GemmaDecision:
        return self.decide(active_count(requests))


def _main() -> None:
    proxy = GemmaOptimusProxy.from_default_calibration()
    print("batch  llada_chunk  gemma_q  calibrated")
    for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        decision = proxy.decide(batch)
        print(
            f"{batch:5d}  {decision.llada_chunk:11d}  "
            f"{decision.gemma_q:7d}  {decision.gemma_calibrated}"
        )
    print("proxy warnings:")
    for warning in proxy.decide(1).warnings:
        print(f"- {warning}")


if __name__ == "__main__":
    _main()
