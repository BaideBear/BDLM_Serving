"""CPU-only port of Optimus 7343a37 elastic chunk scheduling for Gemma B=256.

This module intentionally does not import LMDeploy, torch, or CUDA.  It reads
the same fwd/unmask JSON artifacts as ``scheduler/estimators.py`` and
reproduces ``ChunkedDecodeScheduler.schedule(batch_size)`` with plain Python.

LLaDA IBS uses chunks 4/8/16/32 with block width 32.  Gemma uses block width
256, so the width-preserving mapping is::

    4 -> 32, 8 -> 64, 16 -> 128, 32 -> 256

The 512 tier is the Mixed-Q 2B reserve, not an original Optimus IBS tier.  It
is deliberately not part of ``GEMMA_IBS_TIERS``.

The LLaDA 2.1-mini calibration in
``docs/mixedq/scheduler32/optimus-h800-calibration.json`` is a real CPU
artifact, but it is still a LLaDA calibration.  Using it for Gemma is an
explicit proxy, recorded as ``gemma_calibrated=False`` in
``optimus_policy.GemmaDecision``.  The direct Gemma path refuses to run until
Gemma-specific ``fwd_gemma_*`` / ``unmask_gemma_*`` artifacts exist.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


OPTIMUS_COMMIT = "7343a37b2a69337caa452f17b59727dc6665f039"
LLADA_BLOCK_WIDTH = 32
GEMMA_BLOCK_WIDTH = 256
WIDTH_RATIO = GEMMA_BLOCK_WIDTH // LLADA_BLOCK_WIDTH

# Original Optimus IBS chunks on LLaDA B=32.
LLADA_IBS_TIERS = (4, 8, 16, 32)
# Width-preserving Gemma B=256 image of the IBS tiers.
GEMMA_IBS_TIERS = tuple(chunk * WIDTH_RATIO for chunk in LLADA_IBS_TIERS)

DEFAULT_CALIBRATION_REL = Path(
    "docs/mixedq/scheduler32/optimus-h800-calibration.json"
)


class EstimatorFormatError(ValueError):
    """The JSON artifact is missing or has the wrong shape."""


class MissingCalibration(RuntimeError):
    """A model-specific calibration is required but absent.

    This is deliberately not a silent fallback to ``fwd_default.json`` /
    ``unmask_default.json``.  The upstream resolver falls back; that is unsafe
    for a Gemma claim because the defaults are SDAR-8B calibrations.
    """


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EstimatorFormatError(message)


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise EstimatorFormatError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class ArtifactProvenance:
    """Where an estimator artifact came from; never inferred from a filename."""

    kind: str
    artifact_type: str
    path: str | None = None
    sha256: str | None = None
    source: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass
class InterpolatingUnmaskEstimator:
    """Piecewise-linear ``chunk_size -> expected_unmask`` estimator.

    Mirrors ``scheduler.estimators.InterpolatingUnmaskEstimator`` including
    endpoint clamping and exact values at integer grid points.
    """

    points: tuple[tuple[int, float], ...]
    provenance: ArtifactProvenance

    def __post_init__(self) -> None:
        _require(bool(self.points), "unmask estimator needs at least one point")
        xs = [point[0] for point in self.points]
        _require(
            all(b > a for a, b in zip(xs, xs[1:])),
            f"unmask chunk sizes must be strictly increasing: {xs!r}",
        )
        _require(xs[0] >= 0, f"unmask chunk sizes must be non-negative: {xs!r}")
        _require(
            all(math.isfinite(float(y)) and float(y) >= 0.0 for _, y in self.points),
            "unmask values must be finite and non-negative",
        )
        self._xs = tuple(float(x) for x in xs)
        self._ys = tuple(float(y) for _, y in self.points)

    @classmethod
    def from_artifact(
        cls,
        payload: dict,
        *,
        path: str | None = None,
        sha256: str | None = None,
    ) -> "InterpolatingUnmaskEstimator":
        if not isinstance(payload, dict):
            raise EstimatorFormatError("unmask artifact must be a JSON object")
        artifact_type = payload.get("artifact_type")
        _require(
            artifact_type == "dense_unmask_estimator",
            "unmask artifact_type must be 'dense_unmask_estimator', "
            f"got {artifact_type!r}",
        )
        raw_points = payload.get("values") or payload.get("points") or []
        _require(isinstance(raw_points, list) and raw_points, "unmask values are empty")
        points: list[tuple[int, float]] = []
        for item in raw_points:
            if not isinstance(item, dict):
                raise EstimatorFormatError("unmask points must be objects")
            if "chunk_size" not in item or "expected_unmask" not in item:
                raise EstimatorFormatError(
                    "unmask points need chunk_size and expected_unmask"
                )
            chunk = item["chunk_size"]
            if isinstance(chunk, bool) or not isinstance(chunk, int):
                raise EstimatorFormatError(f"chunk_size must be int, got {chunk!r}")
            points.append((chunk, _finite(item["expected_unmask"], "expected_unmask")))
        points.sort()
        source = payload.get("source")
        warnings: list[str] = []
        if isinstance(source, str) and "sdar" in source.lower():
            warnings.append(
                "unmask artifact source names SDAR-8B; the values are being "
                "used as the LLaDA calibration recorded by the run path"
            )
        return cls(
            points=tuple(points),
            provenance=ArtifactProvenance(
                kind="unmask",
                artifact_type=str(artifact_type),
                path=path,
                sha256=sha256,
                source=source if isinstance(source, str) else None,
                warnings=tuple(warnings),
            ),
        )

    def __call__(self, chunk_size: float) -> float:
        x = float(chunk_size)
        if not math.isfinite(x):
            raise ValueError(f"chunk_size must be finite, got {chunk_size!r}")
        if x <= self._xs[0]:
            return self._ys[0]
        if x >= self._xs[-1]:
            return self._ys[-1]
        index = bisect.bisect_right(self._xs, x) - 1
        x0, x1 = self._xs[index], self._xs[index + 1]
        y0, y1 = self._ys[index], self._ys[index + 1]
        if x1 == x0:
            return y0
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@dataclass
class LinearForwardTimeEstimator:
    """Smooth positive piecewise-linear forward-time estimator.

    Mirrors ``scheduler.estimators.LinearForwardTimeEstimator``.  The original
    ``__call__`` keeps a ``batch_size`` argument but ignores it; the model is
    token-count-only.  We preserve the signature for auditability.
    """

    tiny_to_small_threshold: float
    small_to_large_threshold: float
    transition_half_width: float
    low_intercept: float
    low_slope: float
    middle_slope: float
    high_slope: float
    provenance: ArtifactProvenance

    def __post_init__(self) -> None:
        self.tiny_to_small_threshold = _finite(
            self.tiny_to_small_threshold, "tiny_to_small_threshold"
        )
        self.small_to_large_threshold = _finite(
            self.small_to_large_threshold, "small_to_large_threshold"
        )
        self.transition_half_width = _finite(
            self.transition_half_width, "transition_half_width"
        )
        self.low_intercept = _finite(self.low_intercept, "low_intercept")
        self.low_slope = _finite(self.low_slope, "low_slope")
        self.middle_slope = _finite(self.middle_slope, "middle_slope")
        self.high_slope = _finite(self.high_slope, "high_slope")
        _require(
            0.0 < self.tiny_to_small_threshold < self.small_to_large_threshold,
            "expected 0 < tiny_to_small < small_to_large",
        )
        _require(
            self.transition_half_width >= 0.0,
            "transition_half_width must be non-negative",
        )
        self._mid_anchor_y = (
            self.low_intercept
            + self.low_slope * self.tiny_to_small_threshold
        )
        self._high_anchor_y = self._mid_anchor_y + self.middle_slope * (
            self.small_to_large_threshold - self.tiny_to_small_threshold
        )
        self._middle_intercept = (
            self._mid_anchor_y
            - self.middle_slope * self.tiny_to_small_threshold
        )
        self._high_intercept = (
            self._high_anchor_y
            - self.high_slope * self.small_to_large_threshold
        )
        self._first_left = (
            self.tiny_to_small_threshold - self.transition_half_width
        )
        self._first_right = (
            self.tiny_to_small_threshold + self.transition_half_width
        )
        self._second_left = (
            self.small_to_large_threshold - self.transition_half_width
        )
        self._second_right = (
            self.small_to_large_threshold + self.transition_half_width
        )
        self._first_width_inv = 1.0 / max(
            1e-9, self._first_right - self._first_left
        )
        self._second_width_inv = 1.0 / max(
            1e-9, self._second_right - self._second_left
        )

    @classmethod
    def from_artifact(
        cls,
        payload: dict,
        *,
        path: str | None = None,
        sha256: str | None = None,
    ) -> "LinearForwardTimeEstimator":
        if not isinstance(payload, dict):
            raise EstimatorFormatError("forward artifact must be a JSON object")
        artifact_type = payload.get("artifact_type")
        _require(
            artifact_type
            == "smooth_positive_piecewise_linear_forward_time_estimator",
            "forward artifact_type must be "
            "'smooth_positive_piecewise_linear_forward_time_estimator', "
            f"got {artifact_type!r}",
        )
        thresholds = payload.get("thresholds") or {}
        if not isinstance(thresholds, dict):
            raise EstimatorFormatError("forward thresholds must be an object")
        tiny = thresholds.get("tiny_to_small")
        large = thresholds.get("small_to_large")
        if tiny is None or large is None:
            raise EstimatorFormatError("forward thresholds need tiny_to_small and small_to_large")
        coefficients = payload.get("coefficients") or []
        if not isinstance(coefficients, list) or len(coefficients) != 4:
            raise EstimatorFormatError(
                f"forward coefficients must have length 4, got {coefficients!r}"
            )
        warnings: list[str] = []
        notes = payload.get("notes") or []
        if isinstance(notes, list) and any(
            "batch size is intentionally excluded" in str(note).lower()
            for note in notes
        ):
            warnings.append(
                "forward estimator is token-count-only; batch_size is accepted "
                "for compatibility and ignored"
            )
        return cls(
            tiny_to_small_threshold=_finite(tiny, "tiny_to_small"),
            small_to_large_threshold=_finite(large, "small_to_large"),
            transition_half_width=_finite(
                payload.get("transition_half_width", 0.0),
                "transition_half_width",
            ),
            low_intercept=_finite(coefficients[0], "low_intercept"),
            low_slope=_finite(coefficients[1], "low_slope"),
            middle_slope=_finite(coefficients[2], "middle_slope"),
            high_slope=_finite(coefficients[3], "high_slope"),
            provenance=ArtifactProvenance(
                kind="forward",
                artifact_type=str(artifact_type),
                path=path,
                sha256=sha256,
                source=payload.get("source")
                if isinstance(payload.get("source"), str)
                else None,
                warnings=tuple(warnings),
            ),
        )

    def __call__(
        self,
        total_tokens: float,
        batch_size: float | None = None,
    ) -> float:
        del batch_size  # Preserved for signature parity with the upstream model.
        t = float(total_tokens)
        if not math.isfinite(t):
            raise ValueError(f"total_tokens must be finite, got {total_tokens!r}")
        low_value = self.low_intercept + self.low_slope * t
        middle_value = self._middle_intercept + self.middle_slope * t
        high_value = self._high_intercept + self.high_slope * t
        if self.transition_half_width <= 0.0:
            if t <= self.tiny_to_small_threshold:
                pred = low_value
            elif t <= self.small_to_large_threshold:
                pred = middle_value
            else:
                pred = high_value
        elif t <= self._first_left:
            pred = low_value
        elif t < self._first_right:
            alpha = (t - self._first_left) * self._first_width_inv
            alpha = min(1.0, max(0.0, alpha))
            pred = (1.0 - alpha) * low_value + alpha * middle_value
        elif t <= self._second_left:
            pred = middle_value
        elif t < self._second_right:
            alpha = (t - self._second_left) * self._second_width_inv
            alpha = min(1.0, max(0.0, alpha))
            pred = (1.0 - alpha) * middle_value + alpha * high_value
        else:
            pred = high_value
        return max(1e-9, float(pred))


@dataclass(frozen=True)
class ChunkRow:
    chunk: int
    total_tokens: float
    forward_ms: float
    unmask: float
    total_unmask: float
    throughput: float


@dataclass
class ChunkedDecodeScheduler:
    """Port of ``ChunkedDecodeScheduler`` with an optional restricted grid."""

    fwd: LinearForwardTimeEstimator
    unmask: InterpolatingUnmaskEstimator
    min_chunk_size: int = 1
    max_chunk_size: int = 32
    use_fix_scheduling: bool = False
    fix_chunk_size: int = 32
    chunk_sizes: Sequence[int] | None = None

    def __post_init__(self) -> None:
        _require(
            isinstance(self.min_chunk_size, int) and self.min_chunk_size >= 1,
            "min_chunk_size must be a positive int",
        )
        _require(
            isinstance(self.max_chunk_size, int)
            and self.max_chunk_size >= self.min_chunk_size,
            "max_chunk_size must be >= min_chunk_size",
        )
        if self.chunk_sizes is None:
            self._explicit_grid = False
            self._chunks = tuple(
                range(self.min_chunk_size, self.max_chunk_size + 1)
            )
        else:
            self._explicit_grid = True
            chunks = tuple(sorted({int(chunk) for chunk in self.chunk_sizes}))
            _require(bool(chunks), "chunk_sizes must not be empty")
            _require(
                chunks[0] >= self.min_chunk_size
                and chunks[-1] <= self.max_chunk_size,
                f"chunk_sizes outside [{self.min_chunk_size}, {self.max_chunk_size}]: {chunks!r}",
            )
            self._chunks = chunks
        if self.use_fix_scheduling:
            self._clamp_chunk_size(self.fix_chunk_size)

    def _clamp_chunk_size(self, chunk_size: int) -> int:
        chunk = int(chunk_size)
        if self._explicit_grid:
            if chunk not in self._chunks:
                raise EstimatorFormatError(
                    f"fixed chunk {chunk} is not in the explicit grid {self._chunks!r}"
                )
            return chunk
        return max(self.min_chunk_size, min(self.max_chunk_size, chunk))

    def trace(self, batch_size: int) -> tuple[ChunkRow, ...]:
        """Return the full decision table for one batch size."""
        _require(
            isinstance(batch_size, int) and not isinstance(batch_size, bool),
            "batch_size must be an int",
        )
        if batch_size <= 0:
            return ()
        rows: list[ChunkRow] = []
        batch = float(batch_size)
        for chunk in self._chunks:
            total_tokens = batch * chunk
            forward_ms = self.fwd(total_tokens, batch)
            unmask = self.unmask(chunk)
            total_unmask = batch * unmask
            throughput = (
                total_unmask / forward_ms if forward_ms > 0.0 else float("-inf")
            )
            rows.append(
                ChunkRow(
                    chunk=chunk,
                    total_tokens=total_tokens,
                    forward_ms=forward_ms,
                    unmask=unmask,
                    total_unmask=total_unmask,
                    throughput=throughput,
                )
            )
        return tuple(rows)

    def schedule(self, batch_size: int) -> int:
        """Return one batch-wide chunk size, matching upstream semantics."""
        if batch_size <= 0:
            return self._chunks[-1]
        if self.use_fix_scheduling:
            return self._clamp_chunk_size(self.fix_chunk_size)
        best_chunk = self._chunks[-1]
        best_throughput = float("-inf")
        for row in self.trace(batch_size):
            if row.forward_ms > 0.0 and row.throughput > best_throughput:
                best_throughput = row.throughput
                best_chunk = row.chunk
        return self._clamp_chunk_size(best_chunk)


def map_llada_chunk_to_gemma(chunk: int) -> int:
    """Map an original LLaDA IBS chunk to the Gemma B=256 tier."""
    if isinstance(chunk, bool) or not isinstance(chunk, int):
        raise EstimatorFormatError(f"chunk must be an int, got {chunk!r}")
    if chunk not in LLADA_IBS_TIERS:
        raise EstimatorFormatError(
            f"chunk {chunk} is not an original Optimus IBS tier {LLADA_IBS_TIERS}"
        )
    gemma_q = chunk * WIDTH_RATIO
    if gemma_q not in GEMMA_IBS_TIERS:
        raise EstimatorFormatError(
            f"mapped chunk {gemma_q} is not in {GEMMA_IBS_TIERS}"
        )
    return gemma_q


def llada_chunk_for_gemma_tier(gemma_q: int) -> int | None:
    """Inverse of ``map_llada_chunk_to_gemma``; None for the 2B tier."""
    if gemma_q in GEMMA_IBS_TIERS:
        return gemma_q // WIDTH_RATIO
    return None


@dataclass(frozen=True)
class Calibration:
    path: Path
    upstream_commit: str
    model: str
    fwd: LinearForwardTimeEstimator
    unmask: InterpolatingUnmaskEstimator
    fwd_sha256: str | None
    unmask_sha256: str | None
    warnings: tuple[str, ...] = ()


def _read_json(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EstimatorFormatError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EstimatorFormatError(f"top-level JSON in {path} must be an object")
    return raw, payload


def load_calibration(
    path: str | Path | None = None,
    *,
    model: str = "llada21-mini",
) -> Calibration:
    """Load the LLaDA Optimus calibration with explicit provenance.

    The default file is the sealed calibration used by the n164 elastic runs.
    It contains both the forward and unmask artifacts, so no GPU or n164
    mount is needed for CPU decision tests.
    """
    calibration_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[2] / DEFAULT_CALIBRATION_REL
    )
    raw, payload = _read_json(calibration_path)
    protocol = payload.get("protocol") or {}
    if not isinstance(protocol, dict):
        raise EstimatorFormatError("calibration.protocol must be an object")
    upstream = protocol.get("upstream")
    if upstream != OPTIMUS_COMMIT:
        raise EstimatorFormatError(
            f"expected Optimus commit {OPTIMUS_COMMIT}, got {upstream!r}"
        )
    forward = payload.get("forward") or {}
    unmask = payload.get("unmask") or {}
    if not isinstance(forward, dict) or not isinstance(unmask, dict):
        raise EstimatorFormatError("calibration needs forward and unmask objects")
    fwd_artifact = forward.get("artifact")
    unmask_artifact = unmask.get("artifact")
    if not isinstance(fwd_artifact, dict) or not isinstance(unmask_artifact, dict):
        raise EstimatorFormatError("calibration artifacts are missing")
    fwd = LinearForwardTimeEstimator.from_artifact(
        fwd_artifact,
        path=str(calibration_path),
        sha256=forward.get("sha256"),
    )
    unmask_est = InterpolatingUnmaskEstimator.from_artifact(
        unmask_artifact,
        path=str(calibration_path),
        sha256=unmask.get("sha256"),
    )
    warnings: list[str] = []
    warnings.extend(fwd.provenance.warnings)
    warnings.extend(unmask_est.provenance.warnings)
    if protocol.get("fixed_input_len") != LLADA_BLOCK_WIDTH:
        warnings.append(
            "calibration fixed_input_len is not 32; verify it is a B32 LLaDA run"
        )
    if protocol.get("mode") != "IBS":
        warnings.append(
            f"calibration mode is {protocol.get('mode')!r}, expected 'IBS'"
        )
    return Calibration(
        path=calibration_path,
        upstream_commit=str(upstream),
        model=model,
        fwd=fwd,
        unmask=unmask_est,
        fwd_sha256=forward.get("sha256"),
        unmask_sha256=unmask.get("sha256"),
        warnings=tuple(dict.fromkeys(warnings)),
    )


@dataclass(frozen=True)
class ResolvedArtifacts:
    fwd_path: Path
    unmask_path: Path
    fwd_is_default: bool
    unmask_is_default: bool
    searched: tuple[str, ...]


def resolve_estimator_artifacts(
    estimator_dir: str | Path,
    *,
    model_key: str,
    tp: int = 1,
    dataset: str = "sharegpt",
    require_model: bool = True,
) -> ResolvedArtifacts:
    """Resolve model-specific artifacts without silently using SDAR defaults.

    Upstream ``_resolve_forward_artifact_path`` / ``_resolve_unmask_artifact_path``
    fall back to ``fwd_default.json`` / ``unmask_default.json`` when no
    model-specific file exists.  Those defaults are SDAR-8B calibrations.  For
    a Gemma or LLaDA claim this function raises unless ``require_model=False``
    is explicitly passed.
    """
    directory = Path(estimator_dir)
    fwd_names = (f"fwd_{model_key}_tp{tp}.json", f"fwd_{model_key}.json")
    unmask_names = (f"unmask_{model_key}_{dataset}.json",)
    searched = tuple(fwd_names + unmask_names + ("fwd_default.json", "unmask_default.json"))

    fwd_specific = next(
        (directory / name for name in fwd_names if (directory / name).exists()),
        None,
    )
    unmask_specific = next(
        (directory / name for name in unmask_names if (directory / name).exists()),
        None,
    )
    if fwd_specific is not None and unmask_specific is not None:
        return ResolvedArtifacts(
            fwd_path=fwd_specific,
            unmask_path=unmask_specific,
            fwd_is_default=False,
            unmask_is_default=False,
            searched=searched,
        )

    missing = []
    if fwd_specific is None:
        missing.append(f"forward ({', '.join(fwd_names)})")
    if unmask_specific is None:
        missing.append(f"unmask ({', '.join(unmask_names)})")
    if require_model:
        raise MissingCalibration(
            f"no {model_key} calibration in {directory}: missing "
            + "; ".join(missing)
            + ". Do not fall back to fwd_default.json/unmask_default.json "
            "for a model-specific claim."
        )

    fwd_default = directory / "fwd_default.json"
    unmask_default = directory / "unmask_default.json"
    if not fwd_default.exists() or not unmask_default.exists():
        raise MissingCalibration(
            f"no {model_key} calibration and no defaults in {directory}; "
            f"searched {searched!r}"
        )
    return ResolvedArtifacts(
        fwd_path=fwd_default,
        unmask_path=unmask_default,
        fwd_is_default=True,
        unmask_is_default=True,
        searched=searched,
    )


def load_artifact_pair(
    fwd_path: str | Path,
    unmask_path: str | Path,
) -> tuple[LinearForwardTimeEstimator, InterpolatingUnmaskEstimator]:
    """Load a pair of explicit artifacts and keep their file digests."""
    fwd_file = Path(fwd_path)
    unmask_file = Path(unmask_path)
    fwd_raw, fwd_payload = _read_json(fwd_file)
    unmask_raw, unmask_payload = _read_json(unmask_file)
    fwd = LinearForwardTimeEstimator.from_artifact(
        fwd_payload,
        path=str(fwd_file),
        sha256=hashlib.sha256(fwd_raw).hexdigest(),
    )
    unmask = InterpolatingUnmaskEstimator.from_artifact(
        unmask_payload,
        path=str(unmask_file),
        sha256=hashlib.sha256(unmask_raw).hexdigest(),
    )
    return fwd, unmask


def build_ibs_scheduler(
    calibration: Calibration,
) -> ChunkedDecodeScheduler:
    """Restrict the upstream decision to the four original IBS chunks."""
    return ChunkedDecodeScheduler(
        calibration.fwd,
        calibration.unmask,
        min_chunk_size=min(LLADA_IBS_TIERS),
        max_chunk_size=max(LLADA_IBS_TIERS),
        chunk_sizes=LLADA_IBS_TIERS,
    )


def _main() -> None:
    calibration = load_calibration()
    scheduler = build_ibs_scheduler(calibration)
    print(f"calibration={calibration.path}")
    print(f"upstream={calibration.upstream_commit} model={calibration.model}")
    print(f"fwd_sha256={calibration.fwd_sha256}")
    print(f"unmask_sha256={calibration.unmask_sha256}")
    for warning in calibration.warnings:
        print(f"warning: {warning}")
    print("batch  llada_chunk  gemma_q  fwd_ms  unmask  throughput")
    for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        chunk = scheduler.schedule(batch)
        gemma_q = map_llada_chunk_to_gemma(chunk)
        row = next(r for r in scheduler.trace(batch) if r.chunk == chunk)
        print(
            f"{batch:5d}  {chunk:11d}  {gemma_q:7d}  "
            f"{row.forward_ms:6.2f}  {row.unmask:6.3f}  {row.throughput:8.4f}"
        )


if __name__ == "__main__":
    _main()
