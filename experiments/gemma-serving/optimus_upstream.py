"""Formal-run guard for the frozen upstream Gemma IBS selection path.

The executor's elastic wrapper is allowed to choose the common budget only.
It must not own token selection, window construction, next-canvas logic or
EOS.  These hashes pin the upstream files that implement those decisions.
A formal run refuses to start if any file differs, or if the executor source
still references the old Mixed-Q ``DynamicGemmaRequest`` common-Q proxy.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping


class UpstreamMismatch(RuntimeError):
    """The formal call chain is not the frozen upstream IBS path."""


FORMAL_CONTROLLER = "elastic_ibs_fixed_visibility"

UPSTREAM_SHA256: Mapping[str, str] = {
    "experiments/t2t/serving_slots/gemma_fixed_dual.py":
        "f60babfc7c9fae074abbd84eab73eaaacc674d008dd0662941bdbaeccda6700f",
    "experiments/t2t/serving_slots/gemma_budget_family.py":
        "5bd3bce3c5ecb869b946ca8e628b0b6c1f0688a5bd011ab4ee6f80623f414501",
    "experiments/t2t/serving_slots/gemma_strict_rows.py":
        "26b4a658142913b74b9ca9f82a1acd49c47ced43b992f2f66599d098d18c31d0",
    "experiments/t2t/serving_slots/gemma_strict_request.py":
        "630433c795ae0467da80fc9993a2374839d9b3ce0e091fc67f1fd1e54ab605b5",
    "experiments/t2t/serving_slots/gemma_strict_sampler.py":
        "856a838f43df8623923e29f4530679f413020a8ec7d932e6fe05c0c3bca9f563",
    "experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py":
        "1b3daf1ac7ee06058cfeee7bfbfa45630ac9e559094c244a6154815ae89da656",
    "experiments/t2t/serving_slots/ordered_p/gemma_stock_open_parent_experts.py":
        "7c19941dfbc070c2adccb05ee10f2229bd07291a67a7e95613c35ea7051dbb52",
    "integrations/sglang/gemma_fixed.py":
        "5f94f15540e4f76eacdcd73a578a3f1271fbce651aeab6bcf2ac9dd758eb2997",
    "integrations/sglang/gemma_cohort.py":
        "dfaea5a7cf615a65d1c31f7b6d20ca31720376cc4aa884853b1250b9eff9875e",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_upstream(
    root: str | Path,
    *,
    manifest: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the verified hashes or raise on any missing/changed file."""
    base = Path(root)
    expected = UPSTREAM_SHA256 if manifest is None else manifest
    observed: dict[str, str] = {}
    mismatches: list[str] = []
    for relative, digest in expected.items():
        path = base / relative
        if not path.is_file():
            mismatches.append(f"{relative}: missing")
            continue
        actual = sha256_file(path)
        observed[relative] = actual
        if actual != digest:
            mismatches.append(f"{relative}: {actual} != {digest}")
    if mismatches:
        raise UpstreamMismatch(
            "formal Gemma IBS path is not the frozen upstream selection:\n  "
            + "\n  ".join(mismatches)
        )
    return observed


def assert_no_common_q_proxy(root: str | Path) -> None:
    """Refuse the old Mixed-Q common-Q controller in a formal executor."""
    base = Path(root) / "experiments" / "gemma-serving"
    executor = (base / "optimus_executor.py").read_text()
    ibs = (base / "optimus_ibs.py").read_text()
    banned = {
        "executor dynamic=True": "dynamic=True",
        "executor mixedq dynamic import": "mixedq_gemma_dynamic",
        "IBS mixedq dynamic import": "mixedq_gemma_dynamic",
        "IBS DynamicGemmaRequest call": "DynamicGemmaRequest(",
        "IBS projected_visibility call": "projected_visibility(",
    }
    hits = [
        label
        for label, needle in banned.items()
        if needle in (executor if label.startswith("executor") else ibs)
    ]
    if hits:
        raise UpstreamMismatch(
            "formal run refused: common-Q proxy markers remain: " + ", ".join(hits)
        )


def require_formal_controller(controller: str) -> str:
    if controller != FORMAL_CONTROLLER:
        raise UpstreamMismatch(
            f"formal run requires {FORMAL_CONTROLLER!r}, got {controller!r}"
        )
    return controller
