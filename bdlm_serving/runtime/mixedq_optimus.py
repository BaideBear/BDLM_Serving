"""K3 audit and strict host-side arm for Optimus paged attention.

The audited upstream is the populated Optimus checkout pinned by the service
repository at commit ``7343a37b2a69337caa452f17b59727dc6665f039``
(LMDeploy ``0.11.1``).  The candidate is the standalone Triton callable:

    lmdeploy.pytorch.kernels.cuda.ragged_paged_attention_fwd

This module is deliberately host-only.  It does not import torch, Triton, or
LMDeploy at module import, does not run a GPU job, does not start an Optimus
engine or scheduler, and does not substitute the Optimus engine for SGLang.

The native ABI can represent a compacted logical group exactly:

* query rows are packed as ``[sum(q_len), heads, head_dim]``;
* KV is a paged pool ``[blocks, block_size, kv_heads, head_dim]``;
* each logical group is one batch row with ``q_seqlens`` and ``kv_seqlens``;
* the group's ordered logical KV is a sequence of block ids in ``block_offsets``;
* the kernel is non-causal and masks positions at/after ``kv_seqlens``.

The ABI is stricter than "the whole KV sequence must be contiguous": physical
pages may be scattered.  Each logical page is read from one arbitrary physical
block, and every non-final page must contain all ``block_size`` tokens;
only the final logical page may be partial.  Within a page, the valid slots
must be the prefix ``0..count-1`` of that physical block, because the kernel
has no intra-page offset or skip.

For non-causal groups whose rows have identical visibility, the adapter may
compact the ordered valid slots.  A missing logical position is therefore not
automatically impossible: it is accepted when the remaining valid slots still
partition into full pages and an optional final partial page.  A hole that breaks a
page prefix, a non-prefix partial page, an unaligned page base, or per-query
varying visibility still requires a token-index kernel adaptation.  Such an
adapted arm would be labelled ``optimus_attention_adapted`` and would not be
the native arm.  No such patch is made here.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib.util
import inspect
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any, Sequence

from bdlm_serving.runtime.mixedq_plan import MixedQPlan


OPTIMUS_COMMIT = "7343a37b2a69337caa452f17b59727dc6665f039"
OPTIMUS_LMDEPLOY_VERSION = "0.11.1"
OPTIMUS_CALLABLE = "lmdeploy.pytorch.kernels.cuda.ragged_paged_attention_fwd"
OPTIMUS_CALLABLE_NAME = "ragged_paged_attention_fwd"
OPTIMUS_CALLABLE_ARGS = (
    "q",
    "k",
    "v",
    "o",
    "block_offsets",
    "kv_seqlens",
    "q_start_loc",
    "q_seqlens",
    "tile_to_seq",
    "seq_tile_offsets",
    "max_q_seqlen",
    "sm_scale",
    "logit_softcapping",
    "kv_layout",
)

OPTIMUS_KERNEL_REL = "engine/lmdeploy/pytorch/kernels/cuda/pagedattention.py"
OPTIMUS_CUDA_UTILS_REL = "engine/lmdeploy/pytorch/kernels/cuda/utils.py"
OPTIMUS_DEFAULT_ATTENTION_REL = (
    "engine/lmdeploy/pytorch/backends/cuda/attention/default.py"
)
OPTIMUS_ENGINE_REL = "engine/lmdeploy/pytorch/engine/engine.py"
OPTIMUS_VERSION_REL = "engine/lmdeploy/version.py"
OPTIMUS_SOURCE_SHA256 = {
    OPTIMUS_KERNEL_REL: "f1f24fac35f288bb75a60667b62dbcf73fcd297650730461ed2c5bc708bf9954",
    OPTIMUS_CUDA_UTILS_REL: "151902b3c5365c17a74fa2fba7c90e8f2aa2ac897e284b3825ffd7b394263c5a",
    OPTIMUS_DEFAULT_ATTENTION_REL:
        "a2a35d4b9aec093f27ce0321b4e471fc792ab8f68dde12018b23484692918720",
    OPTIMUS_ENGINE_REL:
        "a842defd4e89b96f75216f7d539f8bcc29c38acfaeed37d4ef834df70568c8ae",
}

DEFAULT_BLOCK_SIZE = 32
MIN_OPTIMUS_BLOCK_SIZE = 16
_NATIVE_IMPORT_LOCK = RLock()


class OptimusAuditError(ValueError):
    """Base class for K3 audit/arm rejection."""


class OptimusNativeUnavailable(OptimusAuditError):
    """The audited native callable cannot be loaded in this process."""


class OptimusLayoutBlocker(OptimusAuditError):
    """A Mixed-Q plan cannot be represented by the native paged ABI."""


class OptimusContractError(OptimusAuditError):
    """The operator workload contract is malformed or not comparable."""


def _is_int(value: object) -> bool:
    return type(value) is int


def _need_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if not _is_int(value):
        raise OptimusContractError(f"{name} must be an int")
    if minimum is not None and value < minimum:
        raise OptimusContractError(f"{name} must be >= {minimum}")
    return value


def _need_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise OptimusContractError(f"{name} must be a non-empty str")
    return value


def _as_tuple(name: str, value: Sequence[Any]) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)):
        raise OptimusContractError(f"{name} must be a sequence, not a string")
    try:
        return tuple(value)
    except TypeError as exc:
        raise OptimusContractError(f"{name} must be iterable") from exc


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_version(path: Path) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text)
    return match.group(1) if match else None


def _git_commit(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if Path(top).resolve() != root.resolve():
            return None
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _function_args(path: Path, function_name: str) -> tuple[str, ...] | None:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            return tuple(arg.arg for arg in node.args.args)
    return None


def candidate_optimus_roots(explicit: str | os.PathLike[str] | None = None):
    """Yield plausible populated Optimus checkouts, explicit one first."""

    seen: set[Path] = set()
    values = []
    if explicit is not None:
        values.append(Path(explicit))
    env_root = os.environ.get("OPTIMUS_ROOT")
    if env_root:
        values.append(Path(env_root))
    values.extend([
        Path.cwd() / "third_party" / "Optimus",
        Path(__file__).resolve().parents[2] / "third_party" / "Optimus",
    ])
    for value in values:
        try:
            path = value.expanduser().resolve()
        except OSError:
            continue
        if path in seen:
            continue
        seen.add(path)
        if (path / OPTIMUS_VERSION_REL).is_file() and (path / OPTIMUS_KERNEL_REL).is_file():
            yield path


def find_optimus_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return a populated Optimus checkout or raise a clear audit error."""

    for root in candidate_optimus_roots(explicit):
        return root
    raise OptimusNativeUnavailable(
        "No populated Optimus checkout found. Set OPTIMUS_ROOT or initialize "
        "third_party/Optimus at the pinned commit; the current worktree "
        "submodule directory may be empty."
    )


@dataclass(frozen=True)
class OptimusSourceAudit:
    """Source/ABI audit result for the pinned Optimus standalone kernel."""

    root: str | None
    available: bool
    commit: str | None
    version: str | None
    callable: str
    signature: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    license: str | None
    blockers: tuple[str, ...]

    @property
    def native_ready(self) -> bool:
        return self.available and not self.blockers

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "available": self.available,
            "commit": self.commit,
            "version": self.version,
            "callable": self.callable,
            "signature": list(self.signature),
            "source_sha256": dict(self.source_sha256),
            "license": self.license,
            "blockers": list(self.blockers),
            "native_ready": self.native_ready,
        }


def audit_optimus_source(
        root: str | os.PathLike[str] | None = None) -> OptimusSourceAudit:
    """Audit pinned source without importing or executing the kernel."""

    try:
        path = find_optimus_root(root)
    except OptimusNativeUnavailable as exc:
        return OptimusSourceAudit(
            root=None,
            available=False,
            commit=None,
            version=None,
            callable=OPTIMUS_CALLABLE,
            signature=(),
            source_sha256=(),
            license=None,
            blockers=(str(exc),),
        )

    blockers: list[str] = []
    commit = _git_commit(path)
    if commit != OPTIMUS_COMMIT:
        blockers.append(
            f"commit mismatch: expected {OPTIMUS_COMMIT}, got {commit!r}")

    version = _read_version(path / OPTIMUS_VERSION_REL)
    if version != OPTIMUS_LMDEPLOY_VERSION:
        blockers.append(
            f"LMDeploy version mismatch: expected {OPTIMUS_LMDEPLOY_VERSION}, "
            f"got {version!r}")

    kernel_path = path / OPTIMUS_KERNEL_REL
    signature = _function_args(kernel_path, OPTIMUS_CALLABLE_NAME) or ()
    if signature != OPTIMUS_CALLABLE_ARGS:
        blockers.append(
            "ragged_paged_attention_fwd signature changed: "
            f"{signature!r} != {OPTIMUS_CALLABLE_ARGS!r}")

    source_hashes: list[tuple[str, str]] = []
    for relative, expected in OPTIMUS_SOURCE_SHA256.items():
        source = path / relative
        actual = _sha256(source) if source.is_file() else None
        source_hashes.append((relative, actual or ""))
        if actual != expected:
            blockers.append(f"source hash mismatch for {relative}")

    license_path = path / "LICENSE"
    license_text = None
    if license_path.is_file():
        license_text = "Apache-2.0" if "Apache License" in license_path.read_text(
            encoding="utf-8", errors="replace")[:4000] else "other"
    else:
        blockers.append("missing LICENSE; reuse requires a license audit")

    text = kernel_path.read_text(encoding="utf-8", errors="replace")
    if "assert BLOCK >= 16" not in text:
        blockers.append("native block-size lower bound is no longer visible")
    if "block_offsets_ptr" not in text or "kv_seqlens_ptr" not in text:
        blockers.append("native paged KV ABI no longer exposes block_offsets/kv_seqlens")

    return OptimusSourceAudit(
        root=str(path),
        available=True,
        commit=commit,
        version=version,
        callable=OPTIMUS_CALLABLE,
        signature=signature,
        source_sha256=tuple(source_hashes),
        license=license_text,
        blockers=tuple(blockers),
    )


def _load_native_callable(audit: OptimusSourceAudit):
    """Load the exact audited sources without importing the LMDeploy package."""

    if not audit.native_ready:
        raise OptimusNativeUnavailable(
            "Pinned Optimus native callable is not ready: "
            + "; ".join(audit.blockers))
    root = Path(audit.root).resolve()
    kernel, util = root / OPTIMUS_KERNEL_REL, root / OPTIMUS_CUDA_UTILS_REL
    if not kernel.resolve().is_relative_to(root) or not util.resolve().is_relative_to(root):
        raise OptimusNativeUnavailable("Native kernel and CUDA utils must be inside the audited checkout")
    bodies = []
    for path, relative in ((kernel, OPTIMUS_KERNEL_REL), (util, OPTIMUS_CUDA_UTILS_REL)):
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != OPTIMUS_SOURCE_SHA256[relative]:
            raise OptimusNativeUnavailable(f"Source changed since the Optimus audit: {path}")
        bodies.append(body)
    with _NATIVE_IMPORT_LOCK:
        return _standalone_callable(kernel, util, *bodies)


@lru_cache(maxsize=4)
def _standalone_callable(kernel: Path, util: Path, kernel_body: bytes, util_body: bytes):
    package_name = "_bdlm_optimus_" + hashlib.sha256(os.fsencode(kernel)).hexdigest()[:16]
    package = ModuleType(package_name)
    package.__path__ = [str(kernel.parent)]
    logger = ModuleType("lmdeploy.utils")
    logger.get_logger = logging.getLogger

    def import_for_kernel(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name == "lmdeploy.utils" and tuple(fromlist) == ("get_logger",):
            return logger
        return builtins.__import__(name, globals, locals, fromlist, level)

    def load(module_name, path, source):
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        if path == kernel:
            # Keep the logging shim local to this module; do not shadow
            # lmdeploy in sys.modules or run any LMDeploy __init__.py.
            module.__builtins__ = dict(vars(builtins), __import__=import_for_kernel)
        sys.modules[module_name] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        return module

    names = (package_name, f"{package_name}.utils", f"{package_name}.pagedattention")
    previous = {name: sys.modules.get(name) for name in names}
    sys.modules[package_name] = package
    try:
        load(names[1], util, util_body)
        module = load(names[2], kernel, kernel_body)
        function = getattr(module, OPTIMUS_CALLABLE_NAME)
        if (tuple(inspect.signature(function).parameters) != OPTIMUS_CALLABLE_ARGS
                or Path(inspect.getfile(function)).resolve() != kernel.resolve()):
            raise OptimusNativeUnavailable("Loaded Optimus source or signature differs from the audit")
    except BaseException:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        raise
    return function


def native_callable(root: str | os.PathLike[str] | None = None):
    """Load the pinned standalone native callable, never the engine runtime.

    This performs the source audit once for this explicit load.  Timed loops
    should call ``OptimusK3NativeArm.prepare`` once and then
    ``OptimusK3PreparedArm.run`` instead of reloading/auditing per call.
    """

    return _load_native_callable(audit_optimus_source(root))


@lru_cache(maxsize=1)
def _pinned_native_source():
    audit = audit_optimus_source()
    return audit, _load_native_callable(audit)


@dataclass(frozen=True)
class OptimusK3Group:
    """One native batch row: actual Q length plus ordered physical block ids."""

    q_len: int
    kv_len: int
    block_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        _need_int("group.q_len", self.q_len, minimum=1)
        _need_int("group.kv_len", self.kv_len, minimum=1)
        object.__setattr__(self, "block_ids", _as_tuple("group.block_ids", self.block_ids))
        if any(not _is_int(block) or block < 0 for block in self.block_ids):
            raise OptimusContractError("block_ids must be non-negative ints")
        if len(set(self.block_ids)) != len(self.block_ids):
            raise OptimusContractError("block_ids must be unique inside a group")


def native_page_block_ids(slots: Sequence[int],
                          block_size: int = DEFAULT_BLOCK_SIZE) -> tuple[int, ...]:
    """Map an ordered valid-slot sequence to native physical page ids.

    Physical pages may be scattered.  All pages except the final logical page
    must be full; the final page may be partial.  Within every page the valid
    slots must be the prefix ``0..count-1`` of that physical block.
    """

    _need_int("block_size", block_size, minimum=MIN_OPTIMUS_BLOCK_SIZE)
    if block_size & (block_size - 1):
        raise OptimusLayoutBlocker("native block_size must be a power of two")
    slots = _as_tuple("slots", slots)
    if not slots:
        raise OptimusLayoutBlocker("native KV group cannot be empty")
    if any(not _is_int(slot) or slot < 0 for slot in slots):
        raise OptimusLayoutBlocker("slots must be non-negative ints")
    pages = (len(slots) + block_size - 1) // block_size
    block_ids: list[int] = []
    for page in range(pages):
        count = min(block_size, len(slots) - page * block_size)
        chunk = slots[page * block_size:page * block_size + count]
        if len(chunk) != count:
            raise OptimusLayoutBlocker(
                f"page {page}: expected {count} slots, got {len(chunk)}")
        base = chunk[0]
        if base % block_size:
            raise OptimusLayoutBlocker(
                f"page {page}: physical base {base} is not block-aligned")
        expected = tuple(range(base, base + count))
        if tuple(chunk) != expected:
            raise OptimusLayoutBlocker(
                f"page {page}: valid slots must be the prefix "
                f"{expected[0]}..{expected[-1]} of one physical block; "
                f"got {tuple(chunk)!r}")
        block_id = base // block_size
        if block_id in block_ids:
            raise OptimusLayoutBlocker(
                f"page {page}: physical block {block_id} is repeated inside one group")
        block_ids.append(block_id)
    return tuple(block_ids)


@dataclass(frozen=True)
class OptimusK3Contract:
    """Strict operator workload for the native ragged paged callable.

    Contract semantics:
    * one ``OptimusK3Group`` is one logical attention group / batch row;
    * all query rows are already packed, with no padding;
    * each group's ordered valid KV is compacted and represented only by its
      page block ids;
    * block ids may repeat across groups (head/tail shared prefix);
    * K/V are not gathered or copied inside the timed call.
    """

    groups: tuple[OptimusK3Group, ...]
    block_size: int = DEFAULT_BLOCK_SIZE
    num_heads: int = 1
    num_kv_heads: int = 1
    head_dim: int = 1
    v_head_dim: int | None = None
    dtype: str = "bfloat16"
    sm_scale: float | None = None
    logit_softcapping: float = -1.0
    kv_layout: str = "bshd"

    def __post_init__(self) -> None:
        object.__setattr__(self, "groups", _as_tuple("groups", self.groups))
        if any(not isinstance(group, OptimusK3Group) for group in self.groups):
            raise OptimusContractError("groups must contain OptimusK3Group values")
        if not self.groups:
            raise OptimusContractError("at least one operator group is required")
        _need_int("block_size", self.block_size, minimum=MIN_OPTIMUS_BLOCK_SIZE)
        if self.block_size & (self.block_size - 1):
            raise OptimusContractError("native block_size must be a power of two")
        _need_int("num_heads", self.num_heads, minimum=1)
        _need_int("num_kv_heads", self.num_kv_heads, minimum=1)
        _need_int("head_dim", self.head_dim, minimum=1)
        if self.num_heads % self.num_kv_heads:
            raise OptimusContractError("num_heads must be divisible by num_kv_heads")
        if self.v_head_dim is None:
            object.__setattr__(self, "v_head_dim", self.head_dim)
        _need_int("v_head_dim", self.v_head_dim, minimum=1)
        _need_str("dtype", self.dtype)
        if self.dtype not in ("bfloat16", "float16"):
            raise OptimusContractError(
                "strict K3 contract supports bfloat16 or float16 only")
        if self.sm_scale is not None and not isinstance(self.sm_scale, (int, float)):
            raise OptimusContractError("sm_scale must be numeric or None")
        if not isinstance(self.logit_softcapping, (int, float)):
            raise OptimusContractError("logit_softcapping must be numeric")
        if self.kv_layout != "bshd":
            raise OptimusContractError(
                "strict K3 contract uses kv_layout='bshd' only")
        for index, group in enumerate(self.groups):
            blocks = (group.kv_len + self.block_size - 1) // self.block_size
            if len(group.block_ids) != blocks:
                raise OptimusContractError(
                    f"group {index}: expected {blocks} block ids for "
                    f"kv_len={group.kv_len}, got {len(group.block_ids)}")

    @property
    def q_lens(self) -> tuple[int, ...]:
        return tuple(group.q_len for group in self.groups)

    @property
    def kv_lens(self) -> tuple[int, ...]:
        return tuple(group.kv_len for group in self.groups)

    @property
    def total_q(self) -> int:
        return sum(self.q_lens)

    @property
    def total_kv(self) -> int:
        return sum(self.kv_lens)

    @property
    def max_q_len(self) -> int:
        return max(self.q_lens)

    @property
    def max_kv_len(self) -> int:
        return max(self.kv_lens)

    @property
    def visible_qk_pairs(self) -> int:
        """Query-head x visible-key pairs, before kernel tiling."""

        pairs = sum(q_len * kv_len
                    for q_len, kv_len in zip(self.q_lens, self.kv_lens))
        return pairs * self.num_heads

    @property
    def q_start_loc(self) -> tuple[int, ...]:
        starts = [0]
        for q_len in self.q_lens[:-1]:
            starts.append(starts[-1] + q_len)
        return tuple(starts)

    @property
    def kv_group_num(self) -> int:
        return self.num_heads // self.num_kv_heads

    @property
    def block_h(self) -> int:
        return max(16, min(self.block_size,
                           _next_power_of_two(self.kv_group_num * self.max_q_len)))

    @property
    def tiles_per_group(self) -> tuple[int, ...]:
        head_rows = [q_len * self.kv_group_num for q_len in self.q_lens]
        return tuple((rows + self.block_h - 1) // self.block_h for rows in head_rows)

    @property
    def seq_tile_offsets(self) -> tuple[int, ...]:
        offsets = [0]
        for count in self.tiles_per_group[:-1]:
            offsets.append(offsets[-1] + count)
        return tuple(offsets)

    @property
    def tile_to_seq(self) -> tuple[int, ...]:
        values: list[int] = []
        for group_index, count in enumerate(self.tiles_per_group):
            values.extend([group_index] * count)
        return tuple(values)

    @property
    def max_blocks(self) -> int:
        return max(len(group.block_ids) for group in self.groups)

    @property
    def num_blocks(self) -> int:
        return max(max(group.block_ids, default=0) + 1 for group in self.groups)

    @property
    def block_offsets(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            group.block_ids + (0,) * (self.max_blocks - len(group.block_ids))
            for group in self.groups
        )

    @property
    def q_shape(self) -> tuple[int, int, int]:
        return (self.total_q, self.num_heads, self.head_dim)

    @property
    def k_shape(self) -> tuple[int, int, int, int]:
        return (self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim)

    @property
    def v_shape(self) -> tuple[int, int, int, int]:
        return (self.num_blocks, self.block_size, self.num_kv_heads,
                self.v_head_dim)

    @property
    def o_shape(self) -> tuple[int, int, int]:
        return (self.total_q, self.num_heads, self.v_head_dim)

    def metadata(self) -> dict[str, Any]:
        """Host metadata; tensorization is explicit and lazy."""

        return {
            "q_seqlens": self.q_lens,
            "kv_seqlens": self.kv_lens,
            "q_start_loc": self.q_start_loc,
            "block_offsets": self.block_offsets,
            "tile_to_seq": self.tile_to_seq,
            "seq_tile_offsets": self.seq_tile_offsets,
            "max_q_seqlen": self.max_q_len,
            "block_h": self.block_h,
            "tiles_per_group": self.tiles_per_group,
            "total_tiles": len(self.tile_to_seq),
            "kv_group_num": self.kv_group_num,
            "visible_qk_pairs": self.visible_qk_pairs,
            "q_shape": self.q_shape,
            "k_shape": self.k_shape,
            "v_shape": self.v_shape,
            "o_shape": self.o_shape,
            "block_size": self.block_size,
            "num_blocks": self.num_blocks,
            "sm_scale": self.sm_scale,
            "logit_softcapping": self.logit_softcapping,
            "kv_layout": self.kv_layout,
        }

    def tensorize(self, device: Any, *, dtype: Any = None) -> dict[str, Any]:
        """Build integer metadata tensors on ``device``; import torch lazily."""

        import torch

        int_dtype = dtype or torch.int32

        def i32(values: Sequence[int]):
            return torch.tensor(tuple(values), dtype=int_dtype, device=device)

        offsets = self.block_offsets
        max_blocks = self.max_blocks
        return {
            "q_seqlens": i32(self.q_lens),
            "kv_seqlens": i32(self.kv_lens),
            "q_start_loc": i32(self.q_start_loc),
            "block_offsets": torch.tensor(offsets, dtype=int_dtype, device=device),
            "tile_to_seq": i32(self.tile_to_seq),
            "seq_tile_offsets": i32(self.seq_tile_offsets),
            "max_q_seqlen": self.max_q_len,
            "max_blocks": max_blocks,
        }

    def strict_comparable(self, other: "OptimusK3Contract") -> bool:
        """Return whether two operator contracts are numerically comparable."""

        return (
            self.q_lens == other.q_lens
            and self.kv_lens == other.kv_lens
            and self.block_size == other.block_size
            and self.num_heads == other.num_heads
            and self.num_kv_heads == other.num_kv_heads
            and self.head_dim == other.head_dim
            and self.v_head_dim == other.v_head_dim
            and self.dtype == other.dtype
            and self.sm_scale == other.sm_scale
            and self.logit_softcapping == other.logit_softcapping
            and self.kv_layout == other.kv_layout
        )

    @classmethod
    def from_mixedq_plan(
            cls, plan: MixedQPlan, *,
            block_size: int = DEFAULT_BLOCK_SIZE,
            num_heads: int,
            num_kv_heads: int,
            head_dim: int,
            v_head_dim: int | None = None,
            dtype: str = "bfloat16",
            sm_scale: float | None = None,
            logit_softcapping: float = -1.0,
            kv_layout: str = "bshd") -> "OptimusK3Contract":
        """Build the strict native contract or raise the exact layout blocker.

        The ordered valid-slot sequence is compacted for a non-causal group
        with identical visibility.  Missing logical positions are accepted
        when the remaining slots partition into full pages and an optional
        final partial page; physical pages may be scattered.  Head/tail groups may
        revisit the same physical blocks, matching a shared prefix.
        """

        _need_int("block_size", block_size, minimum=MIN_OPTIMUS_BLOCK_SIZE)
        if block_size & (block_size - 1):
            raise OptimusLayoutBlocker("native block_size must be a power of two")
        blockers: list[str] = []
        groups: list[OptimusK3Group] = []
        for group in plan.groups:
            read = group.read
            label = f"{group.request_id}/{group.kind}"
            slots = read.slots
            try:
                block_ids = native_page_block_ids(slots, block_size)
            except OptimusLayoutBlocker as exc:
                blockers.append(f"{label}: {exc}")
                continue
            groups.append(OptimusK3Group(
                q_len=group.actual_q,
                kv_len=len(slots),
                block_ids=block_ids,
            ))
        if blockers:
            raise OptimusLayoutBlocker(
                "Optimus native ragged_paged_attention_fwd cannot represent this "
                "group as full pages and a possibly partial final page, with "
                "each page contiguous from offset 0 of an arbitrary physical "
                "block: "
                + "; ".join(blockers))
        return cls(
            groups=tuple(groups),
            block_size=block_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            dtype=dtype,
            sm_scale=sm_scale,
            logit_softcapping=logit_softcapping,
            kv_layout=kv_layout,
        )


def sample_contract() -> OptimusK3Contract:
    """Small host-only metadata contract for the audit checker."""

    q_lens = (32, 8, 64)
    kv_lens = (69, 101, 64)
    block_size = DEFAULT_BLOCK_SIZE
    groups = []
    next_block = 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        blocks = (kv_len + block_size - 1) // block_size
        groups.append(OptimusK3Group(
            q_len=q_len,
            kv_len=kv_len,
            block_ids=tuple(range(next_block, next_block + blocks)),
        ))
        next_block += blocks
    return OptimusK3Contract(
        groups=tuple(groups),
        block_size=block_size,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        dtype="bfloat16",
    )


@dataclass(frozen=True)
class OptimusK3NativeArm:
    """Strict native K3 arm. No model/engine/scheduler semantics.

    A runtime arm can carry an already verified process-local callable.
    ``prepare`` builds new device metadata for this contract.
    """

    contract: OptimusK3Contract
    audit: OptimusSourceAudit
    variant: str = "optimus_native_ragged_paged"
    _loaded_function: Any = field(default=None, repr=False, compare=False)

    @property
    def callable(self) -> str:
        return OPTIMUS_CALLABLE

    @property
    def invocation(self) -> str:
        return (
            "ragged_paged_attention_fwd(q, k_cache, v_cache, o, "
            "block_offsets, kv_seqlens, q_start_loc, q_seqlens, "
            "tile_to_seq, seq_tile_offsets, max_q_seqlen, "
            "sm_scale=..., logit_softcapping=-1.0, kv_layout='bshd')"
        )

    @property
    def host_metadata(self) -> dict[str, Any]:
        """Host description only; device tensors are built once in prepare()."""

        return self.contract.metadata()

    @property
    def adapted_blocker(self) -> str:
        return (
            "Native ABI limit: page-table only; all logical pages except the "
            "final partial page are full; within a page the valid slots must "
            "be prefix 0..count-1 of one arbitrary physical block. There is no "
            "intra-page offset/skip or per-row varying visibility. This adapter "
            "compacts missing logical positions only when the ordered valid-slot "
            "sequence partitions this way. Other cases require a separate "
            "optimus_attention_adapted kernel."
        )

    def prepare(self, device: Any, *, index_dtype: Any = None) -> "OptimusK3PreparedArm":
        """One-time callable import and metadata tensorization for timed runs."""

        function = self._loaded_function
        if function is None:
            function = _load_native_callable(self.audit)
        metadata = self.contract.tensorize(device, dtype=index_dtype)
        return OptimusK3PreparedArm(
            contract=self.contract,
            audit=self.audit,
            function=function,
            metadata=metadata,
            variant=self.variant,
        )


@dataclass(frozen=True)
class OptimusK3PreparedArm:
    """Callable plus device metadata prepared once, reusable across timed runs."""

    contract: OptimusK3Contract
    audit: OptimusSourceAudit
    function: Any
    metadata: dict[str, Any]
    variant: str = "optimus_native_ragged_paged"

    @property
    def callable(self) -> str:
        return OPTIMUS_CALLABLE

    @property
    def invocation(self) -> str:
        return (
            "ragged_paged_attention_fwd(q, k_cache, v_cache, o, "
            "block_offsets, kv_seqlens, q_start_loc, q_seqlens, "
            "tile_to_seq, seq_tile_offsets, max_q_seqlen, "
            "sm_scale=..., logit_softcapping=-1.0, kv_layout='bshd')"
        )

    def run(self, q: Any, k: Any, v: Any, o: Any = None, *,
            sm_scale: float | None = None,
            logit_softcapping: float | None = None) -> Any:
        """Run with already-prepared callable/metadata; no audit or tensor build."""

        contract = self.contract
        if self.metadata["q_seqlens"].device != q.device:
            raise OptimusContractError(
                "prepared metadata device does not match q.device")
        if tuple(q.shape) != contract.q_shape:
            raise OptimusContractError(
                f"q shape {tuple(q.shape)} != {contract.q_shape}")
        k_shape = tuple(k.shape)
        v_shape = tuple(v.shape)
        if (len(k_shape) != 4 or k_shape[1:] != contract.k_shape[1:]
                or k_shape[0] < contract.num_blocks):
            raise OptimusContractError(
                f"k shape {k_shape} cannot satisfy {contract.k_shape}")
        if (len(v_shape) != 4 or v_shape[1:] != contract.v_shape[1:]
                or v_shape[0] < contract.num_blocks):
            raise OptimusContractError(
                f"v shape {v_shape} cannot satisfy {contract.v_shape}")
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise OptimusContractError("q/k/v dtypes must match")
        if str(q.dtype) not in ("torch.bfloat16", "torch.float16"):
            raise OptimusContractError("strict K3 arm requires BF16 or FP16")
        if str(q.dtype) != f"torch.{contract.dtype}":
            raise OptimusContractError(
                f"q dtype {q.dtype} != contract dtype {contract.dtype}")
        if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
            raise OptimusContractError("strict K3 arm requires contiguous q/k/v")
        if o is None:
            o = q.new_empty(contract.o_shape)
        elif tuple(o.shape) != contract.o_shape:
            raise OptimusContractError(
                f"o shape {tuple(o.shape)} != {contract.o_shape}")
        if o.dtype != q.dtype or not o.is_contiguous():
            raise OptimusContractError("strict K3 output must match q dtype and be contiguous")
        scale = contract.sm_scale if sm_scale is None else sm_scale
        if scale is None:
            scale = contract.head_dim ** -0.5
        softcap = (contract.logit_softcapping
                   if logit_softcapping is None else logit_softcapping)
        self.function(
            q, k, v, o,
            self.metadata["block_offsets"],
            self.metadata["kv_seqlens"],
            self.metadata["q_start_loc"],
            self.metadata["q_seqlens"],
            self.metadata["tile_to_seq"],
            self.metadata["seq_tile_offsets"],
            self.metadata["max_q_seqlen"],
            sm_scale=scale,
            logit_softcapping=softcap,
            kv_layout=contract.kv_layout,
        )
        return o


def native_arm(contract: OptimusK3Contract,
               root: str | os.PathLike[str] | None = None) -> OptimusK3NativeArm:
    """Return the audited native arm without importing GPU libraries."""

    audit = audit_optimus_source(root)
    if not audit.native_ready:
        raise OptimusNativeUnavailable(
            "Pinned Optimus native callable is not ready: "
            + "; ".join(audit.blockers))
    return OptimusK3NativeArm(contract=contract, audit=audit)


def loaded_native_arm(contract: OptimusK3Contract) -> OptimusK3NativeArm:
    """Bind each shape to the same verified loaded source until worker restart."""
    # Cache the callable itself, not an audit to apply to newly read source.
    with _NATIVE_IMPORT_LOCK:
        audit, function = _pinned_native_source()
    return OptimusK3NativeArm(contract=contract, audit=audit, _loaded_function=function)


def native_arm_from_plan(plan: MixedQPlan, *,
                         root: str | os.PathLike[str] | None = None,
                         block_size: int = DEFAULT_BLOCK_SIZE,
                         num_heads: int,
                         num_kv_heads: int,
                         head_dim: int,
                         v_head_dim: int | None = None,
                         dtype: str = "bfloat16",
                         sm_scale: float | None = None,
                         logit_softcapping: float = -1.0,
                         kv_layout: str = "bshd") -> OptimusK3NativeArm:
    """Build the strict native arm from a Mixed-Q plan or raise the blocker."""

    contract = OptimusK3Contract.from_mixedq_plan(
        plan,
        block_size=block_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        dtype=dtype,
        sm_scale=sm_scale,
        logit_softcapping=logit_softcapping,
        kv_layout=kv_layout,
    )
    return native_arm(contract, root)


__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "MIN_OPTIMUS_BLOCK_SIZE",
    "OPTIMUS_CALLABLE",
    "OPTIMUS_CALLABLE_ARGS",
    "OPTIMUS_COMMIT",
    "OPTIMUS_LMDEPLOY_VERSION",
    "OptimusAuditError",
    "OptimusContractError",
    "OptimusK3Contract",
    "OptimusK3Group",
    "OptimusK3NativeArm",
    "OptimusK3PreparedArm",
    "OptimusLayoutBlocker",
    "OptimusNativeUnavailable",
    "OptimusSourceAudit",
    "audit_optimus_source",
    "candidate_optimus_roots",
    "find_optimus_root",
    "loaded_native_arm",
    "native_arm",
    "native_arm_from_plan",
    "native_callable",
    "native_page_block_ids",
    "sample_contract",
]
