# K3 Optimus standalone attention audit

Audit date: 2026-12-01. No GPU job was run.

## Audited source

The current worktree has an uninitialized Optimus submodule at the pinned
service commit. The populated local checkout used for this audit is:

```text
Upstream:   https://github.com/dubcyfor3/Optimus
Commit:     7343a37b2a69337caa452f17b59727dc6665f039
LMDeploy:   0.11.1 (engine/lmdeploy/version.py)
License:    Apache-2.0
```

Tracked code contains no machine-specific checkout path. Supply a populated
checkout explicitly with `--root` or `OPTIMUS_ROOT`, or initialize
`third_party/Optimus` at the pinned commit.

Relevant files and SHA-256 values:

| File | SHA-256 |
|---|---|
| `engine/lmdeploy/pytorch/kernels/cuda/pagedattention.py` | `f1f24fac35f288bb75a60667b62dbcf73fcd297650730461ed2c5bc708bf9954` |
| `engine/lmdeploy/pytorch/backends/cuda/attention/default.py` | `a2a35d4b9aec093f27ce0321b4e471fc792ab8f68dde12018b23484692918720` |
| `engine/lmdeploy/pytorch/engine/engine.py` | `a842defd4e89b96f75216f7d539f8bcc29c38acfaeed37d4ef834df70568c8ae` |

This is an operator audit only. Optimus's documented model support is SDAR
and LLaDA 2.0, not LLaDA 2.1. Nothing below claims official LLaDA 2.1 model
support or end-to-end serving equivalence.

## Candidate callable

Native candidate:

```python
from lmdeploy.pytorch.kernels.cuda import ragged_paged_attention_fwd
```

Exact audited signature:

```python
ragged_paged_attention_fwd(
    q, k, v, o,
    block_offsets,
    kv_seqlens,
    q_start_loc,
    q_seqlens,
    tile_to_seq,
    seq_tile_offsets,
    max_q_seqlen,
    sm_scale=None,
    logit_softcapping=None,
    kv_layout='bshd',
)
```

Source coordinates in the pinned checkout:

- wrapper: `engine/lmdeploy/pytorch/kernels/cuda/pagedattention.py:945`
- Triton kernel: `_fwd_grouped_split_ragged_kernel` at line 453
- block-table walk: line 547 and following
- dense KV length loop: line 554
- token mask by `kv_seqlen`: line 587
- native page-size lower bound: `assert BLOCK >= 16` at line 998
- metadata builder: `engine/lmdeploy/pytorch/engine/engine.py:65`

The callable is non-causal. It masks KV positions at/after `kv_seqlens`; there
is no causal flag and no per-query visibility vector.

In the pinned Optimus backend, `ragged_paged_attention_fwd` is selected for
delayed-cache decoding and called from
`DefaultAttentionImpl._forward_decoding_delayed_cache`
(`engine/lmdeploy/pytorch/backends/cuda/attention/default.py`). That is the
variable-Q path used by chunked decode, not the uniform decode fallback.

The other close candidate, `flash_attn_with_kvcache` at line 713, is not used:
it asserts `num_tokens % batch == 0` and `max_seqlen_q == seq_len`, so it is a
uniform decoding kernel and cannot represent ragged actual Q across the
head/tail groups of a 2B request.

## Native ABI

For the strict native arm, the workload contract is:

- one logical attention group is one batch row;
- `q`: `[sum(q_len), num_heads, head_dim]`, contiguous;
- `k`: `[num_blocks, block_size, num_kv_heads, head_dim]`, contiguous;
- `v`: `[num_blocks, block_size, num_kv_heads, v_head_dim]`, contiguous;
- `o`: `[sum(q_len), num_heads, v_head_dim]`, contiguous;
- `block_offsets`: int32 `[groups, max_blocks]`, padded; each row maps logical
  KV positions to page/block ids;
- `kv_seqlens`: int32 `[groups]`, the number of visible KV tokens per group;
- `q_start_loc`: int32 `[groups]`, prefix sums of actual Q;
- `q_seqlens`: int32 `[groups]`, actual Q per group;
- `tile_to_seq`, `seq_tile_offsets`, `max_q_seqlen`: the exact delayed-cache
  metadata built by Optimus's `build_delayed_cache_ragged_metadata`;
- `visible_qk_pairs = sum(q_len * kv_len) * num_heads` is reported for strict
  workload matching; tiling/padding overhead remains a measured kernel fact;
- `sm_scale`: the layer scale, `logit_softcapping=-1.0`, `kv_layout='bshd'`;
- block size is a power of two and at least 16; BF16/FP16 tensors; no query
  padding; no gather/copy inside the timed call.

The metadata formula is reproduced in
`bdlm_serving/runtime/mixedq_optimus.py`:

```text
kv_group_num = num_heads // num_kv_heads
block_h = max(16, min(block_size, next_pow2(kv_group_num * max_q_len)))
tiles_per_group = ceil(q_len * kv_group_num / block_h)
seq_tile_offsets = prefix sums of tiles_per_group
tile_to_seq = repeat(group_id, tiles_per_group)
```

Head and tail groups can use the same block ids for a shared prefix. They are
separate batch rows with different `q_seqlens` and `kv_seqlens`; no KV is
copied or re-run.

## Native versus adapted

Native arm: `optimus_native_ragged_paged`.

### ABI limitations

The kernel is page-table based. It reads every non-final logical page as a
full `block_size` page and the final page with length `kv_seqlens % block_size`
(or a full page). It cannot skip an intra-page token or start at an arbitrary
offset inside a physical page. It also has no per-query visibility vector:
all rows in one batch row must share one visible-KV set.

### Conservative adapter support

For a non-causal group whose rows have identical visibility, the adapter uses
the ordered valid-slot sequence. It may compact missing logical positions;
it does not require `read.positions == range(read.end)`. Native support
requires only:

- all logical pages except the final page are full;
- the final logical page may be partial;
- within each page, the valid slots are prefix `0..count-1` of one physical
  block;
- physical pages may be scattered; block ids need not be consecutive;
- `block_size` is at least 16 and a power of two;
- `len(read.slots) == kv_len` and every group has one shared visibility.

Consequently a missing logical position is not automatically a blocker. For
example, slots `0..31` followed by `64..95` are accepted as physical pages
`0` then `2`; slots `0..30` are accepted as a final partial page. A hole that
leaves slots `0..4,6..31` inside one page is not representable because the
kernel cannot skip an intra-page offset.

The strict adapter is:

```python
from bdlm_serving.runtime.mixedq_optimus import (
    OptimusK3Contract,
    native_arm,
)

contract = OptimusK3Contract.from_mixedq_plan(
    plan,
    block_size=32,
    num_heads=16,
    num_kv_heads=4,
    head_dim=128,
    dtype="bfloat16",
)
arm = native_arm(contract)
prepared = arm.prepare(q.device)   # audit/import + metadata tensors, once
prepared.run(q, k_cache, v_cache, out)
```

`native_arm(...)` builds the arm without importing GPU libraries.
`arm.prepare(device)` is the single preparation step: it loads the audited
callable and creates the integer metadata tensors. `prepared.run(...)` reuses
both on every timed call; it does not re-hash the source, re-import the kernel,
or rebuild metadata. `prepare`/`run` were not executed in this audit.

Unsupported native plans raise `OptimusLayoutBlocker` with the exact group and
reason. Typical blockers:

- a hole that breaks a page prefix;
- a non-prefix partial page or an unaligned page base;
- page/block size below 16;
- per-query varying visibility inside one group;
- a full page represented by non-contiguous physical slots.

The kernel consumes `block_offsets` and `kv_seqlens`; it has no token-index
vector and no intra-page skip. An adapted arm that accepts arbitrary
token-slot lists would require a Triton/kernel metadata and load change and
must be labelled `optimus_attention_adapted`, separately from native results.
Compacting the ordered valid-slot sequence above is metadata-only: it reuses
the existing K/V blocks and does not move tensor data. Pre-gathering K/V into a
new dense arena is a different layout and is not reported as strict native.

## Provenance and no substitution

`bdlm_serving/runtime/mixedq_optimus.py` deliberately:

- reads and hashes the pinned source;
- verifies the exact 14-argument callable signature;
- verifies commit, LMDeploy version, and Apache license;
- imports only the standalone kernel module for `prepared.run`; it never
  starts an engine, scheduler, or LMDeploy serving runtime;
- rejects an imported `lmdeploy` whose source file is outside the audited
  checkout.

## Host-only checks

```bash
OPTIMUS_ROOT=/path/to/populated/Optimus python tools/mixedq_optimus_check.py --sample
OPTIMUS_ROOT=/path/to/populated/Optimus python tools/mixedq_optimus_check.py --blocker
OPTIMUS_ROOT=/path/to/populated/Optimus python tools/mixedq_optimus_check.py --json
```

The checker imports no torch/Triton/LMDeploy and launches no GPU work. It
reports the source audit, blockers, and sample strict metadata. A successful
audit is not a performance result and does not claim LLaDA 2.1 support.
`--blocker` additionally shows a dense head plan, a final-partial-page hole,
scattered physical pages, and an interior-page hole. The first three produce
strict native contracts; the interior hole produces the exact rejection.
