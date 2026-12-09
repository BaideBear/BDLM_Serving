# P4 design note: read side on the persistent page table

## Why

BS256 replay profile (run-prof256c, steady waves >=128 active):

| stage | ms/wave |
|---|---:|
| driver_forward (GPU wait included) | 84.3 |
| model launch | 12.0 |
| menu (quoting) | 11.2 |
| execute (sampling + settle) | 9.6 |
| build_plan | 8.1 |
| row_receipt | 6.4 |
| step | 5.2 |
| tx_attach | 4.6 |
| select | 3.2 |
| call_plan / planner | 1.5 / 1.0 |

build_plan + row_receipt + tx_attach = 19.1 ms/wave, and each of them walks or
materialises O(context) data per request: the resident tuple, the per-group
read map (positions + slots), and the FA2 metadata upload. Verified neutral
work: `SDAR_FAST_READS` removed one of the two walks and moved nothing
(147.38 s, same trajectory), so the cost is the *materialised read map and its
upload*, not the walk.

## What

Attention consumes KV locations from SGLang's persistent page table
(`req_to_token_pool.req_to_token[req_pool_idx, :seq_len]`) instead of a
per-wave `positions/slots` pair per group.

- receipt keeps: query_positions, writes, block_start/head_end, kv_epoch,
  seq_len; resident stays only for the strict validations.
- plan groups keep: request_index, kind, query_positions, and a
  (req_pool_idx, start, stop) read view instead of materialised arrays.
- bind: hands the page-table view to the FA2 metadata builder; the upload
  becomes a slice of an existing device tensor (or nothing when the table is
  already resident), not a fresh 150k-int64 buffer per wave.

## Gates

1. Byte-for-byte: same outputs on the 1024-request BS256 queue as 147.33 s run
   (951 / 1,505,055 / 249,371) plus identical per-wave read sets on a sampled
   200-wave audit against the current `_resolve_read`.
2. Throughput: must beat 1,625.5 delivered tok/s by more than the 1% noise band
   (equivalently <= 127.9 s at the current token count, after the remaining
   host items), and must not change any budget decision.
3. Applies to both models: the receipt/plan path is shared with LLaDA; the
   read view must be model-agnostic.

## Risks

- The FA2 metadata builder is inside the SGLang patch; the change must land in
  `integrations/sglang/0002-bdlm-mixedq-transport.patch` and in the installed
  tree on n164, with a reinstall step.
- Dirty/unpermitted rows and stale epochs currently appear as `excluded` in the
  read map; the page-table view must preserve that exclusion or prove it can
  never fire in FAST mode.
- KV reclaim/rebind changes slots; the view must be invalidated by the lease
  generation that already exists on the request pool.

## Estimated

~10-12 ms/wave (about 10 s on the 942-wave run): 147.3 -> ~137 s, and it is the
only remaining single item above the noise floor. P2/P3 are now estimated at
1-3 s each and need paired repeats to confirm.

## Feasibility check (code inspection, 2026-12-09)

`bind()` in `bdlm_serving/runtime/mixedq_srt.py` already receives
`plan.group_read_slots` (the flat per-group slot concatenation that costs the
wave) and `[(g.request_index, g.read.positions)]`, and hands both to
`_bind_layout`. `ForwardBatch.req_to_token_pool` is available at that point, so
the page-table path can be expressed as: one `(req_pool_idx, start, stop)` per
group plus the request's `seq_len`, and `_bind_layout` slices
`req_to_token[req_pool_idx, :stop]` instead of consuming the flat slot list.
No new plumbing is required to reach the table; the work is inside
`_bind_layout`'s metadata construction and in keeping the `excluded`
(dirty/stale) rows out of the sliced view.

## Cost measurement of the read map (2026-12-09, local, toy state)

At a 580-position context, one request costs

- `_resident_slots` (builds the ResidentSlot tuple): 41.8 us
- `_resolve_read` (materialises positions + slots): 130.4 us

and expressing `_resolve_read` as a filtered comprehension instead of the
branch loop only moves it to 125.9 us (-3.5%): the cost is the O(context)
scan itself, not the Python form of it. At 189 requests and an average context
near 250 positions this reproduces the profiled 14.5 ms/wave
(`row_receipt` 6.4 + `build_plan` 8.1).

Conclusion: no amount of rewriting the scan removes it; only dropping the
materialisation (page-table view) does.

## Exact implementation point (code inspection)

The consumer is `GroupedAttention` (`bdlm_serving/runtime/mixedq_backends.py:51`).
FAST mode still feeds it `reads` (the per-group slot lists), and
`_packed_triton_metadata` flattens them into one Python tuple per wave:

    values = (*qptr, *kptr, *(slot for group in self.reads for slot in group), *zeros)
    torch.tensor(values, dtype=torch.int32).to(device, non_blocking=True)

At ~250 positions x 189 requests that is ~47k ints built on the host and
uploaded every wave - the tx_attach cost. The page-table version replaces
`reads` with `(owner_rows, seq_lens)` and builds the same metadata from
`table[owner_rows, :max_k]` (already device-resident), keeping `kptr` from
`seq_lens` and `qptr` unchanged. `_bind_layout` already holds
`fb.req_to_token_pool.req_to_token` and `owners`, so no new plumbing is needed;
the work is confined to `GroupedAttention.__init__/_packed_triton_metadata`
plus the two call sites in `_bind_layout`.

## Open semantics question: dirty rows

`_resolve_read` deliberately drops rows that are built-but-unaccepted
(`dirty and not allow_dirty_reads`), and SDAR runs with `allow_dirty_reads=False`.
Those rows live inside the current block (positions < head_end), so they *are*
inside the page-table slice `table[owner, :stop]`. A naive page-table read would
let attention see unaccepted KV - a semantic change, not a refactor.

Two ways out, both inside our own bind (no algorithm change):

1. **Sentinel + restore**: before the forward, scatter slot 0 (SRT's dummy row)
   into `table[owner, dirty_positions]`, build the metadata from the sliced
   page table, and restore the saved values after the forward. Restore needs a
   post-forward hook on `fb.bdlm_mixedq` (the attention object already runs per
   layer, so a small refcounted restore at the end of the last layer is enough).
2. **Stop at the last accepted position per group**: only valid if the dirty
   rows are a tail of the block; they are not (accepted rows are chosen by
   confidence inside the block), so this does not work.

Recommendation: option 1, gated behind `MIXEDQ_PT_READS=1`, with the acceptance
gate being byte-identical outputs on the 1024-request BS256 queue plus a
200-wave audit that the effective read set (page-table slice minus sentinels)
equals today's `reads`.

## Negative result: the page-table view cannot drop the host list (2026-12-09)

Probe on the full BS256 run (`SDAR_DIRTY_PROBE=1`, 147.77 s, same trajectory):
of 195,553 request-projections, **186,137 (95.2%)** carry dirty context rows
that today's read map excludes; 319,294 rows in total, i.e. 1.6 per projection.

That breaks the page-table idea as designed: the slice `table[owner, :stop]`
contains those rows, and they must be *removed*, not masked - a key with a
dummy slot still contributes an attention score, so zeroing the slot does not
reproduce "row absent". Compaction needs the list of valid positions, which is
the O(context) host structure we were trying to delete. Keeping the rows is a
semantic change.

Conclusion: the read-map materialisation is intrinsic to the sparse read
semantics (95% of projections are sparse). The remaining lever is to make the
per-position work cheap, not to delete it - see the compact-array alternative:

## Compact-array read map (replaces P4)

Today: `resident` is a tuple of `ResidentSlot` objects; `_resolve_read` pays
~224 ns/position (attribute access + set membership + append).

Alternative: the receipt carries `head` (all positions below it are resident),
the current block's paid positions (<= 32), the dirty set, and the slot array.
Then

    positions = [p for p in range(head) if p not in dirty] + [paid block rows < stop, minus dirty]
    slots = [slots[p] for p in positions]

is two int-only comprehensions (~50 ns/position) and also removes
`_resident_slots`' 41.8 us object build. Measured ceiling: resolve 56 us ->
~12 us at context 250 (x4.7), i.e. ~7 ms/wave, plus row_receipt's object layer.
Gate: FAST mode only, byte-identical outputs, `MIXEDQ_COMPACT_READS=1`.

## Negative result: compact arrays only buy 18% (2026-12-09)

Implemented `_compact_read_map` (contiguous prefix + paid block rows, no
ResidentSlot objects) and benchmarked it against `_resolve_read` on the same
580-position state: **128.4 us -> 105.7 us (-18%)**, identical positions/slots.
The per-element cost is the Python comprehension itself (~100-200 ns/element),
not the object layer, so dropping the objects does not move the needle.

To actually beat it the read set has to stay vectorised all the way into the
tensor builder (`numpy` slice -> `torch.from_numpy` in
`GroupedAttention._packed_triton_metadata`), which changes the `ReadMap`
contract (array fields instead of tuples) and the validation equality checks.
Estimated ~20-25 us/request at context 250 (~5x), i.e. ~4-5 ms/wave - real but
no longer the 10 s item this note originally estimated.

Status: reverted; the read side stays as is until the vectorised contract is
designed with the LLaDA path (which shares `ReadMap`) in mind.
