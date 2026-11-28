# Generated-EOS open veto in compact LLaDA Flow W2

LLaDA 2.1, one request, block size 32, hard Q64, 2,048 generated-token cap.
The stock comparator is [compact Flow W2](../llada-flow-active-w2/README.md),
not dense W2 or strict IBS. This is a successor-opening control, not an
earlier EOS stop or a new serving slot.

## Frozen 90 result

| Cohort | Correct, stock / veto | Exact output IDs | Output N, each | Actual F, each | Decoder Q, stock / veto | Macro TPF, each | Pooled TE, stock / veto | First forks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen 90 | 78 / 78 | 90 / 90 | 40,479 | 5,558 | 241,952 / 238,816 | 9.9885 | 16.730% / 16.950% | 70 |
| Original 30 | 27 / 27 | 30 / 30 | 12,778 | 1,704 | 75,872 / 74,624 | 9.8155 | 16.842% / 17.123% | 25 |
| Additional 60 | 51 / 51 | 60 / 60 | 27,701 | 3,854 | 166,080 / 164,192 | 10.0750 | 16.679% / 16.871% | 45 |
| Fresh 84 | 72 / 72 | 84 / 84 | 39,173 | 5,437 | 236,000 / 232,992 | 9.8493 | 16.599% / 16.813% | 66 |
| Reused six | 6 / 6 | 6 / 6 | 1,306 | 121 | 5,952 / 5,824 | 11.9375 | 21.942% / 22.425% | 4 |

Every matched pair has the same N, F, EOS outcome and score: zero
correctness flips, zero incomplete requests, 86 EOS and four capped
returns per arm. Q falls by 3,136 rows (1.296%), exactly 98 fewer dual-block
calls, not fewer forwards. Q is lower on 70 requests and unchanged on 20;
none increases. This is a row-count result, not a latency or throughput
claim.

## What changed

Keep the stock `.8` predicate. If it allows a **new speculative** successor,
veto the open while the current head contains an EOS in its valid generation
range. Do not count prompt positions or cap padding. The veto is not latched:
if a subsequent native edit removes EOS, the next eligible decision can
open normally. Already-resident successors, sequential head promotion,
native M2T/T2T, writeback and EOS commit are unchanged. EOS after a MASK can
veto an open but cannot by itself commit or return the head.

At the first fork the paid history and incoming head match; stock projects
64 rows and the veto projects the same 32 head rows with no successor.
For example, case #7 forks at generation tick 27 (zero-based).
[Runtime evidence](runtime.json) contains the first forks and observed worker
and returned-holder identities, not tokens or answers.

## Registration and verification

The [formal registration](registration.json) reuses stock and treatment
from the qualified H0 cases `7,13,25,33,55,71`. Their independently observed
no-op arm exactly matched stock and is not counted again. The remaining 84
are disjoint same-board pairs: 42 on n164 H0 (37 correct, 2,333 F each,
104,416 / 102,976 Q), and 42 on n164 H4 (35 correct, 3,104 F each,
131,584 / 130,016 Q). The registered prior-F loads `4683/4678` balanced
assignment; they are not the measured compact F. The 84 stock runs were
fresh, and all matched archived compact trajectories excluding timing.

F counts physical generation forwards. Q counts actual history-reading
decoder rows once per call, cross-checked against the projection at each
of 20 layers and actual KV writes. Prefill is separate; holders are not
inference. N excludes special tokens. Macro TPF is the mean per-request N/F;
pooled TE is total N divided by total Q. Stock archive parity, first forks,
EOS and token writeback were checked from the frozen raw receipts on n164.

Run `python3 summarize.py` here to validate the compact package and
recompute all cohorts without a model. [verified90.json](verified90.json)
is the unchanged sealed per-request result. [source.sha256](source.sha256)
is the original full staged manifest, not a claim that this checkout
contains every file in the historical snapshot. The seven run files in
`tools/` retain their actual staged bytes (including the old delay modules
used for common imports); the raw auditor is the exact archived copy.
These are opt-in experimental tools, not changes to default Flow W2.

Raw run root:
`n164:/data1/project_data/gx-erqw-20261123/results/llada-flow-eos-open-veto-confirm90-v1/`.
Exact staged runtime:
`n164:/data1/project_data/gx-erqw-20261123/runtime/llada-flow-eos-open-veto-confirm90-v1/`.
On n164, the raw auditor is `python -m tools.audit_llada_flow_eos_confirm90 <raw run root>`
using the original staged Python path and `BDLM_FLOW_PREFIX_SOURCE` from the
registration. It replays existing receipts without inference. The archived
GPU launcher is historical provenance, not a request to rerun.
