# Original Optimus: same-input attention error

All five backends passed all 15 single-layer BF16 cases on n164 H800 GPU 0.
Original Optimus's largest token-row relative L2 error was **0.2304% vs
FP32** and **0.3944% vs any tested peer**. This qualifies the original
operator on the tested representable layouts, not in a model or production
KV allocator. No timings were collected.

## Worst case across the matrix

Each column takes its own worst case. A row is one query token with all 16
heads concatenated; relative L2 uses the reference row norm. Absolute error
is the largest scalar difference.

| Backend vs FP32 | Max row relative L2 | Min row cosine | Max abs |
|---|---:|---:|---:|
| Original Optimus | 0.2304% | 0.99999732 | 0.005011 |
| SGLang Triton | 0.2383% | 0.99999714 | 0.005011 |
| FlashInfer FA2 | 0.3333% | 0.99999434 | 0.004744 |
| SGLang FA3 | 0.2282% | 0.99999738 | 0.005011 |
| FlashInfer Unified | 0.3318% | 0.99999452 | 0.004744 |

| Original Optimus vs peer | Max row relative L2 | Min row cosine | Max abs |
|---|---:|---:|---:|
| SGLang Triton | 0.2931% | 0.99999565 | 0.003906 |
| FlashInfer FA2 | 0.3796% | 0.99999279 | 0.007812 |
| SGLang FA3 | 0.2890% | 0.99999589 | 0.003906 |
| FlashInfer Unified | 0.3944% | 0.99999231 | 0.007812 |

The runner's thresholds against FP32 were 2% max row relative L2, 0.999
min row cosine, and 0.025 max abs. The [JSON receipt](optimus-operator-error.json)
contains all per-shape metrics and paired differences.

## Workloads and controls

- Geometry: 16 Q heads, 4 KV heads, head dimension 128, B32, seed 4179.
- Q4, Q8, Q16, and Q32 each use one block with 32 or 2080 visible KV rows.
  Q64 is one legal open-tail request with two Q32 groups, reading (32, 64)
  or (2080, 2112) KV rows. The head cannot see the tail; the tail can see
  the head.
- Uniform `(16,16,16,16)` vs mixed `(32,16,8,8)` fixes total Q at 64,
  identical KV content, page assignments, and visible QK pairs for each
  KV length. The grouping of the same flat Q tensor changes by design.
  A separate `(4,16)` case uses 55 KV tokens per group to test an ignored
  final-page suffix.
- Within a case all five kernels read the same BF16 Q and the same
  physical K/V buffers, checked for mutation. Optimus reads scattered
  32-token pages; peers use page-size-one views of the same storage, not
  repacked K/V. The independent FP32 oracle casts the same BF16 inputs
  before dense attention, with TF32 disabled and an absolute B32 mask.
  Finite sentinel values fill unread slots.

These fixtures are synthetic resident KV and have no KV allocation or
writeback in the operator call. They do not establish end-to-end parity
or support for arbitrary token-index holes between pages. Original
Optimus was not adapted to read page-size-one KV.

## Source and reproduction

The Optimus checkout is `$D/optimus-pinned` at
`7343a37b2a69337caa452f17b59727dc6665f039` (LMDeploy 0.11.1).
`native_arm(contract).prepare(device)` uses the shared standalone loader.
It audits the Git pin and source hashes, rechecks the bytes of
`pagedattention.py` and its upstream CUDA `utils.py`, and executes those
files unchanged in an isolated module namespace. The only shim maps
`lmdeploy.utils.get_logger` to `logging.getLogger` inside the kernel module.
The regular LMDeploy package import reaches `mmengine`, which is not
installed in the pinned environment. No LMDeploy package initializer,
engine, or scheduler is needed here.

```bash
D=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
DEPS=/data1/project_data/gx-loopep-20261119/fastenv
cd "$D"
export MIXEDQ_PY="$D/venv/bin/python" OPTIMUS_ROOT="$D/optimus-pinned"
export PYTHONPATH="$D/sglang-pinned/python:$DEPS/lib/python3.12/site-packages"
export PATH="$DEPS/bin:$PATH"  # Includes ninja for FlashInfer.
export GPU=0 MIXEDQ_ENTRY=tools.mixedq_optimus_error BACKEND_TIMEOUT=300
export RESULT_DIR="$D/optimus-operator-error-$(date +%s)"
bash tools/mixedq_h800_screen.sh optimus
```

Successful receipt: `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/optimus-operator-error-1796140440/optimus.json`
(SHA-256 `00b3569d9766686779930e20dea00141692da61a6918b0933328384ad6026029`).
`optimus.log` and `code.sha256` are in the same directory. The earlier run
`optimus-operator-error-1796140304` lacked `ninja` on `PATH`; its FA2 and
Unified arms did not execute and are excluded from the tables. The guard
restored the GPU 0 holder after the successful run.
