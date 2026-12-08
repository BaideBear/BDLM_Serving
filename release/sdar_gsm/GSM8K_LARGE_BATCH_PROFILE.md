# SDAR GSM8K: where BS256 loses speedup

## Formal receipts

GSM8K 5-shot, 1,319 unique tasks, cap 512, separate 256-request warmup,
FIFO refill. Repeats count in runtime but not in quality. The SDAR Mixed-Q
arm is greedy with 0% extra time headroom. Prompt-only prefill computes all
KV rows and projects one vocabulary row per request; the microbatch limit
remains 16. Timings from the rejected four-request microbatch run are not
used. "Time/request" below is total elapsed time divided by completed
requests, not request latency.

| Maximum BS | Timed requests | SGLang token/s | Mixed-Q token/s | Speedup | SGLang ms/request | Mixed-Q ms/request |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1408 | 491.22 | 564.93 | 1.150x | 330.04 | 289.46 |
| 256 | 1536 | 492.47 | 549.13 | 1.115x | 328.89 | 297.68 |

Mixed-Q TPF increased from 243.08 to 455.95 (+87.6%), but end-to-end time
amortized over its decoder forwards increased from 401.54 to 774.99 ms/F
(+93.0%); this includes all measured work, including prefill. A higher
M2T/forward therefore does not imply a higher delivered-token/s rate.
Throughput is delivered non-special tokens divided by end-to-end wall time.

## Mixed-Q stage replay

Each BS replayed its entire registered FIFO with the original warmup on the
other H800. Output IDs, stop, decoder Q, F and M2T match the respective
formal receipts for all 1,408 and 1,536 requests. The two BS values have
different queue lengths; the rates below amortize over completed requests.
An additional 512-request replay gives both BS values identical inputs.

| Main-thread wall stage, ms/request | BS128 | BS256 | Difference |
|---|---:|---:|---:|
| Prompt prefill (inclusive) | 51.71 | 54.07 | +2.37 |
| Decode work inside `advance()` (excluding prefill) | 235.15 | 247.56 | +12.42 |
| Outside `advance()` | 2.86 | 1.07 | -1.79 |
| Entire profiled FIFO | 289.72 | 302.71 | +12.99 |

Inside the decode stage, exclusive host time in `_Driver.forward()` (not
including its separately measured callees) is 67.40 to 77.77 ms/request
(+10.37); construction of the decoder row/slot receipt is 18.10 to 20.96
(+2.86), and budget planning is 2.20 to 3.37 (+1.17). Some other stages
decrease. `_Driver.forward()` includes host work and waits for GPU results;
its exclusive host time is **not** a pure CPU measurement.

The sum of CUDA stream spans of model calls, a **separate** clock, is
44.29 to 44.50 ms/request for prefill and 64.13 to 67.59 for decoding.
Spans overlap main-thread intervals and can include launch gaps. Do not
sum the clocks or subtract one to infer CPU-only work. In the
identical-512-request replay, both BS values computed 522,853 prompt rows;
inclusive prefill took 26.71 / 26.15 s. Mean decode wave duration with a
full batch and no newly admitted prompt was 343.81 / 652.96 ms. Only
397 / 275 requests in those shortened runs match the formal trajectory at
the corresponding BS, so do not use this replay as a throughput point.

## Interpretation

The main BS256 regression within this GSM8K Mixed-Q runtime is in decode,
not additional prompt prefill. Long inputs may still magnify host work
in decode: `ServingRequest.select()` rebuilds visible keys from resident
positions and `srt_wave.execute()` checks dirty state by traversing all
initialized positions after each settlement. `_Driver.forward()` also
synchronizes for the finite-logits flag in this path. The current timing
labels support investigating these sites, not assigning the whole gap to
any one of them or to a specific kernel. Note that immutable historical
K/V values need not be copied or rewritten for these host scans to cost time.

Native timing above is an end-to-end control, not a native stage profile.
The original native ledger counts prompt and decoder rows without stage
times. The separate BS256 replay on H800-4 adds model-call CUDA spans,
host forward time, and CUDA Graph use; it is diagnostic, not a replacement
throughput point. That replay and a finer split of Mixed-Q layout versus
GPU waits are needed before attributing the gap to an attention or GEMM
kernel.

Evidence under n164 `/data1/project_data/gx-erqw-20261123/runtime/`:

- `gsm8k-sdar-native-ws2g-GNqXhEbA/native/bs{128,256}/sdar-gsm/receipt.json`
- `gsm8k-sdar-lastlogits-HCqEM6/{bs128/bs128,bs256}/sdar-gsm/receipt.json`
- `gsm8k-sdar-stage-cujHPFfe/{full-bs128,full-bs256,bs128,bs256}/stages.json`
- `gsm8k-sdar-native-stage-RuEptdQu/bs256-ws2g/` (native diagnostic, with
  the formal FlashInfer workspace). The first `bs256/` launch omitted the
  workspace override and stopped at CUDA Graph capture, before measurement.
