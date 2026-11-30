# Gemma Q128: same-H0 fixed endpoints

Reuse the historical Optimus `ibs_cap_128` at
`/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1`.
The hash-pinned handoff dispatched `gemma 0`, the launcher restricted CUDA
to `GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb`, and the logs show the H0
handoff, 90 `ibs_cap_128` completion lines and verified finish. The
standalone candidate at
`/data1/project_data/gx-erqw-20261123/results/gemma-combined-sparse-h0.q128.oWm7WLQl`
sealed all 90 cases on the same UUID. Neither endpoint was rerun.

The CPU reducer matched all frozen IDs, seeds and candidate input tensor
hashes, using the IBS launcher's exact pinned snapshot and tokenization
recipe. The IBS run did not save full input tensors or hash them live;
matching was reconstructed from that recipe and checked against its
observed prefill widths. IBS outputs were rescored using the same scorer
bytes and Math Verify 0.8.0; original scores and bills matched 90/90.
The IBS trace validates an offer of 128 on every decoder call, including
actual positions, dirty payment, re-encode boundaries and first EOS. The
cap cut 129 proposed rows to 128 in 47 calls on 42 cases. Both endpoints
ended at EOS on every request.

| Cohort | Candidate / IBS correct | Gain / loss | Delta N | Delta F | Delta decoder Q |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 90 | 82 / 79 | 7 / 4 | +1,073 | +559 | +65,087 |
| Original 30 | 26 / 25 | 3 / 2 | +139 | +135 | +18,221 |
| New 60 | 56 / 54 | 4 / 2 | +934 | +424 | +46,866 |

Deltas and quality flips are candidate minus IBS. All-90 macro TPF is
12.8716 vs 16.4082, and pooled decoder TE is 11.6016% vs 14.6899%.
`F` includes real generation re-encodes and excludes prompt prefill.
There were 81 re-encodes for the candidate and 78 for IBS, each 256 rows.
This is an endpoint comparison, not a single-factor attribution or a
replacement for the Q128 candidate's original published score.

Reproduce on n164 using the staged CPU reducer:

```bash
base=/data1/project_data/gx-erqw-20261123
rt=$base/runtime
ref=$base/results/gemma-combined-sparse-h0.q128.oWm7WLQl/source
audit=$base/results/gemma-h0-ibs-q128-audit.930J78bw
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 \
PYTHONPATH="$ref:$rt/diffusiongemma-native-20261125/deps:$rt/fixed-baseline-deps" \
"$rt/venv/bin/python" -Bu "$audit/gemma_h0_ibs_q128.py" /path/to/new-compact.json
```

The compact SHA-256 is `eb97dee24b774788417b091059e1c8f3a5f988dccd7e773c2cbac6487137e4c1`.
It contains the 90 paired bills, correctness and evidence hashes, not
tokens, answers or raw logs.
