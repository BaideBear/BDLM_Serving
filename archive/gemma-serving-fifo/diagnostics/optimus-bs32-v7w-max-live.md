# Optimus v7w BS32: independent max-live audit

The n164 GPU0 `bs32/result.json` SHA-256 is
`53bb79055a48436e403655c568f505ed62df5fc2683e36c77b751e7cc7e65c77`.
This CPU-only audit did not change that file, native Optimus, or the guard's
failed outcome. Its machine-readable receipt is
[`../optimus-bs32-v7w-independent.json`](../optimus-bs32-v7w-independent.json).

The original summarizer selected `max_live_requests` but also required a
**physical** wave of width 32. There was none: the physical decoder peak was
22. The independent audit instead verifies the configured **client** live
limit from both the FIFO dispatch ledger (1,714 of 1,744 dispatches at 32)
and overlapping request arrival/finish timestamps (32 peak; 73.33% of the
measurement wall time at 32). A physical decoder wave need not include all
live clients.

The reconstructed frozen contract has 256 warmup and 2,048 measured requests;
its measurement input SHA-256 is
`4025003d89f6c011ec7fdf45ae1465e392ef2bda923d507cc1fd7eacdaa4fdcf`,
the registered shared FIFO input digest. The release's input qualifier also
checks its two phase-manifest hashes. Phase seeds, request IDs, FIFO admission
order, separate phase windows and saved snapshots match. The 470 warmup
forwards ended before measurement began; the measured phase contains 6,037
physical forwards, 1,425,834 physical decoder Q, and 364,776 M2T. Every
per-owner Q, M2T, forward count, and encoder total was reconciled against
physical waves and phase totals. Raw output was filtered with the installed
tokenizer's special IDs; all 2,037 EOS streams stop at their **first**
stop token with no trailing output, and the other 11 end at raw cap 512 with
no stop token. Delivered tokens: 66,550 in 670.5916989 s. M2T/forward:
60.4233891; delivered tokens/s: 99.2407155.

This is **independent data acceptance**, not a retrospective successful
native guard. `formal-outcome.json` still says finalization error, CLI exit 1;
the guard recorded failure and holder restoration. The original result has
no per-request prompt IDs, so exact submitted prompt bytes cannot be checked
again from that file alone. The evidence instead binds the immutable release,
its reconstructed frozen input contract, the phase seed ledger, scheduler
identity check, and snapshots sealed by the guard. Do not represent this as
proof of a 32-wide physical decoder forward.

From the repository root, reproduce with no visible CUDA device:

```sh
R=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 \
  "CUDA_VISIBLE_DEVICES= PYTHONPATH=/data1/project_data/gx-erqw-20261123/runtime/diffusiongemma-native-20261125/deps \
  $R/optimus-native-venv-7343a37-1204/bin/python - \
  $R/gm-optimus-fifo-v7w-gpu0/bs32/result.json $R/gm-optimus-live-v7w-1207" \
  < experiments/gemma-serving/audit_optimus_max_live.py \
  > /tmp/optimus-bs32-independent-recheck.json
diff -u archive/gemma-serving-fifo/optimus-bs32-v7w-independent.json \
  /tmp/optimus-bs32-independent-recheck.json
python3 -m pytest -q experiments/gemma-serving/test_audit_optimus_max_live.py
```
