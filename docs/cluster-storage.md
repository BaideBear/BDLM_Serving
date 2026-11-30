# Experiment placement and storage (2026-11-28)

Current allocation (2026-12-01): use **only physical A800s 2 and 3** for GPU work. No A800 holders. The two authorized H800s on n164 are physical 0 and 4; use the existing PID-checked holder handoff on the assigned card only. Do not extend a wave beyond its registered cutoff.

The historical six-GPU fixed-budget comparison used the following split (not an instruction to use A800 0/1 now). Run
`python -m tools.frozen90_six_shards` to assign 15 unique requests per GPU
(5 from each dataset, including 5 original30 requests per GPU). Use the same
assignment for all arms; do not move one side of a pair in isolation. Reuse
the loaded model across each shard when possible. Check the actual model
process and advancing decoder receipts, not holder utilization. If a board
fails, report completed pairs and missing IDs; an incomplete shard is not a
90-request result.

After collection, run `python -m tools.frozen90_six_shards --receipts LEDGER.ndjson --version REGISTRATION_ID`
to validate the identity coverage of all ten fixed offers. The registration
pins both models' parameter selections; they need not be equal. A successful
identity check does not certify numerical bills or replace the scorer.

Only weights, source and required code dependencies belong on persistent A800 storage. Stream new A800 results and logs to **`n32:/data1/gx/BDLM_Serving/results/<run>/`**. Do not spool raw data on the Mac. For a writer requiring seekable files, use a private bounded staging directory in `/dev/shm`. Move each finished shard during the run rather than waiting for the whole run to finish. Never delete an unsealed or in-use shard. The [response90 relay](../experiments/t2t/serving_slots/response90/llada_sync.sh) polls every 30 seconds by default. It checks for the end record, verifies SHA-256 on n32, publishes without replacing an existing file, then checks the source hash before removal. A conflicting version goes to quarantine; a failed copy leaves the source intact. Register the source stage and destination for each new run: a running relay does not watch unregistered directories. For this collection's paths and manifests see the [archive inventory](response90-collection-r2.md). Shared system directories, files of other projects, and checkpoints are never cleanup scope.

The durable historical root is **n164**:

```text
/data1/project_data/gx-erqw-20261123/archive/a800-gs-20261128/snapshot
```

For instance, a report that originally cites `/gs/results/single512-stop-1128` now refers to `snapshot/results/single512-stop-1128` under this archive. Pass that path to the audit tool, not the old A800 path. The raw data are not stored on the Mac or in Git. The sibling `cold-destination.ndjson` and `cold-receipt.json` record the destination file hashes and the first verified removal. Later sweeps retain separate receipts. A row may be removed at source only after the matching n164 copy has been read and hashed; active inputs, open files, and changed files are excluded.

For the final sweep, unchanged files are in `snapshot` and late or changed files in
its sibling `delta-final`. Consult `hot-destination-final.ndjson` and
`delta-destination-final.ndjson` for file hashes, and `hot-final-prune.json`
for the corresponding source cleanup receipt.
