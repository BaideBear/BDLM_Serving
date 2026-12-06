# Gemma Optimus: BS2 launch qualification v7a

The previous GPU attempt failed in the native model checker, before a packed
forward. The CUDA checker uses a spawned interpreter; registering the nested
Gemma config builder in the parent alone is insufficient. This release installs
the builder inside the spawned checker and then runs the native checks.
It does not replace the native Optimus selector, controller, or unmasker.

On n164 the CPU-only spawned checker received the parent's maximum batch size
of 7 and read a hidden size of 2816 and 30 layers from the checkpoint. A
separate BS2 deployment preflight returned `deployment_ok=true`,
`gpu_smoke_ready=true`, and no blockers. Neither is a GPU speed result.

- Release: `gm-optimus-native-release-v7a-1207`
- Manifest SHA-256: `1f6291488662884335192d1bcf8c600be448a246b14258fda16dd74cfcb25f3c`
- Native source: `7343a37b2a69337caa452f17b59727dc6665f039`
- GPU run directory on n164: `gm-optimus-native-bs2-smoke-v7a`
- Queue: GPU0 after the existing 20% BS2 measurement; GPU4 remains on Mixed-Q.

Formal timing requires a successful two-request GPU run, physical row and
device checks, and verified holder restoration for this exact release. Read
the GPU run directory for the subsequent outcome. Do not infer a speed or OOM
measurement from this deployment record.

## GPU observation

The native checker advanced to building the uni executor. A live process-tree
sample showed PID 1905259 descending from the smoke process 1903213. The guard
subsequently reported that same PID as foreign and stopped its own process
before any packed two-request result. It restored the original holder settings
and verified 39,560 iterations. This was not a measured OOM or a speed result.

The guard reads the driver process list and `/proc` sequentially, not atomically.
The follow-up change handles a previously observed child missing from both
`/proc` and a fresh driver read. Unknown, live reused, or still GPU-visible
unowned PIDs continue to stop the run. The precise timing of the old reads was
not recorded; the new code still needs a real GPU run.
