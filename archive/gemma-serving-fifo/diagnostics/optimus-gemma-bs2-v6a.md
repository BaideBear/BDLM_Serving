# Gemma Optimus BS2: model startup failure, not a benchmark

The guarded n164 run `gm-optimus-native-bs2-smoke-v6a` loaded the release with
manifest SHA-256 `f6ca31f7d4afd540ecd26b5e9a48d9e79ad4ac643833ee811f3d46039cd2598f`.
Its CPU deployment preflight passed and the child recorded its selected physical
device as H800 0. The LMDeploy model checker then failed trying to read
`hidden_size` from the top-level `DiffusionGemmaConfig`. No packed decoder forward
or two-request completion was verified. This incident contributes no throughput,
TPF, mean Q or OOM observation to any formal cell.

The handoff journal separately reports an unexpected compute PID and a
10-second `nvidia-smi` query timeout; it did **not** certify holder restoration.
On reconciliation the PID was gone, the UUID had no compute owner, and the
holder was stopped. The original holder CLI restarted it. The live holder
retained its 16 GiB configuration, and its heartbeat advanced from 0 to 110,384
iterations before handoff to the next Mixed-Q run. The unexpected PID's origin
was not established. Source logs, per-request data and journals remain on n164.

Before formal Optimus timing: pass the actual model checker with the released
Gemma adapter, pass the guarded packed BS2 smoke, and verify the measured
delivery numerator uses the same non-special token definition as the other arms.
This is not a reason to change the native Optimus planner, selector or unmasker.
