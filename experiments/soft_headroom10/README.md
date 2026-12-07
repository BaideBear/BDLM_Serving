# Soft-budget overlay: 10% decoder latency allowance

This experiment compares three arms of the sealed LLaDA 2.1-mini FIFO runner
with the same queue, original row targets, fixed 2,048 requests per run,
256-request warmup and matched physical device within each concurrency.
`control` uses the old decision; `positive` upgrades only for predicted
incremental M2T > 0; `include_zero` allows incremental M2T = 0 as well.
These runs measure throughput, not task accuracy.

`install.py` checks the original runner digest before patching a **copy**.
Both experimental arms start from a successful old decision; mandatory
fallbacks are unchanged. They check prefixes of three gain-ordered lists:
one step, two steps, and the highest available offer up to four steps.
The search continues past unsupported or over-time prefixes. It does not
enumerate all combinations. Equal gains use least recently upgraded first.
Among eligible candidates the first ranking key is their adjusted latency
increase; gain and actual rows break ties. The denominator is the original
wave's predicted decoder iteration time, not a moving baseline.

The timing guard uses the empirical 95th percentile of absolute differences
between nearby leave-one-Q-out interpolation residuals at the exact batch
size and phase. This is an offline interpolation-error proxy, **not** a
confidence bound from paired online replays. Cross-phase changes, missing
calibration and unsupported timing cells do not authorize upgrades. The
original timing tables are unchanged; low-concurrency closing gaps remain.
The reported utilization of the allowance is predictive, not a measured
same-state latency difference. This prototype does not assert a hardware
compute-bound boundary or include planning time in the 10% allowance.

The remote prefix is `soft-headroom10-fifo-r1` on n164. `report.py ROOT PREFIX`
checks queue hashes, per-wave billing, experiment arms and the allowance.
It distinguishes a completed measurement with a reconciled holder failure
from clean exit and never accepts an unfinished measurement instead.
