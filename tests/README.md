# Hosted validation

`test_suite.c` includes the checked-in engine with `KRONOS_NO_MAIN`. The GitHub Actions CI workflow runs it on native Linux (including single-worker and oversubscribed configurations) and under QEMU. Unsupported asynchronous preemption or VNNI is reported as a skip in the corresponding hardware-specific regression.

`runtime_regressions.h` adds cases that do not need the clock, or a lucky scheduler interleaving, to reach the boundary under examination:

- Private queues filled to capacity with counters near `INT64_MAX` and `UINT64_MAX`; actual global-ring spill and FIFO drain.
- Channel cursor rollover, full/closed return values, and both sides of the wake hand-off after an out-of-order ring publication.
- A private 180-entry timer heap grown before the timer controller starts, checked against an independently ordered list. Real fiber sleeps are checked separately for early wakeups.
- Identical floating-point controls but different MXCSR sticky flags during direct handoffs; worker identity across involuntary preemption.
- SGEMM scale-only paths with null unused inputs/workspace and padded output rows, plus VNNI chunk boundaries with positive and negative sums larger than signed 32-bit lanes.

The existing 500-program differential arithmetic suite still checks six input vectors per program. Half the programs are straight-line and half use fuel-metered loops. Loop programs must also be rejected without the loop capability. Each independent runtime lifecycle starts with a fresh CPU probe and must restore its caller's affinity and SIGUSR1 mask at shutdown.

## Benchmark methodology

The **Paired runtime benchmarks** workflow compiles the same `benchmarks/workload.c` against the base and head `kernel.c`. It uses one hosted VM, GCC flags and CPU masks for both, and reports the actual selected kernel. No emulated run is used for performance comparisons.

Each case has one warm-up process per revision and four alternating base/head pairs. Within a process SGEMM does an untimed warm-up plus five timed calls on identical, exactly representable FP32 inputs. The other workloads measure wall time for completed yields (not individual switch latency), slab allocations + frees, and channel messages. Computation and delivery checks must succeed before a sample is reported. Unavailable ISA paths are marked **skipped**, not treated as zero-speed results.

See the Actions job summary or its `paired-benchmarks-*` artifact for the compared SHAs, CPU indices, compiler and hardware info, per-run JSON/stderr, medians and ranges. Comparisons on a shared VM are observational, not timing pass/fail thresholds.
