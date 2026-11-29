# Hosted validation

`test_suite.c` includes the checked-in engine with `KRONOS_NO_MAIN`. The GitHub Actions CI workflow runs it on native Linux (including single-worker and oversubscribed configurations) and under QEMU. Unsupported asynchronous preemption or VNNI is reported as a skip in the corresponding hardware-specific regression.

`runtime_regressions.h` adds cases that do not need the clock, or a lucky scheduler interleaving, to reach the boundary under examination:

- A continuously hot local LIFO queue across 61-hop fairness turns; Intel AND/CMP-zero/Jcc layout offsets for low/high registers, short and long branches, and metered backedges.
- Exactly one claimant for the last shared-deque item with an owner and a real pthread thief: owner-first, thief-first and concurrent rounds across counter rollover. Single-worker deque pops from both ends over cursor wrap, and stack-pool batch transfers checked against actual list lengths and retained batch-stack ownership after nested submissions.
- Private queues filled to capacity with counters near `INT64_MAX` and `UINT64_MAX`; actual global-ring spill and FIFO drain.
- Channel cursor rollover, full/closed return values, and both sides of the wake hand-off after an out-of-order ring publication.
- A private 180-entry timer heap grown before the timer controller starts, checked against an independently ordered list. Real fiber sleeps are checked separately for early wakeups.
- Identical floating-point controls but different MXCSR sticky flags during direct handoffs; worker identity across involuntary preemption.
- Mixed owner/remote pinned FIFO order; null and shared batch arguments; two nonpreemptible barrier participants pinned to one worker, one waiting for I/O owned by that same worker.
- Cache enumeration with synthetic noncanonical sysfs indices; controller FP state after calibration; lifecycle misuse in separate processes, unrelated signal-mask changes, probe-only teardown and repeated idle shutdown.
- A dead loop-carried register cycle alongside live control flow, and a checked interpreter call whose legal data buffer aliases a caller-owned literal. The invocation must keep its original instruction snapshot.
- Empty scalar/SIMD microkernels preserve signed zero for `beta=1`, and empty signed A-pack lengths perform no loads or stores.
- SGEMM scale-only paths with null unused inputs/workspace and padded output rows, plus VNNI chunk boundaries with positive and negative sums larger than signed 32-bit lanes.

The existing 500-program differential arithmetic suite still checks six input vectors per program. Half the programs are straight-line and half use fuel-metered loops. Loop programs must also be rejected without the loop capability. Each independent runtime lifecycle starts with a fresh CPU probe and must restore its caller's affinity and SIGUSR1 mask at shutdown.

## Stage 6

The standalone binary adds an async I/O workload (`--io-only` to isolate it). It drives more simultaneous accepts than ring credits on one shared AF_UNIX listener, tiny socket buffers, short reads/writes, EOF, a temporary regular file and `EBADF`. It checks every payload byte and accepted connection ID, errno, floating-point controls and MXCSR flags, observed non-deferred preemptions on supported builds, submitted vs completed operations, and resource counts before and after teardown. It also requires a read completion to wake each idle worker with no runnable producer fiber. Hosted CI runs forced epoll, actual syscall-denial fallback at setup/enter/submit, and explicitly selects the ring backend for positive coverage. A standalone LeakSanitizer build checks heap ownership after all workers and helpers exit; separate counters check fd and raw mapping lifetimes. It checks **final** scheduler totals after the I/O stage, including for `--io-only`. An epoll-only build (`-DKRONOS_NO_URING`) covers missing ring headers and failure of a forced ring request; a restrictive test launcher also checks the symmetric-fence fallback when membarrier registration is allowed but execution is not. Timeouts bound hangs; a quiet or skipped backend does not count as validation of its CQ path.

## Benchmark methodology

The **Paired runtime benchmarks** workflow compiles the same `benchmarks/workload.c` against the base and head `kernel.c`. It uses one hosted VM, GCC flags and CPU masks for both, and reports the actual selected kernel. No emulated run is used for performance comparisons.

Each case has one warm-up process per revision and four alternating base/head pairs. Within a process SGEMM, pinned and unpinned yields, the slab and the channel each get a warm-up and five measured trials; the driver returns the median. SGEMM inputs are identical and exactly representable in FP32. Scheduler rates are aggregate wall time per completed yield, not individual switch latency. The slab counts allocations plus frees, and the channel counts completed messages. The last workload measures verification/compilation plus retirement of a full 256-instruction dead arithmetic chain (one warm-up, average of 24 calls, result check outside timing). Computation and delivery checks must succeed before a sample is reported. Unavailable ISA paths are marked **skipped**, not treated as zero-speed results.

See the Actions job summary or its `paired-benchmarks-*` artifact for the compared SHAs, CPU indices, compiler and hardware info, per-run JSON/stderr, medians and ranges. Comparisons on a shared VM are observational, not timing pass/fail thresholds.
