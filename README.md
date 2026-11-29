# KRONOS-X v5.0

Single-file Linux `x86_64` userspace fiber runtime, async I/O reactor, JIT, and CPU benchmark engine written in C11 and hand-written `x86_64` assembly (`kernel.c`).

Zero external dependencies beyond POSIX/Linux (`-pthread`). Zero compile-time ISA flags (`-mavx2`, `-mfma`, `-mavx512f`, `-lm` are **not** required) — all SIMD kernels, hardware canaries, and JIT codegen paths are dispatched dynamically from runtime CPUID + XCR0 + per-core ISA intersection.

## Architecture & Subsystems

1. **Silicon & Topology Probe (`Section 1`)**
   - Full active-core ISA intersection (CPUID leaf `0x1A` + `sysfs`) for heterogeneous P/E-core CPUs.
   - NUMA node + package + L3 domain ordering and active-set L2 sharing. Sysfs data/unified caches are identified by level and type, not a hard-coded `indexN`.
   - Bracketed median-of-5 TSC frequency calibration, `PAUSE` latency calibration, and boot-time hardware FMA peak micro-probes (SSE2, AVX2+FMA, AVX-512F).
   - Hybrid-aware grouped per-TID Linux `perf_event_open` PMU reader with multiplexing guard.
2. **Raw Linux Syscalls & Primitives (`Section 2`)**
   - Direct inline `syscall` wrappers for `futex`/`FUTEX_WAIT_BITSET_PRIVATE`, `membarrier` (`MEMBARRIER_CMD_PRIVATE_EXPEDITED`), `tgkill`, and `arch_prctl`.
   - FIFO fair ticket locks (`KronosTicketLock`), contention-aware TTAS compact spinlocks (`KronosCompactSpin`), CSE-proof per-fiber `KRONOS_ERRNO`, and single-instruction `%fs:` `asm goto` preemption count.
3. **Bonwick Two-Magazine O(1) Slab Allocator (`Section 3`)**
   - 16 size classes (`32 B` .. `4 KiB`, plus `>4 KiB` fallback), branchless sentinel-magazine fast path, exact modular cache-line coloring, zero-strand multi-chunk 2 MiB THP arena carver, optional `-DKRONOS_SLAB_DEBUG` poisoning.
4. **Hand-Written `x86_64` Assembly Switcher & Canaries (`Section 4`)**
   - `.hidden` visibility, exact DWARF CFI `.eh_frame` unwind metadata, CET IBT `endbr64` landing pads, non-executable `.note.GNU-stack`.
   - 4-way context switcher (`to_sched`, `from_sched`, `fninit`-hardened `exit`, 1-hop `switch_direct`).
   - Stack-safe `XSAVE64`/`XRSTOR64` async preemption trampoline preserving GPRs, flags (including `CF`/`DF`), x87, MXCSR, XMM/YMM/ZMM, opmasks `k0..k7`, and the 128 B System V red zone.
   - Hardware AVX-512 VNNI `vpdpbusd` `u8*s8` dot-product kernel.
5. **Lock-Free M:N Work-Stealing Scheduler & Tickless LAPIC (`Section 5`)**
   - Strict C11 Chase-Lev work-stealing deques, cache-line-strided MPMC per-worker inboxes, overflow-safe lock-free global run queue, and non-stealable per-worker pinned FIFOs. Remote producers append under a lock; the owner imports whole batches and services local handoffs without locking in the uncontended case.
   - NUMA/L3-CCD-biased steal-half fanout, per-worker unlocked-resize binary min-heap timers, 0 Hz tickless absolute-time LAPIC controller, writer-locked seqlock executable code ranges, and static-link guard.
6. **Synchronization & IPC (`Section 6`)**
   - 4-state UAF-proof `KronosLatch`, bank-parity-preserving wrap-safe $O(\log P)$ dissemination barrier (`KronosDissemBarrier`), and a bounded Vyukov MPMC channel (`KronosChan`) with atomic close and tickless external futex waiters. Try-send/receive return `1` on transfer, `0` if the next slot is unavailable, and `-1` on closed send or closed-and-drained receive. A send reserved before close can still publish.
7. **Sandboxed K-ISA Verifier & Optimizing W^X JIT (`Section 7`)**
   - 57-opcode register ISA with static CFG/RFLAGS/capability verification, observable-result liveness / dead-code elimination (including loop-carried dead arithmetic), hardware backedge fuel metering (`KBPF_CAP_BOUNDED_LOOP`), byte-bounded Spectre-v1 `lfence` memory sandboxing (`KBPF_CAP_MEM_BOUNDED`), Intel JCC-erratum alignment guards, BMI1/BMI2/LZCNT/POPCNT emission, rel8/rel32 relaxation, and `PROT_NONE` W^X page recycling.
8. **Double-Buffered Persistent-Fiber BLIS SGEMM Engine (`Section 8`)**
   - Analytical L1d/active-L2 blocking, balanced `kc_step`/`nc_step`, strictly core-pinned NUMA/L3 workers, full `NN`/`NT`/`TN`/`TT` transpose support, and dynamic kernel dispatch:
     - AVX-512F `14x32` and `9x48` (2.25 FMAs/load) with staggered LFB-safe `prefetchw`, zero-copy AVX-512 opmask edge kernels, and SIMD `pack_A`/`pack_B` (`MR=14` and `MR=9`).
     - AVX2+FMA `6x16` with aligned-redzone AVX `pack_A`.
     - Portable C fallback accumulating two rows at a time, in the original reduction order.

### Fiber I/O

```c
ssize_t kronos_async_read(int fd, void *buf, size_t size);
ssize_t kronos_async_write(int fd, const void *buf, size_t size);
int kronos_async_accept(int listener, struct sockaddr *peer, socklen_t *peer_size);
```

These single-file APIs suspend the **calling fiber**, not its worker. Like `read`/`write`, a successful result may be short and a read may return EOF. On failure they return `-1` with fiber errno set; success preserves the incoming errno and floating-point environment. Calling outside a fiber fails with `EPERM`. Accepted descriptors have `O_NONBLOCK` and `FD_CLOEXEC`. Keep the descriptor, buffer, and address arguments valid until return. Do not close or reuse an outstanding fd, change its flags concurrently, or depend on shutdown to cancel it. As with POSIX `write`, applications must account for `SIGPIPE`.

Each worker owns its SQ, CQ, and epoll instance. The CQ fd, a nonblocking eventfd doorbell for scheduler work, and readiness watches share one wait. The worker publishes the SQE **after** saving the fiber, and drains completions before dispatch and on idle wakes. Direct handoffs publish the previous unpinned fiber to the local deque. Every 61 dispatches a rotating fairness turn considers the inbox, global ring, overflow, oldest local fiber and pinned queue; pending I/O forces a return to the scheduler for its turn.

`KRONOS_IO_BACKEND=auto` (default) attempts raw `io_uring` without liburing and falls back when setup, mappings, required features or enter are unavailable. `epoll` forces the fallback; `uring` requires a usable ring or reports the setup error. Nonblocking streams/listeners work on both backends. Epoll uses a one-shot duplicate fd per blocked request so multiple fibers can wait on the same fd; it never flips `O_NONBLOCK` on a shared open file description. Normal blocking sockets support reads/writes via `MSG_DONTWAIT`; open pipes and listeners nonblocking for portability. An unsupported blocking stream returns `EOPNOTSUPP`. Regular files use the current file offset and, on fallback, one lazily created file-I/O helper per worker. Full rings spill to the same fallback instead of putting writers behind a ring full of waiting readers.

### Runtime contracts

Serialize lifecycle calls on one host thread. Probe before each initialization; shutdown may also release a probe without starting workers and is a no-op when already idle. It drains work rather than cancelling it, restores controller affinity and restores only the reserved `SIGUSR1` mask bit. The probe preserves the controller’s floating-point environment. A second init or a different controller thread is rejected rather than replacing live worker state.

Cooperative yields may migrate unpinned fibers; asynchronous interruptions resume on the same worker. The runtime reserves SIGUSR1 and refuses to disable an active CET shadow stack. Batch submission accepts a null argument base (every callback receives `NULL`) or a zero stride (shared argument); otherwise the caller supplies the complete array and keeps it alive until callbacks are done. Slab allocation is runtime-scoped: free a block exactly once with its allocation size and do not retain it past shutdown. Join all users, including closers, before destroying a channel. Final scheduler telemetry includes the I/O workload even when it is the only one selected.

Both the checked K-ISA interpreter and JIT verify a private instruction snapshot. The input must be stable while copied. For bounded memory operations, the host must supply a valid buffer of the given byte length; raw unbounded memory capabilities are for trusted host programs only. Backward branches require `KBPF_CAP_BOUNDED_LOOP`.

## Building & Running (Linux x86_64)

```bash
gcc -std=gnu11 -O3 -Wall -Wextra -Wshadow -pthread kernel.c -o kronos
./kronos [--cores N] [--gemm N] [--quantum-us Q] \
         [--gemm-kernel auto|avx512|avx512-9x48|avx2|scalar] \
         [--io-only] [--no-color] [--json | --csv]
```

## White-Box Adversarial Test Suite

```bash
gcc -std=c11 -O3 -Wall -Wextra -Wshadow -Wno-unused-function -Wno-unused-variable -pthread \
    tests/test_suite.c -o test_suite
./test_suite
./test_suite --cores 1
./test_suite --cores 8
```

## CI Matrix (GitHub Actions)

Pull requests and pushes to `main` run on GitHub-hosted Linux runners:
- **GCC `-O3` strict** (`-Wall -Wextra -Wshadow -Wpedantic -Wconversion`), **Clang `-O3` strict**, **GCC `-O3 -flto -fPIE -pie`**, **GCC `-O3 -no-pie -DKRONOS_SLAB_DEBUG`**, **GCC `-O0 -g`**, **Clang `-O2 -fsanitize=undefined`**, and **GCC `-O2 -static`**.
- **Strict `-Werror` audit** (GCC + Clang), ELF `GNU_STACK` non-exec check, DWARF `.eh_frame` FDE check, and `cppcheck`.
- **QEMU-x86_64 cross-microarchitecture verification** on `ubuntu-24.04` (baseline x86-64 glibc) across `Nehalem` (SSE4.2 only, FXSAVE64 + scalar GEMM + non-BMI JIT), `SandyBridge` (AVX1 + XSAVE64), `Haswell` (AVX2 + FMA + BMI1/2 + LZCNT), and `Skylake-Client` (Intel JCC erratum + AVX2/FMA/PREFETCHW), with native AVX-512F and VNNI paths exercised when the assigned runner exposes them.

A separate [paired benchmark workflow](.github/workflows/benchmarks.yml) measures the base and candidate on the **same runner** and publishes raw samples and a comparison table. See [hosted validation and methodology](tests/README.md).
