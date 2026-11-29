/* The SAME driver is compiled against the base and head kernel.c on one CI
 * machine. Keep to their common API. No calibration, validation or printing
 * inside a timed region except the normal scheduling/join cost of the work. */
#define KRONOS_NO_MAIN
#include "kernel.c"

enum { YIELDS = 20000, PAIRS = 60000, MESSAGES = 30000, TRIALS = 5 };

typedef struct {
    KronosLatch *done;
    KronosChan *ch;
    unsigned id;
    uint64_t count, sum;
} BenchArg;

static void bench_yield(void *arg) {
    BenchArg *a = arg;
    for (int i = 0; i < YIELDS; ++i) kronos_yield();
    a->count = YIELDS;
    latch_done(a->done);
}

static void bench_slab(void *arg) {
    BenchArg *a = arg;
    void *live[16];
    uint64_t checksum = 0;
    for (int i = 0; i < PAIRS; i += 16) {
        for (int j = 0; j < 16; ++j) {
            live[j] = kronos_alloc(k_slab_sizes[j]);
            *(volatile uint64_t *)live[j] = (unsigned)(i + j);
        }
        for (int j = 0; j < 16; ++j) {
            checksum += *(volatile uint64_t *)live[j];
            kronos_free(live[j], k_slab_sizes[j]);
        }
    }
    a->sum = checksum;
    latch_done(a->done);
}

static void bench_send(void *arg) {
    BenchArg *a = arg;
    for (unsigned i = 1; i <= MESSAGES; ++i)
        if (!chan_send(a->ch, (uint64_t)a->id * MESSAGES + i)) abort();
    latch_done(a->done);
}

static void bench_recv(void *arg) {
    BenchArg *a = arg;
    uint64_t v, count = 0, sum = 0;
    while (chan_recv_ex(a->ch, &v)) { ++count; sum += v; }
    a->count = count;
    a->sum = sum;
    latch_done(a->done);
}

static void require_result(bool ok, const char *workload) {
    if (!ok) { fprintf(stderr, "Incorrect benchmark result: %s\n", workload); exit(EXIT_FAILURE); }
}

static uint64_t delta(uint64_t start) {
    uint64_t end = monotonic_ns();
    require_result(end > start, "monotonic clock");
    return end - start;
}

static double bench_jit_compile(void) {
    /* A full-length, straight-line chain whose temporary is never observed.
     * Include verifier, layout, W^X seal and retirement; execute after timing. */
    KBpfInsn p[KBPF_MAX_INSNS];
    for (int i = 0; i < KBPF_MAX_INSNS - 2; ++i)
        p[i] = (KBpfInsn){.op=KOP_ADD_IMM, .dst=5, .imm32=i+1};
    p[KBPF_MAX_INSNS-2] = (KBpfInsn){.op=KOP_MOV_REG, .dst=0, .src=1};
    p[KBPF_MAX_INSNS-1] = (KBpfInsn){.op=KOP_RET};
    enum { REPS = 24 };
    uint64_t elapsed = 0;
    for (int i = -1; i < REPS; ++i) {
        KBpfCompiled c;
        uint64_t start = monotonic_ns();
        int rc = kbpf_jit_compile(p, KBPF_MAX_INSNS, KBPF_CAP_NONE, &c, NULL, 0);
        uint64_t compile_ns = delta(start);
        require_result(!rc && kbpf_call_jit(c.fn, 73, 0, 0) == 73, "compile dead chain");
        start = monotonic_ns();
        kbpf_jit_free(&c);
        uint64_t free_ns = delta(start);
        if (i >= 0) elapsed += compile_ns + free_ns;
    }
    return (double)elapsed / (1000.0 * REPS);
}

static double median(double v[TRIALS]) {
    for (int i = 1; i < TRIALS; ++i) {
        double value = v[i];
        int j = i;
        while (j && v[j-1] > value) { v[j] = v[j-1]; --j; }
        v[j] = value;
    }
    return v[TRIALS/2];
}

static double bench_gemm(int n, const GemmKernelDesc *kd) {
    size_t elems = (size_t)n * n;
    float *a = xaligned_alloc(64, elems * sizeof(*a)), *b = xaligned_alloc(64, elems * sizeof(*b));
    float *c = xaligned_alloc(64, elems * sizeof(*c));
    uint64_t rng = UINT64_C(0xcbfeed07);
    for (size_t i = 0; i < elems; ++i) {
        /* Exactly representable FP32 products and sums for these dimensions. */
        a[i] = (float)((int)(xorshift64(&rng) & 31u) - 16) * 0.125f;
        b[i] = (float)((int)(xorshift64(&rng) & 31u) - 16) * 0.125f;
    }
    GemmWorkspace ws = {0};
    GemmTuning tun = kronos_autotune_gemm(kd);
    double elapsed[TRIALS];
    for (int t = -1; t < TRIALS; ++t) {
        uint64_t start = monotonic_ns();
        kronos_sgemm_ex(n, n, n, 1.0f, a, b, 0.0f, c, tun, kd, &ws);
        uint64_t ns = delta(start);
        if (t >= 0) elapsed[t] = (double)ns;
    }
    for (int k = 0; k < 32; ++k) {
        size_t row = (size_t)(xorshift64(&rng) % (unsigned)n), col = (size_t)(xorshift64(&rng) % (unsigned)n);
        double dot = 0;
        for (int p = 0; p < n; ++p) dot += (double)a[row*n + p] * b[(size_t)p*n + col];
        require_result(c[row*n + col] == (float)dot, "SGEMM");
    }
    gemm_ws_destroy(&ws);
    free(a); free(b); free(c);
    return 2.0 * n * n * n / median(elapsed);
}

static void bench_runtime_sample(int p, double values[4]) {
    BenchArg args[2 * KRONOS_MAX_CORES] = {{0}};
    KronosLatch done;
    latch_init(&done, (uint32_t)(2 * p));
    for (int i = 0; i < 2*p; ++i) args[i].done = &done;
    uint64_t start = monotonic_ns();
    kronos_spawn_batch_pinned(bench_yield, args, sizeof(args[0]), 2*p, 0);
    latch_wait(&done);
    double yield_ns = (double)delta(start) / (2*p*YIELDS);
    for (int i = 0; i < 2*p; ++i) require_result(args[i].count == YIELDS, "pinned yield");

    latch_init(&done, (uint32_t)(2*p));
    for (int i = 0; i < 2*p; ++i) args[i].count = 0;
    start = monotonic_ns();
    kronos_spawn_batch(bench_yield, args, sizeof(args[0]), 2*p, 0);
    latch_wait(&done);
    double mux_ns = (double)delta(start) / (2*p*YIELDS);
    for (int i = 0; i < 2*p; ++i) require_result(args[i].count == YIELDS, "unpinned mux yield");

    latch_init(&done, (uint32_t)p);
    start = monotonic_ns();
    kronos_spawn_batch_pinned(bench_slab, args, sizeof(args[0]), p, 0);
    latch_wait(&done);
    double slab = 2.0 * p * PAIRS * 1000.0 / (double)delta(start);
    for (int i = 0; i < p; ++i) require_result(args[i].sum == (uint64_t)PAIRS*(PAIRS-1)/2, "slab");

    KronosChan ch;
    chan_init(&ch);
    KronosLatch prod;
    latch_init(&prod, (uint32_t)p);
    latch_init(&done, (uint32_t)p);
    for (int i = 0; i < p; ++i) {
        args[i] = (BenchArg){.done=&prod, .ch=&ch, .id=(unsigned)i};
        args[p+i] = (BenchArg){.done=&done, .ch=&ch};
    }
    start = monotonic_ns();
    kronos_spawn_batch(bench_recv, args+p, sizeof(args[0]), p, 0);
    kronos_spawn_batch(bench_send, args, sizeof(args[0]), p, 0);
    latch_wait(&prod);
    chan_close(&ch);
    latch_wait(&done);
    uint64_t msgs = (uint64_t)p * MESSAGES, received = 0, sum = 0;
    double mmsgs = (double)msgs * 1000.0 / (double)delta(start);
    for (int i = 0; i < p; ++i) { received += args[p+i].count; sum += args[p+i].sum; }
    require_result(received == msgs && sum == msgs*(msgs+1)/2, "channel");
    values[0] = yield_ns; values[1] = mux_ns; values[2] = slab; values[3] = mmsgs;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int p = atoi(argv[1]), n = atoi(argv[2]); /* arguments supplied by the CI driver */
    if (p < 1 || p > KRONOS_MAX_CORES || n < 64 || n > 2048) return 2;
    /* The same driver also builds against earlier engines. Keep the check
     * independent of whether the selected baseline has its own guard. */
    uint64_t shstk = 0;
    long rc = sys_arch_prctl_raw(0x5005, (unsigned long)&shstk);
    if ((rc == 0 && (shstk & 1u)) || (rc < 0 && rc != -EINVAL && rc != -ENOSYS && rc != -EOPNOTSUPP)) {
        fprintf(stderr, "Cannot establish CET shadow stacks are off for benchmark\n"); return 2;
    }
    g_out_mode = OUT_JSON;
    kronos_probe_silicon(p);
    const GemmKernelDesc *kd = NULL;
    if (!strcmp(argv[3], "widest")) {
        kd = g_cpu.has_avx512f ? &g_gemm_avx512 :
            (g_cpu.has_avx2 && g_cpu.has_fma ? &g_gemm_avx2 : &g_gemm_scalar);
    } else if (!strcmp(argv[3], "avx512-9x48")) {
        if (g_cpu.has_avx512f) kd = &g_gemm_avx512_9x48;
    } else if (!strcmp(argv[3], "avx2")) {
        if (g_cpu.has_avx2 && g_cpu.has_fma) kd = &g_gemm_avx2;
    } else if (!strcmp(argv[3], "scalar")) kd = &g_gemm_scalar;
    else return 2;
    if (!kd) { puts("{\"skipped\":\"requested ISA unavailable\"}"); return 0; }
    kronos_init(p, 1000);
    double gflops = bench_gemm(n, kd);
    double samples[4][TRIALS];
    for (int t = -1; t < TRIALS; ++t) {
        double values[4];
        bench_runtime_sample(p, values);
        if (t >= 0) for (int m = 0; m < 4; ++m) samples[m][t] = values[m];
    }
    /* An expensive base compiler must not heat the CPU before the other workloads. */
    double compile_us = bench_jit_compile();
    kronos_shutdown();
    printf("{\"kernel\":\"%s\",\"cores\":%d,\"dim\":%d,\"gemm_gflops\":%.6f,"
           "\"yield_ns\":%.6f,\"mux_yield_ns\":%.6f,\"slab_mops\":%.6f,\"channel_mmsgs\":%.6f,\"jit_compile_us\":%.6f}\n",
           kd->short_name, p, n, gflops, median(samples[0]), median(samples[1]), median(samples[2]), median(samples[3]), compile_us);
    return 0;
}
