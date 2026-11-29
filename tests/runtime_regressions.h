/* White-box cases for the reviewed runtime, included only by test_suite.c. */
#ifndef KRONOS_RUNTIME_REGRESSIONS_H
#define KRONOS_RUNTIME_REGRESSIONS_H

static void test_timer_heap_order_without_clock(void) {
    enum { N = 180 };
    WorkerTimerHeap heap;
    KronosFiber items[N], *expected[N];
    worker_timer_init(&heap);
    for (int i = 0; i < N; ++i) {
        int rank = (37 * i) % N; /* permutation: gcd(37, 180) == 1 */
        expected[rank] = &items[i];
        (void)worker_timer_push_unlocked_resize(&heap, 1000u + (unsigned)rank, &items[i]);
        cspin_unlock(&heap.lock); /* ownership normally transfers to the scheduler */
    }
    int ok = heap.cap >= N && atomic_load(&heap.count) == N && atomic_load(&g_kern.active_timers) == N;
    cspin_lock(&heap.lock);
    for (int i = 0; i < N; ++i) {
        uint64_t dl = 0, want = 1000u + (unsigned)i;
        if (atomic_load(&heap.earliest_ns) != want || worker_timer_pop_locked(&heap, &dl) != expected[i] || dl != want) ok = 0;
    }
    ok &= !worker_timer_pop_locked(&heap, NULL) && atomic_load(&heap.earliest_ns) == UINT64_MAX && !atomic_load(&g_kern.active_timers);
    cspin_unlock(&heap.lock);
    free(heap.entries);
    ok &= deadline_after_ns((uint64_t)INT64_MAX - 2u, 10) == INT64_MAX;
    t_report(ok, "timer_resize_order_and_saturation", "%d private deadlines, capacity=%u", N, heap.cap);
}

static void test_queue_rollover_and_overflow(void) {
    static KronosFiber items[KRONOS_GLOBAL_RQ_CAP + 2];
    _Static_assert(KRONOS_DEQUE_CAP <= KRONOS_GLOBAL_RQ_CAP, "test storage too small");
    static ChaseLevDeque d;
    static GlobalRunQ q;
    const uint64_t starts[] = {(uint64_t)INT64_MAX - 2u, UINT64_MAX - 2u};
    int ok = 1;
    for (size_t k = 0; k < sizeof(starts)/sizeof(starts[0]); ++k) {
        uint64_t start = starts[k];
        deque_init(&d);
        atomic_store(&d.top, start);
        atomic_store(&d.bottom, start);
        for (int i = 0; i < KRONOS_DEQUE_CAP; ++i) if (!deque_push(&d, &items[i])) ok = 0;
        if (deque_push(&d, &items[0]) || deque_approx_size(&d) != KRONOS_DEQUE_CAP) ok = 0;
        KronosFiber *stolen = NULL;
        if (deque_steal_ex(&d, &stolen) != STEAL_OK || stolen != &items[0]) ok = 0;
        for (int i = KRONOS_DEQUE_CAP - 1; i > 0; --i) if (deque_pop(&d) != &items[i]) ok = 0;
        if (deque_pop(&d) || deque_steal_ex(&d, &stolen) != STEAL_EMPTY) ok = 0;

        grq_init(&q);
        atomic_store(&q.head, start);
        atomic_store(&q.tail, start);
        for (unsigned i = 0; i < KRONOS_GLOBAL_RQ_CAP; ++i) {
            uint64_t pos = start + i;
            atomic_store(&q.slots[grq_slot_idx(pos)].seq, pos);
        }
        for (int i = 0; i < KRONOS_GLOBAL_RQ_CAP + 2; ++i) grq_push(&q, &items[i]);
        if (!atomic_load(&q.ovf_nonempty)) ok = 0;
        if (grq_pop_overflow(&q) != &items[KRONOS_GLOBAL_RQ_CAP]) ok = 0;
        for (int i = 0; i < KRONOS_GLOBAL_RQ_CAP; ++i) if (grq_pop_ring(&q) != &items[i]) ok = 0;
        if (grq_pop(&q) != &items[KRONOS_GLOBAL_RQ_CAP + 1] || grq_has_item(&q) || grq_pop(&q)) ok = 0;
    }
    t_report(ok, "run_queue_rollover_and_real_spill", "full capacity, two spill entries, signed and unsigned boundaries");
}

static void test_channel_rollover_and_baton(void) {
    KronosChan ch;
    chan_init(&ch);
    uint64_t start = KRONOS_CHAN_POS_MASK - 2u, out = 0;
    atomic_store(&ch.enq_pos, start);
    atomic_store(&ch.deq_pos, start);
    for (unsigned i = 0; i < KRONOS_CHAN_CAP; ++i) {
        uint64_t p = (start + i) & KRONOS_CHAN_POS_MASK;
        atomic_store(&ch.slots[chan_slot_idx(p)].seq, p);
    }
    int ok = 1, wake = 0;
    for (unsigned i = 0; i < KRONOS_CHAN_CAP; ++i) if (chan_try_send(&ch, i) != 1) ok = 0;
    if (chan_try_send(&ch, 99) != 0) ok = 0;
    chan_close(&ch);
    chan_close(&ch);
    for (unsigned i = 0; i < KRONOS_CHAN_CAP; ++i) if (chan_try_recv(&ch, &out) != 1 || out != i) ok = 0;
    if (chan_try_recv(&ch, &out) != -1 || chan_try_send(&ch, 99) != -1) ok = 0;

    /* Control the reservation/publication interleaving without relying on
     * thread timing. These nonblocking core calls return a wake mask instead
     * of actually dispatching our synthetic waiter registrations. */
    chan_init(&ch);
    ChanSlot *first = &ch.slots[chan_slot_idx(0)];
    atomic_store(&ch.enq_pos, 1u); /* sender 0 has not published yet */
    if (chan_try_send_core(&ch, 22, &wake) != 1 || chan_try_recv_core(&ch, &out, &wake) != 0) ok = 0;
    first->val = 11;
    atomic_store_explicit(&first->seq, 1u, memory_order_release);
    atomic_store(&ch.recv_waiters, 2u);
    if (chan_try_recv_core(&ch, &out, &wake) != 1 || out != 11 || !(wake & CHAN_WAKE_RECV)) ok = 0;
    if (chan_try_recv_core(&ch, &out, &wake) != 1 || out != 22 || (wake & CHAN_WAKE_RECV)) ok = 0;

    chan_init(&ch);
    for (unsigned i = 0; i < KRONOS_CHAN_CAP; ++i) if (chan_try_send_core(&ch, i, &wake) != 1) ok = 0;
    atomic_store(&ch.deq_pos, 1u); /* receiver 0 has not recycled its slot */
    if (chan_try_recv_core(&ch, &out, &wake) != 1 || out != 1 || chan_try_send_core(&ch, 31, &wake) != 0) ok = 0;
    atomic_store_explicit(&first->seq, KRONOS_CHAN_CAP, memory_order_release);
    atomic_store(&ch.send_waiters, 2u);
    if (chan_try_send_core(&ch, 31, &wake) != 1 || !(wake & CHAN_WAKE_SEND)) ok = 0;
    if (chan_try_send_core(&ch, 32, &wake) != 1 || (wake & CHAN_WAKE_SEND)) ok = 0;
    t_report(ok, "channel_rollover_close_and_wake_baton", "FIFO drain and same-side wake after out-of-order completion");
}

typedef struct {
    KronosLatch *done;
    _Atomic unsigned *arrived;
    uint32_t extra_flags;
    int errors;
} MxcsrCase;

static void mxcsr_handoff_fiber(void *arg) {
    MxcsrCase *a = arg;
    uint32_t saved = kronos_mxcsr_get();
    uint32_t want = 0x1F80u | 0x20u | a->extra_flags; /* same controls, different sticky flags */
    atomic_fetch_add(a->arrived, 1u);
    while (atomic_load(a->arrived) != 2u) kronos_yield();
    for (int i = 0; i < 100; ++i) {
        kronos_mxcsr_set(want);
        kronos_yield();
        if (kronos_mxcsr_get() != want) ++a->errors;
    }
    kronos_mxcsr_set(saved);
    latch_done(a->done);
}

static void test_switch_full_mxcsr(void) {
    KronosLatch done;
    latch_init(&done, 2u);
    _Atomic unsigned arrived = 0;
    MxcsrCase args[2] = {{&done, &arrived, 1u, 0}, {&done, &arrived, 4u, 0}};
    for (int i = 0; i < 2; ++i) {
        KronosFiber *f = kronos_prepare_fiber(mxcsr_handoff_fiber, &args[i], 0, 0);
        pinned_q_push(&g_kern.workers[0].pinned, f);
    }
    (void)kronos_wake_worker(0);
    latch_wait(&done);
    t_report(!args[0].errors && !args[1].errors, "full_mxcsr_across_handoffs", "mismatches=%d", args[0].errors + args[1].errors);
}

typedef struct { KronosLatch *done; int moved; uint32_t hits; } AsyncCase;

static void async_worker_probe(void *arg) {
    AsyncCase *a = arg;
    KronosWorker *initial = kronos_self();
    uint64_t limit = deadline_after_ns(monotonic_ns(), UINT64_C(2000000000));
    /* No explicit yield: only involuntary scheduling can move this frame. */
    do {
        (void)kronos_preempt_canary_sse2(12345, 100000);
        if (kronos_self() != initial) a->moved = 1;
        a->hits = kronos_current_fiber_preempt_hits();
    } while (a->hits < 2u && monotonic_ns() < limit);
    latch_done(a->done);
}

static void test_async_resume_worker(void) {
    if (!g_kern.preempt_supported) { puts("  [SKIP] async_resume_worker: async preemption unavailable"); return; }
    KronosLatch done;
    latch_init(&done, 4u);
    AsyncCase args[4] = {{0}};
    for (int i = 0; i < 4; ++i) args[i].done = &done;
    kronos_spawn_batch(async_worker_probe, args, sizeof(args[0]), 4, 1);
    latch_wait(&done);
    unsigned hits = 0;
    int moved = 0;
    for (int i = 0; i < 4; ++i) { hits += args[i].hits; moved |= args[i].moved; }
    t_report(!moved && hits, "async_resume_worker", "worker_changed=%d preemptions=%u", moved, hits);
}

static void test_scale_only_no_inputs(void) {
    float c[2][4] = {{1, -2, 41, 42}, {3, -4, 43, 44}};
    GemmTuning ignored = {0};
    kronos_sgemm_tn(0, 1, 2, 2, 19, 0.0f, NULL, 0, NULL, 0, -2.0f, &c[0][0], 4, ignored, NULL, NULL);
    int ok = c[0][0] == -2 && c[0][1] == 4 && c[1][0] == -6 && c[1][1] == 8;
    c[0][0] = c[1][0] = make_qnan_f32();
    kronos_sgemm_tn(1, 0, 2, 2, 0, 1.0f, NULL, 0, NULL, 0, 0.0f, &c[0][0], 4, ignored, NULL, NULL);
    ok &= c[0][0] == 0 && c[0][1] == 0 && c[1][0] == 0 && c[1][1] == 0;
    ok &= c[0][2] == 41 && c[0][3] == 42 && c[1][2] == 43 && c[1][3] == 44;
    kronos_sgemm_tn(0, 0, 2, 2, 0, 1.0f, NULL, 0, NULL, 0, 1.0f, NULL, 0, ignored, NULL, NULL);
    t_report(ok, "scale_only_without_operands_or_workspace", "beta=0/1/general, null operands, padded rows");
}

static void test_vnni_long_accumulation(void) {
    if (!g_cpu.has_avx512vnni) { puts("  [SKIP] long_vnni: AVX-512 VNNI unavailable"); return; }
    static const int blocks[] = {1, 16383, 16384, 16385, 32769};
    size_t bytes = 32769u * 64u;
    uint8_t *a = xaligned_alloc(64, bytes);
    int8_t *b = xaligned_alloc(64, bytes);
    memset(a, 255, bytes);
    int ok = kronos_vnni_dot_u8s8(0, NULL, NULL) == 0 && kronos_vnni_dot_u8s8(-1, NULL, NULL) == 0;
    for (int value = -128; value <= 127; value += 255) {
        memset(b, (unsigned char)value, bytes);
        for (size_t i = 0; i < sizeof(blocks)/sizeof(blocks[0]); ++i) {
            int64_t want = (int64_t)blocks[i] * 64 * 255 * value;
            if (kronos_vnni_dot_u8s8(blocks[i], a, b) != want) ok = 0;
        }
    }
    free(a); free(b);
    t_report(ok, "long_vnni", "positive and negative sums beyond int32 lanes, up to 32769 blocks");
}

#endif
