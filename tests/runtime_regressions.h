/* White-box cases for the reviewed runtime, included only by test_suite.c. */
#ifndef KRONOS_RUNTIME_REGRESSIONS_H
#define KRONOS_RUNTIME_REGRESSIONS_H

static void test_61_dispatch_fairness(void) {
    /* Before startup: synthetic queue ownership, no racing steals. Keep the
     * local bottom perpetually occupied and require progress for other sources. */
    KronosWorker *w = xaligned_alloc(64, sizeof(*w));
    memset(w, 0, sizeof(*w));
    grq_init(&g_kern.global_rq); pinned_q_init(&w->pinned); deque_init(&w->deque); inbox_init(&w->inbox);
    KronosFiber f[4] = {0};
    (void)deque_push(&w->deque, &f[0]); /* oldest local */
    (void)deque_push(&w->deque, &f[1]); /* hot LIFO entry */
    (void)inbox_push(&w->inbox, &f[2]);
    grq_push(&g_kern.global_rq, &f[3]);
    unsigned seen = 0, first_shared = 0;
    for (unsigned tick = 1; tick <= 5u*KRONOS_FAIR_INTERVAL; ++tick) {
        KronosFiber *next = worker_take_ready(w, false);
        if (next == &f[1]) (void)deque_push(&w->deque, next);
        else if (next == &f[0]) seen |= 1u;
        else if (next == &f[2] || next == &f[3]) {
            if (!first_shared) first_shared = tick;
            seen |= next == &f[2] ? 2u : 4u;
        }
    }
    w->io.pending = 1;
    w->dispatch_ticks = KRONOS_FAIR_INTERVAL - 1u;
    bool io_turn = !worker_take_ready(w, false);
    /* Same setup, now with a single owner straddling uint64 rollover. */
    int prior_workers = g_kern.num_cores;
    g_kern.num_cores = 1;
    atomic_store(&w->deque.top, UINT64_MAX-1u); atomic_store(&w->deque.bottom, UINT64_MAX-1u);
    int single_ok = deque_push(&w->deque, f) && deque_push(&w->deque, f+1) && deque_push(&w->deque, f+2) &&
                    worker_take_local(w, false) == f+2 && worker_take_local(w, true) == f &&
                    worker_take_local(w, false) == f+1 && !worker_take_local(w, true) && !worker_take_local(w, false);
    g_kern.num_cores = prior_workers;
    t_report(single_ok, "single_worker_deque_endpoints", "alternate newest and oldest over cursor wrap");
    free(w);
    t_report(seen == 7u && first_shared == 61u && io_turn, "61_hop_fairness_and_io_turn",
             "oldest/inbox/global=%u first_shared=%u io_turn=%d", seen, first_shared, io_turn);
}

static void test_and_jcc_layout(void) {
    /* Exercise Intel padding on EVERY host, before worker startup. Inspect
     * final byte offsets in both branch layouts, not just the DCE counters. */
    int intel = g_cpu.is_intel, errors = 0, cases = 0;
    g_cpu.is_intel = 1;
    static const int32_t imm[] = {0, 1, 128, -2, INT32_MIN};
    for (int variant = -1; variant < 5; ++variant) for (int high = 0; high <= 1; ++high)
    for (int fill = 0; fill < 32; ++fill) for (int path = 0; path < 3; ++path) {
        KBpfInsn p[64]; int n = 0, alternate = -1;
        bool back = path == 1;
        uint8_t d = high ? 7 : 0;
        p[n++] = (KBpfInsn){.op=KOP_MOV_REG,.dst=d,.src=1};
        if (path == 2) { /* Jcc itself is a legal target, with live incoming flags. */
            p[n++] = (KBpfInsn){.op=KOP_CMP_IMM,.dst=1};
            alternate = n;
            p[n++] = (KBpfInsn){.op=KOP_JE};
        }
        for (int i = 0; i < fill; ++i) p[n++] = (KBpfInsn){.op=KOP_BSWAP64,.dst=d};
        int a = n;
        p[n++] = (KBpfInsn){.op=variant < 0 ? KOP_AND_REG : KOP_AND_IMM,.dst=d,.src=2,.imm32=variant < 0 ? 0 : imm[variant]};
        p[n++] = (KBpfInsn){.op=KOP_CMP_IMM,.dst=d};
        int j = n;
        if (alternate >= 0) p[alternate].imm32 = j;
        p[n++] = (KBpfInsn){.op=KOP_JNE,.imm32=back ? 0 : j+2};
        p[n++] = (KBpfInsn){.op=KOP_MOV_IMM,.dst=d,.imm32=17};
        p[n++] = (KBpfInsn){.op=KOP_MOV_REG,.dst=0,.src=d};
        p[n++] = (KBpfInsn){.op=KOP_RET};
        KBpfAnalysis an; char err[96];
        uint32_t caps = back ? KBPF_CAP_BOUNDED_LOOP : KBPF_CAP_NONE;
        if (kbpf_verify(p, n, caps, err, sizeof(err), &an) != 0) { ++errors; continue; }
        for (unsigned short_form = 0; short_form <= 1; ++short_form) {
            uint8_t code[1024], shorts[64] = {0}; shorts[j] = (uint8_t)short_form;
            JitBuf buf = {.buf=code,.cap=sizeof(code)};
            size_t offsets[64], abort_off; JitPatch patches[128];
            int np, ph, de, pz, pads;
            kbpf_emit_pass(p, n, caps, &an, shorts, &buf, offsets, &abort_off, patches, &np, &ph, &de, &pz, &pads);
            size_t width = variant < 0 ? 3u : variant == 0 ? 2u+(unsigned)high : variant == 1 ? 3u+(unsigned)high :
                           variant == 2 ? (high ? 7u : 5u) : variant == 3 ? 4u : (high ? 7u : 6u);
            size_t end = offsets[j] + (back || short_form ? 2u : 6u);
            if (buf.overflow || offsets[j] != offsets[a]+width || offsets[a+1] != offsets[j] ||
                offsets[a]/32 != (end-1)/32 || !(end & 31u)) ++errors;
            ++cases;
        }
    }
    g_cpu.is_intel = intel;
    t_report(cases && !errors, "and_cmp0_jcc_fused_layout", "layouts=%d errors=%d", cases, errors);
}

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
    chan_init(&ch);
    atomic_store(&ch.enq_pos, 1u); /* close is sequenced after a sender reserved slot zero */
    chan_close(&ch);
    if (chan_try_recv(&ch, &out) != 0) ok = 0;
    first->val = 47;
    atomic_store_explicit(&first->seq, 1u, memory_order_release);
    if (chan_try_recv(&ch, &out) != 1 || out != 47 || chan_try_recv(&ch, &out) != -1) ok = 0;
    t_report(ok, "channel_rollover_close_and_wake_baton", "FIFO drain, reserved head at close, and same-side wake");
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

enum { LAST_ITEM_ROUNDS = 300 };
typedef struct {
    ChaseLevDeque deque;
    pthread_barrier_t phase;
    KronosFiber *stolen;
} LastItemRace;

static void deque_race_phase(LastItemRace *a) {
    int rc = pthread_barrier_wait(&a->phase);
    if (rc != PTHREAD_BARRIER_SERIAL_THREAD) check_pthread(rc, "deque phase");
}

static void *deque_race_thief(void *arg) {
    LastItemRace *a = arg;
    for (int i = 0; i < LAST_ITEM_ROUNDS; ++i) {
        deque_race_phase(a);
        a->stolen = NULL;
        if (i % 3 != 0) (void)deque_steal_ex(&a->deque, &a->stolen);
        deque_race_phase(a);
        if (i % 3 == 0) (void)deque_steal_ex(&a->deque, &a->stolen);
        deque_race_phase(a);
    }
    return NULL;
}

static void test_last_item_claim(void) {
    LastItemRace a = {0};
    KronosFiber items[2] = {0};
    deque_init(&a.deque);
    atomic_store(&a.deque.top, UINT64_MAX - LAST_ITEM_ROUNDS/2);
    atomic_store(&a.deque.bottom, UINT64_MAX - LAST_ITEM_ROUNDS/2);
    check_pthread(pthread_barrier_init(&a.phase, NULL, 2), "deque barrier init");
    pthread_t t;
    check_pthread(pthread_create(&t, NULL, deque_race_thief, &a), "create thief");
    int ok = 1, owner_wins = 0;
    for (int i = 0; i < LAST_ITEM_ROUNDS; ++i) {
        KronosFiber *want = &items[i & 1], *mine = NULL;
        if (!deque_push(&a.deque, want)) ok = 0;
        deque_race_phase(&a);
        if (i % 3 != 1) mine = deque_pop(&a.deque);
        deque_race_phase(&a);
        if (i % 3 == 1) mine = deque_pop(&a.deque);
        deque_race_phase(&a);
        if (!((mine == want && !a.stolen) || (!mine && a.stolen == want)) || deque_approx_size(&a.deque)) ok = 0;
        owner_wins += mine != NULL;
    }
    check_pthread(pthread_join(t, NULL), "join thief");
    check_pthread(pthread_barrier_destroy(&a.phase), "deque barrier destroy");
    t_report(ok && owner_wins >= LAST_ITEM_ROUNDS/3 && owner_wins <= 2*LAST_ITEM_ROUNDS/3,
             "last_item_owner_vs_thief", "owner-first, thief-first and competing CAS over rollover; owner won %d/%d", owner_wins, LAST_ITEM_ROUNDS);
}

static void test_pinned_fifo_batches(void) {
    PinnedQueue q;
    KronosFiber f[6] = {0};
    pinned_q_init(&q);
    pinned_q_push_local(&q, f);
    pinned_q_push(&q, f+1); pinned_q_push(&q, f+2);
    pinned_q_push_local(&q, f+3); /* harvest both older remote entries */
    pinned_q_push(&q, f+4);
    int ok = pinned_q_pop_nopreempt(&q) == f;
    pinned_q_push_local(&q, f+5);
    for (int i = 1; i < 6; ++i) {
        if (!pinned_q_has_item(&q) || pinned_q_pop_nopreempt(&q) != f+i || f[i].next_waiter) ok = 0;
    }
    t_report(ok && !pinned_q_has_item(&q) && !pinned_q_pop_nopreempt(&q), "pinned_local_remote_fifo",
             "two remote batches interspersed with owner pushes and pops");
}

static _Atomic unsigned batch_nulls;
static void count_batch_arg(void *arg) {
    atomic_fetch_add_explicit(arg ? (_Atomic unsigned *)arg : &batch_nulls, 1, memory_order_relaxed);
}

static void test_batch_arguments(void) {
    _Atomic unsigned shared = 0;
    kronos_spawn_batch(NULL, NULL, SIZE_MAX, 0, 0);
    kronos_spawn_batch(count_batch_arg, NULL, 0, 7, 0);
    kronos_spawn_batch_pinned(count_batch_arg, NULL, 32, 5, 0);
    kronos_spawn_batch(count_batch_arg, &shared, 0, 3, 0);
    kronos_quiesce_in_flight();
    t_report(atomic_load(&batch_nulls) == 12 && atomic_load(&shared) == 3,
             "batch_null_and_shared_arguments", "empty, NULL with/without stride, repeated non-NULL argument");
}

static void pool_batch_parent(void *arg) {
    kronos_spawn_batch_pinned(count_batch_arg, arg, 0, 4 * KRONOS_LOCAL_POOL_MAX, 0);
}

static void test_pool_transfers(void) {
    _Atomic unsigned ran = 0;
    kronos_spawn_batch_pinned(pool_batch_parent, &ran, 0, g_kern.num_cores, 0);
    kronos_quiesce_in_flight(); /* no owners will mutate the pool snapshots */
    int ok = atomic_load(&ran) == (unsigned)(4 * KRONOS_LOCAL_POOL_MAX * g_kern.num_cores);
    int batch = 0;
    for (int i = -1; i < g_kern.num_cores; ++i) {
        KronosWorker *w = i < 0 ? NULL : &g_kern.workers[i];
        int expected = w ? w->local_pool_count : atomic_load(&g_kern.pool_count);
        KronosFiber *f = w ? w->local_pool_head : g_kern.pool_head;
        int n = 0;
        while (f && n < expected) { batch += f->from_batch; f = f->next_waiter; ++n; }
        if (f || n != expected) ok = 0;
    }
    t_report(ok && batch == atomic_load(&g_kern.batch_stacks_allocated), "stack_pool_batch_transfers",
             "checked global/local list lengths and all %d retained batch stacks after nested spawn", batch);
}

typedef struct { KronosDissemBarrier bar; KronosLatch done; int fd[2], read_ok, write_ok; } IoBarrier;

static void io_barrier_reader(void *arg) {
    IoBarrier *a = arg;
    char b = 0;
    a->read_ok = kronos_async_read(a->fd[0], &b, 1) == 1 && b == 'K';
    uint32_t epoch = 0;
    dissem_wait_group(&a->bar, 0, 0, 2, &epoch);
    latch_done(&a->done);
}

static void io_barrier_writer(void *arg) {
    IoBarrier *a = arg;
    int pending = kronos_self()->io.pending != 0;
    a->write_ok = send(a->fd[1], "K", 1, MSG_NOSIGNAL) == 1 && pending;
    (void)shutdown(a->fd[1], SHUT_WR);
    uint32_t epoch = 0;
    /* No other worker can poll this reactor or run either participant. */
    dissem_wait_group(&a->bar, 0, 1, 2, &epoch);
    latch_done(&a->done);
}

static void test_barrier_io_progress(void) {
    IoBarrier a = {0};
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, a.fd)) { perror("socketpair"); exit(1); }
    dissem_init(&a.bar, 2); latch_init(&a.done, 2);
    kronos_enqueue_fiber(kronos_prepare_fiber(io_barrier_reader, &a, 0, 0));
    kronos_enqueue_fiber(kronos_prepare_fiber(io_barrier_writer, &a, 0, 0));
    latch_wait(&a.done);
    char ignored;
    bool outside = kronos_async_read(a.fd[0], &ignored, 1) == -1 && errno == EPERM;
    close(a.fd[0]); close(a.fd[1]);
    t_report(a.read_ok && a.write_ok && outside, "barrier_drives_owner_reactor",
             "pending read, nonpreemptible barrier peers on worker 0, outside-fiber rejection");
}

static void test_jit_demand_and_snapshot(void) {
    const KBpfInsn p[] = {
        {.op=KOP_MOV_IMM,.dst=4,.imm32=3}, {.op=KOP_ADD_REG,.dst=6,.src=7}, {.op=KOP_XOR_REG,.dst=7,.src=6},
        {.op=KOP_SUB_IMM,.dst=4,.imm32=1}, {.op=KOP_CMP_IMM,.dst=4}, {.op=KOP_JNE,.imm32=1},
        {.op=KOP_MOV_REG,.dst=0,.src=1}, {.op=KOP_RET},
        {.op=KOP_JMP,.imm32=0} /* unreachable and must not add an emitted backedge */
    };
    KBpfAnalysis an;
    KBpfCompiled c;
    int ok = kbpf_verify(p, 9, KBPF_CAP_BOUNDED_LOOP, NULL, 0, &an) == 0 && an.backedges == 1 &&
             an.dead[1] && an.dead[2] && !an.dead[3] && !(an.prologue_zero_mask & 0xc0u);
    if (kbpf_jit_compile(p, 9, KBPF_CAP_BOUNDED_LOOP, &c, NULL, 0) == 0) {
        ok &= kbpf_call_jit(c.fn, 37, 0, 0) == 37 && c.dce_elided == 2;
        kbpf_jit_free(&c);
    } else ok = 0;
    /* One legal data store to a caller-owned immediate. The current call
     * must see its original literal; only a subsequent call sees the edit. */
    KBpfInsn data[] = {{.op=KOP_STORE64,.dst=2,.src=1,.idx=0}, {.op=KOP_MOV_IMM64,.dst=0,.imm64=37}, {.op=KOP_RET}};
    uint32_t caps = KBPF_CAP_MEM_BOUNDED | KBPF_CAP_MEM_WR;
    ok &= kbpf_exec_interp_ex(data, 3, caps, (uintptr_t)&data[1].imm64, 73, 8) == 37;
    ok &= data[1].imm64 == 73 && kbpf_exec_interp_ex(data, 3, caps, 0, 0, 0) == 73;
    t_report(ok, "jit_dead_recurrence_and_interp_snapshot", "observable control retained; stable checked instructions");
}

static void test_empty_microkernels(void) {
    const GemmKernelDesc *kernels[] = {&g_gemm_scalar, &g_gemm_avx2, &g_gemm_avx512, &g_gemm_avx512_9x48};
    float c[GEMM_MAX_NR * GEMM_MAX_MR], before[GEMM_MAX_NR * GEMM_MAX_MR];
    for (size_t i = 0; i < sizeof(c)/sizeof(*c); ++i) c[i] = -0.0f;
    memcpy(before, c, sizeof(c));
    for (size_t i = 0; i < sizeof(kernels)/sizeof(*kernels); ++i) {
        const GemmKernelDesc *kd = kernels[i];
        if (kd->isa_tier == 2 && !g_cpu.has_avx512f) continue;
        if (kd->isa_tier == 1 && !(g_cpu.has_avx2 && g_cpu.has_fma)) continue;
        kd->ukernel(0, NULL, NULL, c, GEMM_MAX_NR*4, 1, 1.0f);
        if (kd->edge_ukernel) kd->edge_ukernel(0, NULL, NULL, c, GEMM_MAX_NR*4, gemm_pack_edge_ctrl(1, 3, 7), 1.0f);
    }
    if (g_cpu.has_avx) kronos_pack_a_mr6_avx2_8k(-8, NULL, 0, NULL, 0, 1.0f);
    if (g_cpu.has_avx512f) {
        kronos_pack_a_mr14_avx512_16k(-16, NULL, 0, NULL, 0, 1.0f);
        kronos_pack_a_mr9_avx512_16k(-16, NULL, 0, NULL, 0, 1.0f);
    }
    t_report(!memcmp(c, before, sizeof(c)), "empty_microkernels_preserve_signed_zero", "no-op beta=1; nonpositive pack lengths");
}

static void test_cache_topology(void) {
    char tmp[] = "/tmp/kronos-cache-XXXXXX";
    if (!mkdtemp(tmp)) { perror("mkdtemp"); exit(1); }
    int dir = open(tmp, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir < 0) { perror("open cache fixture"); exit(1); }
    const char *indices[] = {"index2", "index7", "index9"};
    const char *keys[] = {"level", "type", "shared_cpu_list"};
    const char *values[][3] = {{"2", "Instruction", "3"}, {"2", "Unified", "18-19"}, {"3", "Data", "4,8"}};
    for (int i = 0; i < 3; ++i) {
        if (mkdirat(dir, indices[i], 0700)) { perror("mkdir cache index"); exit(1); }
        for (int j = 0; j < 3; ++j) {
            char path[64]; snprintf(path, sizeof(path), "%s/%s", indices[i], keys[j]);
            int fd = openat(dir, path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            size_t len = strlen(values[i][j]);
            if (fd < 0 || write(fd, values[i][j], len) != (ssize_t)len || close(fd)) { perror("write cache fixture"); exit(1); }
        }
    }
    int l2, l3;
    cache_domains_at(tmp, &l2, &l3);
    int ok = l2 == 18 && l3 == 4;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            char path[64]; snprintf(path, sizeof(path), "%s/%s", indices[i], keys[j]);
            if (unlinkat(dir, path, 0)) ok = 0;
        }
        if (unlinkat(dir, indices[i], AT_REMOVEDIR)) ok = 0;
    }
    close(dir);
    if (rmdir(tmp)) ok = 0;
    cache_domains_at(tmp, &l2, &l3);
    ok &= l2 < 0 && l3 < 0;
    int saved[4], ids[] = {18, 18, 4, -1};
    memcpy(saved, g_cpu.ordered_l2, sizeof(saved)); memcpy(g_cpu.ordered_l2, ids, sizeof(ids));
    CpuCoreSample sample = {.l2_bytes=600, .l2_shared=2};
    ok &= active_l2_bytes(&sample, 0, 3) == 300 && active_l2_bytes(&sample, 2, 3) == 600 &&
          active_l2_bytes(&sample, 3, 4) == 300;
    memcpy(g_cpu.ordered_l2, saved, sizeof(saved));
    t_report(ok, "sysfs_cache_levels_and_active_sharing", "noncanonical indices, instruction-only L2, missing domain");
}

#endif
