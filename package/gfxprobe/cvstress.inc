// cvstress: do pthread mutexes and condition variables of this guest ever lose a wake-up or let two threads in at once?
// Each pair is metal2vulkan's hand-over between an encoder and its lowering thread (render/deferral.rs): a producer that hands
// work and waits for room while 16 pieces are handed, a consumer that sleeps while no slot is queued, one mutex and one
// condition variable a side. No Metal, no GPU. A pair that stands still for 2 s is a lost wake-up: its state is printed as the two
// threads see it (the condition variables' sequence words too: L waits begun, S waits ended, U waits signalled), and both are
// signalled again so that the run goes on.
#define CV_ROOM 16
struct cvPair {
    pthread_mutex_t state, queue;
    pthread_cond_t room, wake;
    // under state
    unsigned handed, lowered; bool queued;
    unsigned long plain;                        // counted without atomics by both sides: a lost count is a broken mutex
    // under queue
    unsigned slots; bool parked;
    // the threads' own
    _Atomic unsigned long produced, consumed, waits, sleeps, counts;
    _Atomic bool stop;
    unsigned work, index;
};
static _Atomic unsigned cvSink;
static void cvWork(unsigned n) { for (unsigned i = 0; i < n; ++i) atomic_fetch_add_explicit(&cvSink, 1, memory_order_relaxed); }
static void cvCount(struct cvPair *p) { p->plain = p->plain + 1; atomic_fetch_add_explicit(&p->counts, 1, memory_order_relaxed); }

static void *cvProducer(void *arg) {
    struct cvPair *p = arg;
    unsigned spin = p->index * 7 + 1;
    while (!atomic_load_explicit(&p->stop, memory_order_relaxed)) {
        cvWork((spin = spin * 1103515245 + 12345) >> 16 & p->work);
        pthread_mutex_lock(&p->state);
        cvCount(p);
        p->handed++;
        bool unqueued = !p->queued, full;
        p->queued = true;
        full = p->handed >= CV_ROOM;
        pthread_mutex_unlock(&p->state);
        if (unqueued) {
            pthread_mutex_lock(&p->queue);
            p->slots++;
            if (p->parked) pthread_cond_signal(&p->wake);
            pthread_mutex_unlock(&p->queue);
        }
        if (full) {
            pthread_mutex_lock(&p->state);
            while (p->handed >= CV_ROOM && !atomic_load_explicit(&p->stop, memory_order_relaxed)) {
                atomic_fetch_add_explicit(&p->waits, 1, memory_order_relaxed);
                pthread_cond_wait(&p->room, &p->state);
            }
            pthread_mutex_unlock(&p->state);
        }
        atomic_fetch_add_explicit(&p->produced, 1, memory_order_relaxed);
    }
    return NULL;
}

static void *cvConsumer(void *arg) {
    struct cvPair *p = arg;
    unsigned spin = p->index * 13 + 5;
    for (;;) {
        pthread_mutex_lock(&p->queue);
        while (!p->slots) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) { pthread_mutex_unlock(&p->queue); return NULL; }
            p->parked = true;
            atomic_fetch_add_explicit(&p->sleeps, 1, memory_order_relaxed);
            pthread_cond_wait(&p->wake, &p->queue);
            p->parked = false;
        }
        p->slots--;
        pthread_mutex_unlock(&p->queue);
        for (;;) {
            pthread_mutex_lock(&p->state);
            cvCount(p);
            if (!p->handed) { p->queued = false; pthread_mutex_unlock(&p->state); break; }
            p->handed--;
            pthread_mutex_unlock(&p->state);
            pthread_cond_broadcast(&p->room);
            cvWork((spin = spin * 1103515245 + 12345) >> 16 & p->work);
            pthread_mutex_lock(&p->state);
            p->lowered++;
            pthread_mutex_unlock(&p->state);
            pthread_cond_broadcast(&p->room);
            atomic_fetch_add_explicit(&p->consumed, 1, memory_order_relaxed);
        }
    }
}

static void cvWords(const char *name, const pthread_cond_t *c) {
    const uint32_t *w = (const uint32_t *)c;    // sig, lock, flags, busy, then the three words
    printf("    %s: L %#x S %#x U %#x\n", name, w[6], w[7], w[8]);
}

static int cvStress(unsigned pairs, unsigned seconds, unsigned work, bool threadsOfCaller) {
    if (!pairs || pairs > 64) { printf("cvstress: 1 to 64 pairs\n"); return 2; }
    struct cvPair *all = calloc(pairs, sizeof *all);
    pthread_t (*threads)[2] = calloc(pairs, sizeof *threads);
    unsigned long *last = calloc(pairs, sizeof *last);
    unsigned *still = calloc(pairs, sizeof *still);
    if (!all || !threads || !last || !still) return 2;
    unsigned stalls = 0, broken = 0;
    pthread_attr_t high;
    pthread_attr_init(&high);
    // The qualities of service of the two threads metal2vulkan runs so; the caller's (default) with `plain`.
    if (!threadsOfCaller) pthread_attr_set_qos_class_np(&high, QOS_CLASS_USER_INTERACTIVE, 0);
    for (unsigned i = 0; i < pairs; ++i) {
        struct cvPair *p = &all[i];
        pthread_mutex_init(&p->state, NULL); pthread_mutex_init(&p->queue, NULL);
        pthread_cond_init(&p->room, NULL); pthread_cond_init(&p->wake, NULL);
        p->work = work; p->index = i;
        if (pthread_create(&threads[i][0], NULL, cvProducer, p) || pthread_create(&threads[i][1], &high, cvConsumer, p)) return 2;
    }
    for (unsigned tick = 0; tick < seconds * 10; ++tick) {
        usleep(100000);
        for (unsigned i = 0; i < pairs; ++i) {
            struct cvPair *p = &all[i];
            unsigned long now = atomic_load(&p->produced) + atomic_load(&p->consumed);
            if (now != last[i]) { last[i] = now; still[i] = 0; continue; }
            if (++still[i] < 20) continue;
            still[i] = 0;
            pthread_mutex_lock(&p->queue);
            pthread_mutex_lock(&p->state);
            printf("  STALL pair %u at %.1f s, after %lu waits and %lu sleeps: handed %u, queued %d; slots %u, parked %d\n", i, tick / 10.0,
                   atomic_load(&p->waits), atomic_load(&p->sleeps), p->handed, p->queued, p->slots, p->parked);
            cvWords("room", &p->room); cvWords("wake", &p->wake);
            pthread_mutex_unlock(&p->state);
            pthread_mutex_unlock(&p->queue);
            pthread_cond_broadcast(&p->room); pthread_cond_broadcast(&p->wake);
            stalls++;
            fflush(stdout);
        }
    }
    unsigned long waits = 0, sleeps = 0, produced = 0;
    for (unsigned i = 0; i < pairs; ++i) {
        struct cvPair *p = &all[i];
        atomic_store(&p->stop, true);
        for (unsigned k = 0; k < 2; ++k) {
            // Signalled until each thread saw the stop, whichever wait it is in.
            for (;;) {
                pthread_mutex_lock(&p->state); pthread_cond_broadcast(&p->room); pthread_mutex_unlock(&p->state);
                pthread_mutex_lock(&p->queue); pthread_cond_broadcast(&p->wake); pthread_mutex_unlock(&p->queue);
                if (pthread_kill(threads[i][k], 0)) break;
                usleep(2000);
            }
            pthread_join(threads[i][k], NULL);
        }
        if (p->plain != atomic_load(&p->counts)) {
            printf("  BROKEN MUTEX pair %u: %lu counted under it, %lu counts made\n", i, p->plain, atomic_load(&p->counts));
            broken++;
        }
        waits += atomic_load(&p->waits); sleeps += atomic_load(&p->sleeps); produced += atomic_load(&p->produced);
    }
    printf("cvstress: %u pairs, %u s: %lu pieces, %lu waits for room, %lu sleeps; %u lost wake-ups, %u broken mutexes\n",
           pairs, seconds, produced, waits, sleeps, stalls, broken);
    return stalls || broken ? 1 : 0;
}
