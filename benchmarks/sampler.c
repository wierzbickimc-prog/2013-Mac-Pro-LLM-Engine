// Minimal unprivileged sampling profiler, loaded with LD_PRELOAD.
//   PROF_OUT=prefix  enables it; samples go to prefix.samples, the memory map to prefix.maps.
//   PROF_HZ=1000     sample rate in CPU-time Hz (ITIMER_PROF, whole process).
// Each sample: thread id, depth, then up to MAX_DEPTH return addresses.
#define _GNU_SOURCE
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>

#define MAX_DEPTH 48
#define MAX_SAMPLES 400000

typedef struct { int32_t tid; int32_t depth; void * pc[MAX_DEPTH]; } sample_t;

static sample_t * samples;
static volatile int n_samples;
static int enabled;

static void on_prof(int sig, siginfo_t * si, void * uc) {
    (void) sig; (void) si; (void) uc;
    int i = __atomic_fetch_add(&n_samples, 1, __ATOMIC_RELAXED);
    if (i >= MAX_SAMPLES) return;
    samples[i].tid = (int32_t) syscall(SYS_gettid);
    samples[i].depth = backtrace(samples[i].pc, MAX_DEPTH);
}

static void dump(void) {
    if (!enabled) return;
    struct itimerval off = {0};
    setitimer(ITIMER_PROF, &off, NULL);
    const char * prefix = getenv("PROF_OUT");
    char path[4096];
    snprintf(path, sizeof(path), "%s.samples", prefix);
    FILE * f = fopen(path, "wb");
    int n = n_samples < MAX_SAMPLES ? n_samples : MAX_SAMPLES;
    if (f) { fwrite(samples, sizeof(sample_t), n, f); fclose(f); }
    snprintf(path, sizeof(path), "%s.maps", prefix);
    FILE * out = fopen(path, "w");
    FILE * in = fopen("/proc/self/maps", "r");
    if (in && out) { char line[8192]; while (fgets(line, sizeof(line), in)) fputs(line, out); }
    if (in) fclose(in);
    if (out) fclose(out);
}

static void on_term(int sig) { dump(); signal(sig, SIG_DFL); raise(sig); }

__attribute__((constructor)) static void start(void) {
    if (!getenv("PROF_OUT")) return;
    samples = calloc(MAX_SAMPLES, sizeof(sample_t));
    if (!samples) return;
    void * warm[4];
    backtrace(warm, 4);  // load the unwinder before the first signal
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_prof;
    sa.sa_flags = SA_RESTART | SA_SIGINFO;
    sigaction(SIGPROF, &sa, NULL);
    signal(SIGTERM, on_term);
    signal(SIGINT, on_term);
    const int hz = getenv("PROF_HZ") ? atoi(getenv("PROF_HZ")) : 1000;
    struct itimerval it = {{0, 1000000 / hz}, {0, 1000000 / hz}};
    setitimer(ITIMER_PROF, &it, NULL);
    enabled = 1;
    atexit(dump);
}
