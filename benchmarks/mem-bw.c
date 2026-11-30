// STREAM-like host memory bandwidth: read (sum) and copy over a working set far
// beyond the 25 MiB L3. Usage: mem-bw [GiB]; thread count from OMP_NUM_THREADS.
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const size_t bytes = (size_t)((argc > 1 ? atof(argv[1]) : 2.0) * (1u << 30));
    const size_t n = bytes / sizeof(float);
    float *a = aligned_alloc(64, bytes), *b = aligned_alloc(64, bytes);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        a[i] = 1.0f;
        b[i] = 0.0f;
    }
    double best_read = 1e9, best_copy = 1e9;
    volatile float sink = 0;
    for (int rep = 0; rep < 6; ++rep) {
        double t0 = now();
        float total = 0;
#pragma omp parallel reduction(+ : total)
        {
            __m256 acc = _mm256_setzero_ps();
#pragma omp for schedule(static)
            for (size_t i = 0; i < n; i += 8) {
                acc = _mm256_add_ps(acc, _mm256_load_ps(a + i));
            }
            float lanes[8];
            _mm256_storeu_ps(lanes, acc);
            for (int j = 0; j < 8; ++j) total += lanes[j];
        }
        sink += total;
        double t1 = now();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i += 8) {
            _mm256_stream_ps(b + i, _mm256_load_ps(a + i));
        }
        double t2 = now();
        if (t1 - t0 < best_read) best_read = t1 - t0;
        if (t2 - t1 < best_copy) best_copy = t2 - t1;
    }
    printf("%d,%.2f,%.2f\n", omp_get_max_threads(), bytes / best_read / 1e9, 2.0 * bytes / best_copy / 1e9);
    free(a);
    free(b);
    return 0;
}
