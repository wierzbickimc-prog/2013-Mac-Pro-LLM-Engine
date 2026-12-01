// Decode-shaped GGML microbenchmarks for one backend (CPU, Vulkan0, Vulkan1).
//
//   dense   : single-token matvec through stacked independent weight matrices
//             (Q8_0 2048x8192, the shape of a DeltaNet qkv projection), reported
//             as effective weight GB/s.
//   experts : MUL_MAT_ID with 256 Q4_K experts of 2048x512 and 8 selected per
//             token, one call per stacked layer; the gate projection of the model.
//   handoff : upload an 8 KiB activation, run a graph of N tiny ops, read 8 KiB
//             back. N=1 is the per-split round trip; the slope over N is the
//             per-dispatch cost.
//
// Output is CSV on stdout. Weights are real quantized random data replicated
// across matrices, so every matrix is a distinct allocation the size of the
// real tensor and reads are not served from cache.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;
using ctx_ptr = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using buf_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using galloc_ptr = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

ctx_ptr make_ctx(size_t n_tensors) {
    return ctx_ptr(ggml_init({ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(8192, false),
                              nullptr, true}),
                   ggml_free);
}

void fill_quantized(ggml_tensor * t, std::mt19937 & rng) {
    // quantize one matrix worth of rows and replicate it over the tensor
    const int64_t k = t->ne[0];
    const int64_t rows = std::min<int64_t>(ggml_nrows(t), 512);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> src(k * rows);
    for (auto & v : src) {
        v = dist(rng);
    }
    std::vector<uint8_t> chunk(ggml_row_size(t->type, k) * rows);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(chunk.data(), src.data(), chunk.size());
    } else {
        ggml_quantize_chunk(t->type, src.data(), chunk.data(), 0, rows, k, nullptr);
    }
    const size_t total = ggml_nbytes(t);
    for (size_t off = 0; off < total; off += chunk.size()) {
        ggml_backend_tensor_set(t, chunk.data(), off, std::min(chunk.size(), total - off));
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Runs `graph` `iters` times after warmups, with optional set/get around each run.
std::vector<double> time_graph(ggml_backend_t be, ggml_cgraph * graph, int iters, ggml_tensor * in = nullptr,
                               ggml_tensor * out = nullptr) {
    std::vector<float> host_in(in ? ggml_nelements(in) : 0, 0.5f);
    std::vector<float> host_out(out ? ggml_nelements(out) : 0);
    std::vector<double> us;
    for (int i = -5; i < iters; ++i) {
        const auto t0 = clock_type::now();
        if (in) {
            ggml_backend_tensor_set(in, host_in.data(), 0, ggml_nbytes(in));
        }
        if (getenv("PROBE_SPLIT_TIMING")) {
            // CPU record+submit vs GPU wait, accumulated over measured iterations
            static double rec_us = 0, wait_us = 0; static int n = 0;
            const auto a = clock_type::now();
            ggml_backend_graph_compute_async(be, graph);
            const auto b = clock_type::now();
            ggml_backend_synchronize(be);
            const auto c = clock_type::now();
            if (i >= 0) {
                rec_us += std::chrono::duration<double, std::micro>(b - a).count();
                wait_us += std::chrono::duration<double, std::micro>(c - b).count();
                if (++n == iters) {
                    std::cerr << "split: record+submit " << rec_us / n << " us, gpu wait " << wait_us / n << " us\n";
                    rec_us = wait_us = 0; n = 0;
                }
            }
        } else {
            ggml_backend_graph_compute(be, graph);
        }
        if (out) {
            ggml_backend_tensor_get(out, host_out.data(), 0, ggml_nbytes(out));
        } else {
            ggml_backend_synchronize(be);
        }
        const double t = std::chrono::duration<double, std::micro>(clock_type::now() - t0).count();
        if (i >= 0) {
            us.push_back(t);
        }
    }
    return us;
}

void bench_dense(ggml_backend_t be, int n_mats, std::mt19937 & rng) {
    const int64_t k = getenv("PROBE_K") ? std::atoll(getenv("PROBE_K")) : 2048;
    const int64_t m = getenv("PROBE_M") ? std::atoll(getenv("PROBE_M")) : 8192;
    auto wctx = make_ctx(n_mats + 2);
    std::vector<ggml_tensor *> w(n_mats);
    for (auto & t : w) {
        t = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_Q8_0, k, m);
    }
    auto * x = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, k);
    buf_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), be), ggml_backend_buffer_free);
    if (!wbuf) {
        std::cerr << "dense: allocation failed\n";
        return;
    }
    for (auto * t : w) {
        fill_quantized(t, rng);
    }
    fill_quantized(x, rng);

    auto gctx = make_ctx(2 * n_mats + 8);
    auto * g = ggml_new_graph_custom(gctx.get(), 8192, false);
    for (auto * t : w) {
        ggml_build_forward_expand(g, ggml_mul_mat(gctx.get(), t, x));
    }
    galloc_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)), ggml_gallocr_free);
    ggml_gallocr_alloc_graph(ga.get(), g);
    const double us = median(time_graph(be, g, 20));
    const double bytes = double(ggml_nbytes(w[0])) * n_mats;
    std::cout << ggml_backend_name(be) << ",dense_q8_0_" << k << "x" << m << "," << n_mats << "," << bytes / 1e6 << "," << us
              << "," << bytes / us / 1e3 << "\n";
}

void bench_experts(ggml_backend_t be, int n_layers, std::mt19937 & rng, ggml_type type = GGML_TYPE_Q4_K,
                   int64_t k = 2048, int64_t m = 512) {
    const int64_t n_exp = 256, n_used = 8;
    auto wctx = make_ctx(2 * n_layers + 4);
    std::vector<ggml_tensor *> w(n_layers), ids(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        w[l] = ggml_new_tensor_3d(wctx.get(), type, k, m, n_exp);
        ids[l] = ggml_new_tensor_2d(wctx.get(), GGML_TYPE_I32, n_used, 1);
    }
    auto * x = ggml_new_tensor_3d(wctx.get(), GGML_TYPE_F32, k, 1, 1);
    buf_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), be), ggml_backend_buffer_free);
    if (!wbuf) {
        std::cerr << "experts: allocation failed\n";
        return;
    }
    for (int l = 0; l < n_layers; ++l) {
        fill_quantized(w[l], rng);
        std::vector<int32_t> pick(n_exp);
        for (int i = 0; i < n_exp; ++i) {
            pick[i] = i;
        }
        std::shuffle(pick.begin(), pick.end(), rng);
        ggml_backend_tensor_set(ids[l], pick.data(), 0, n_used * sizeof(int32_t));
    }
    fill_quantized(x, rng);

    auto gctx = make_ctx(2 * n_layers + 8);
    auto * g = ggml_new_graph_custom(gctx.get(), 8192, false);
    for (int l = 0; l < n_layers; ++l) {
        ggml_build_forward_expand(g, ggml_mul_mat_id(gctx.get(), w[l], x, ids[l]));
    }
    galloc_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)), ggml_gallocr_free);
    ggml_gallocr_alloc_graph(ga.get(), g);
    const double us = median(time_graph(be, g, 20));
    const double bytes = double(ggml_nbytes(w[0])) / n_exp * n_used * n_layers;
    std::cout << ggml_backend_name(be) << ",experts_" << ggml_type_name(type) << "_" << k << "x" << m << "_top8," << n_layers << "," << bytes / 1e6 << ","
              << us << "," << bytes / us / 1e3 << "\n";
}

void bench_handoff(ggml_backend_t be, int n_ops, bool independent = false) {
    auto wctx = make_ctx(4);
    auto * x = ggml_new_tensor_1d(wctx.get(), GGML_TYPE_F32, 2048);
    buf_ptr wbuf(ggml_backend_alloc_ctx_tensors(wctx.get(), be), ggml_backend_buffer_free);
    auto gctx = make_ctx(n_ops + 8);
    auto * g = ggml_new_graph_custom(gctx.get(), 8192, false);
    ggml_tensor * cur = x;
    for (int i = 0; i < n_ops; ++i) {
        // independent ops all read x, so no barrier is needed between them
        cur = ggml_scale(gctx.get(), independent ? x : cur, 1.0001f);
        if (independent) {
            ggml_set_output(cur);
            ggml_build_forward_expand(g, cur);
        }
    }
    ggml_set_output(cur);
    ggml_build_forward_expand(g, cur);
    galloc_ptr ga(ggml_gallocr_new(ggml_backend_get_default_buffer_type(be)), ggml_gallocr_free);
    ggml_gallocr_alloc_graph(ga.get(), g);
    auto us = time_graph(be, g, 200, x, cur);
    std::sort(us.begin(), us.end());
    std::cout << ggml_backend_name(be) << (independent ? ",independent_ops," : ",handoff_ops,") << n_ops << ",0.008," << us[us.size() / 2] << ","
              << us[us.size() * 9 / 10] << "\n";
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "Usage: matvec-probe DEVICE [threads] [dense_mats] [expert_layers]\n";
        return 1;
    }
    const int threads = argc > 2 ? std::atoi(argv[2]) : 8;
    const int dense_mats = argc > 3 ? std::atoi(argv[3]) : 30;
    const int expert_layers = argc > 4 ? std::atoi(argv[4]) : 4;
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name(argv[1]);
    if (!dev) {
        std::cerr << "device not found: " << argv[1] << "\n";
        return 1;
    }
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> be(ggml_backend_dev_init(dev, nullptr),
                                                                   ggml_backend_free);
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto * reg = ggml_backend_dev_backend_reg(dev);
        auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_threads) {
            set_threads(be.get(), threads);
        }
    }
    std::mt19937 rng(1234);
    std::cout << "device,case,count,MB_or_payload,median_us,GB_per_s_or_p90_us\n";
    for (int n : {1, 10, 100}) {
        bench_handoff(be.get(), n);
    }
    bench_handoff(be.get(), 100, true);
    if (const char * types = getenv("PROBE_EXPERT_TYPES")) {
        // comma separated type names, e.g. q4_0,q4_K; gate/up shape then down shape
        std::string list(types);
        for (size_t a = 0; a <= list.size();) {
            size_t b = list.find(',', a);
            b = b == std::string::npos ? list.size() : b;
            const std::string name = list.substr(a, b - a);
            a = b + 1;
            int type = -1;
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                const char * tn = ggml_type_name((ggml_type) t);
                if (tn && name == tn) {
                    type = t;
                }
            }
            if (type < 0) {
                std::cerr << "unknown type " << name << "\n";
                continue;
            }
            bench_experts(be.get(), expert_layers, rng, (ggml_type) type, 2048, 512);
            bench_experts(be.get(), expert_layers, rng, (ggml_type) type, 512, 2048);
        }
        return 0;
    }
    if (getenv("PROBE_DENSE_ONLY")) {
        bench_dense(be.get(), dense_mats, rng);
        return 0;
    }
    if (const char * loop = getenv("PROBE_LOOP_SECONDS")) {
        // repeat the 100-op chained graph, for sampling profilers
        const auto end = clock_type::now() + std::chrono::duration<double>(std::atof(loop));
        while (clock_type::now() < end) {
            bench_handoff(be.get(), 100);
        }
        return 0;
    }
    if (getenv("PROBE_HANDOFF_ONLY")) {
        return 0;
    }
    bench_dense(be.get(), dense_mats, rng);
    bench_experts(be.get(), expert_layers, rng);
}
