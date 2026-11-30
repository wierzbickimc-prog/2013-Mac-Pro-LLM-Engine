#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace {
constexpr size_t kib = 1024;
constexpr size_t region = 64 * kib * kib;
using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;

bool measure(ggml_backend_t backend, ggml_tensor * target, uint8_t * source, const char * mode,
             uint8_t * staging = nullptr) {
    for (size_t i = 0; i < region; ++i) {
        source[i] = static_cast<uint8_t>(i ^ (i >> 7) ^ (i >> 17) ^ (i >> 23));
    }
    constexpr std::array<size_t, 5> sizes = {32 * kib, 576 * kib, 840 * kib, 1728 * kib, 32 * kib * kib};
    for (size_t bytes : sizes) {
        const size_t iterations = std::clamp(256 * kib * kib / bytes, size_t{16}, size_t{512});
        const size_t slots = region / bytes;
        ggml_backend_tensor_set_async(backend, target, source, 0, bytes);
        ggml_backend_synchronize(backend);
        for (size_t requested_group : {1, 8}) {
            const size_t uploads_per_sync = std::min(slots, requested_group);
            const auto start = std::chrono::steady_clock::now();
            for (size_t i = 0; i < iterations; ++i) {
                const size_t offset = i % slots * bytes;
                const uint8_t * upload = source + offset;
                if (staging) {
                    std::memcpy(staging + offset, upload, bytes);
                    upload = staging + offset;
                }
                ggml_backend_tensor_set_async(backend, target, upload, offset, bytes);
                if ((i + 1) % uploads_per_sync == 0) {
                    ggml_backend_synchronize(backend);
                }
            }
            ggml_backend_synchronize(backend);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::vector<uint8_t> readback(bytes);
            const size_t last = (iterations - 1) % slots * bytes;
            ggml_backend_tensor_get(target, readback.data(), last, bytes);
            if (!std::equal(readback.begin(), readback.end(), source + last)) {
                std::cerr << "Vulkan upload readback mismatch\n";
                return false;
            }
            std::cout << ggml_backend_name(backend) << ',' << mode << ',' << bytes << ',' << uploads_per_sync
                      << ',' << iterations << ',' << seconds * 1e6 / iterations
                      << ',' << bytes * iterations / seconds / 1e9 << '\n';
        }
    }
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::cerr << "Usage: vulkan-upload Vulkan0\n";
        return 1;
    }
    ggml_backend_load_all();
    const auto device = ggml_backend_dev_by_name(argv[1]);
    if (!device || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        std::cerr << "GPU backend not found\n";
        return 1;
    }
    const std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_dev_init(device, nullptr), ggml_backend_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!backend || !ctx) {
        std::cerr << "Could not initialize backend or context\n";
        return 1;
    }
    auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, region);
    const buffer_ptr target(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
    if (!target) {
        std::cerr << "Could not allocate device buffer\n";
        return 1;
    }
    std::cout << "device,host_buffer,bytes_per_upload,uploads_per_sync,iterations,us_per_upload,GB_per_s\n";
    std::vector<uint8_t> pageable(region);
    if (!measure(backend.get(), tensor, pageable.data(), "pageable")) {
        return 1;
    }
    const auto host_type = ggml_backend_dev_host_buffer_type(device);
    if (host_type) {
        const buffer_ptr host(ggml_backend_buft_alloc_buffer(host_type, region), ggml_backend_buffer_free);
        if (!host) {
            std::cerr << "Could not allocate the backend host buffer\n";
            return 1;
        }
        auto * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(host.get()));
        if (!measure(backend.get(), tensor, base, ggml_backend_buft_name(host_type)) ||
            !measure(backend.get(), tensor, pageable.data(), "staged", base)) {
            return 1;
        }
    }
}
