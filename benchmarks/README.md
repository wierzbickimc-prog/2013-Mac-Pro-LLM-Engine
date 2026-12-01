# Tahiti engine benchmarks

See the [executive summary and experiment overview](../README.md) and the
[detailed benchmark results](RESULTS.md).

The build uses upstream llama.cpp at commit
`3e23348afe000eb584a1536f2ee07edb01b01a26` with native CPU instructions and
Vulkan. The checkout and build live under this project. The system inference
installation is separate.

```bash
bash benchmarks/build-engine.sh
GGML_VK_VISIBLE_DEVICES=1,0 build/tahiti/bin/llama-server --list-devices
```

The pilot expects `models/Qwen3.6-35B-A3B-Q4_K_M.gguf` with SHA-256
`f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8`.
Each case starts a fresh server, runs one warmup and uses 512- and 1,536-token
fixtures with greedy generation and KV prefix reuse disabled. The MoE cache
persists across requests in cache cases. Each output directory contains the
server log, input and output hashes, raw timings, and sampled peak device VRAM.
The fixtures are intended for timing and same-model regression checks.

```bash
sha256sum models/Qwen3.6-35B-A3B-Q4_K_M.gguf
series="results/$(date +%Y%m%d_%H%M%S)-replication"
for case in cpu single dual ub64 ub256 cache2-cpu; do
  bash benchmarks/tahiti-pilot.sh "$case" "$series/$case"
done
```

Keep other inference processes idle during a run. The device order on this host
puts the display-free D700 first. The pilot accepts overrides for
`GGML_VK_VISIBLE_DEVICES`, `THREADS`, `UBATCH`, `LOAD_MODE`, `CONTEXT`,
`PROMPTS`, `DECODE`, `WARMUP_DECODE`, and `REPETITIONS`. Record them
when reproducing a case. Start with one case at a time to check VRAM headroom.

## Host-to-VRAM upload probe

The probe times GGML uploads with synchronization after one or up to eight
requests. It measures pageable RAM, the backend's host allocation, and
explicit copies into a bounded staging buffer. It checks device readback.
Run the probe in both device orders to distinguish a card-specific effect
from the backend's logical device numbering.

```bash
c++ -std=c++17 -O3 -Wall -Wextra -Werror \
  -Iupstream/llama.cpp/ggml/include benchmarks/vulkan-upload.cpp \
  -Lbuild/tahiti/bin -Wl,-rpath,"$PWD/build/tahiti/bin" \
  -lggml -lggml-base -o build/tahiti/bin/vulkan-upload
for order in 0,1 1,0; do
  for device in Vulkan0 Vulkan1; do
    GGML_VK_VISIBLE_DEVICES="$order" build/tahiti/bin/vulkan-upload "$device"
  done
done
```
