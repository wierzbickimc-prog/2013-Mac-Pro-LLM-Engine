# Tahiti-LLM — engineering specification and coding-agent handover

**Status:** Proposed project; no implementation or new hardware measurements completed.  
**Target:** Ubuntu 2013 Mac Pro (MacPro6,1), dual AMD FirePro D700, 64 GB RAM.  
**Primary model:** Qwen3.6-35B-A3B, Q4_K_M, text inference.  
**Goal:** Improve single-stream generation throughput using a hardware-aware heterogeneous inference runtime, without sacrificing model correctness.  
**Document date:** 2026-11-30.

## 1. Instructions for the coding agent

Read this entire document before modifying anything. Treat it as a project specification, not evidence that the proposed features already exist. Start with Phase 0 and Phase 1. Inspect the actual machine, installed drivers, existing llama.cpp checkout, model files and current server configuration. Do not overwrite the working inference installation, change kernel/driver settings, install packages, download large models, stop services, or make destructive changes without user approval. Create an isolated project directory and separate build. Preserve existing Paul-AI and Open WebUI integrations.

Work incrementally: establish a reproducible correctness/performance baseline, measure bottlenecks, propose a patch, test it, and retain or revert it based on evidence. Do not implement every optimization at once. Prefer small upstream-compatible patches over a rewrite until profiling justifies a dedicated runtime. Do not invent benchmark results or assume that any cited upstream feature is present. Check current upstream source, exact commit, supported flags and compatibility before use. Record failed experiments as well as successful ones.

Initial deliverables: hardware inventory, pinned upstream commit and build manifest, reproducible baseline commands, raw benchmark data, comparison report, and a recommendation for the first implementation patch. Ask for approval only when necessary for destructive changes, downloads, or system changes; otherwise proceed with read-only discovery and local project scaffolding.

## 2. Hardware and historical baseline

| Component | Known or assumed configuration |
|---|---|
| Host | Apple Mac Pro 2013, MacPro6,1 |
| CPU | Ivy Bridge-EP Xeon; exact SKU/core count to be discovered |
| Memory | 64 GB DDR3 ECC; actual channels/speed to be measured |
| GPU | 2 x AMD FirePro D700, Tahiti / GCN 1.0 |
| GPU memory | 6 GiB each; separate pools, not a unified 12 GiB pool |
| Rated bandwidth | 264 GB/s each, 528 GB/s aggregate theoretical only |
| GPU compute | Approximately 3.5 TFLOPS FP32 each |
| GPU ISA | Wave64; no modern matrix units or accelerated FP16 arithmetic / integer dot product |
| CPU ISA | AVX, SSSE3, F16C expected; no AVX2/FMA3; verify CPUID |
| OS | Ubuntu 24.04; previous kernel 6.8, Xorg |
| Backend | Mesa RADV Vulkan |
| Previous stable VRAM cap | 5.25 GiB per GPU |
| Previous best thread setting | 12; revalidate for the new model |
| Previous remote access | Tailscale/x11vnc; avoid disrupting display/remote access |

Historical measurements (not controlled cross-model comparisons):

| Model / quant | Context | Prompt t/s | Decode t/s |
|---|---:|---:|---:|
| Llama 3.1 8B Q4_K_M | 16384 | 159.17 | 18.55 |
| Gemma 4 E4B Q4_K_M | 32768 | 126.76 | 16.86 |
| Qwen3.5 9B Q4_K_M | 24576 | 174.75 | 16.44 |
| Qwen2.5 Coder 14B Q4_K_M | 8192 | 85.93 | 10.16 |
| DeepSeek R1 Distill Qwen 14B Q4_K_M | 8192 | 91.43 | 9.97 |
| Qwen3 30B A3B Q4_K_M CPU-MoE | unspecified | — | 5.984 |

Historical Qwen3 30B thread sweep at -ngl 99: 4 threads 4.706 t/s; 8 threads 5.764; 12 threads 5.984; 16 threads 4.163. Prior Qwen3.6 35B MTP depth 1 worked best on M1 Max; this is not evidence for Tahiti. Prior settings: split-mode layer, tensor-split 1,1, fit off, flash attention off, parallel 1, jinja, RADV_DEBUG=syncshaders,novm, RADV_PERFTEST=aco,gpl, GGML_VK_VISIBLE_DEVICES=0,1. Verify each setting on the current driver and build; preserve stability before experimenting with workarounds.

## 3. Model architecture and opportunity

Expected Qwen3.6-35B-A3B configuration, to verify against model config and GGUF metadata:

- 35B total parameters; approximately 3B active per token.
- 40 layers: 30 Gated DeltaNet recurrent linear attention and 10 full attention.
- 256 routed experts per layer; top 8 selected; one shared expert per layer.
- Hidden dimension 2048, routed expert intermediate size 512.
- One native MTP prediction layer; native maximum context 262144 (not a deployment target).
- Default deployment: 16K–32K context, single text session; 4K and 64K for characterization. No vision initially.

Only 8/256 = 3.125% of routed experts are selected per layer per token. Model fits quantized in system RAM; SSD streaming is unnecessary. Focus on reducing effective weight traffic and synchronization, not total parameter count. Routing must remain unchanged; cache affects placement only. Never prune or substitute experts silently.

## 4. Proposed architecture

```mermaid
flowchart TD
    A[OpenAI-compatible API] --> B[Inference scheduler]
    B --> G0[D700 0: layers 0–19, attention, cached experts]
    B --> CPU[Xeon: uncached experts, routing/cache control]
    B --> G1[D700 1: layers 20–39, attention, cached experts]
    G0 --- V0[Local 6 GiB VRAM]
    G1 --- V1[Local 6 GiB VRAM]
    CPU --- RAM[64 GB system RAM: model weights]
    RAM --- SSD[GGUF on SSD: initial load]
    B --> MTP[Native MTP and state rollback]
```

Start from llama.cpp/GGML (C/C++), Vulkan GLSL/SPIR-V, CPU intrinsics, Python for profiling, analysis, simulation and autotuning. Preserve API/tokenizer/sampling/model loading until evidence justifies replacement. OpenCL is an optional microbenchmark comparison, not a primary backend. ROCm is not a practical primary route for Tahiti. Rust is not required. Avoid assuming direct peer-to-peer GPU transfers or unified memory; query actual device capabilities and topology.

The initial layer split is illustrative; tune based on real tensor placement and performance. Keep attention, shared experts and other frequently used tensors resident where possible. CPU and GPU work on different selected experts in the same layer, merge weighted outputs with correct shared-expert gating and residual operations, then proceed to the next layer. Data dependencies prevent arbitrary overlap across sequential layers. Use persistent workers, preallocated staging buffers and asynchronous transfer/compute only where supported and beneficial.

## 5. Optimization workstreams

### A. Dynamic expert cache (highest initial research priority)

Investigate upstream MoE cache first. Each expert is hot (GPU resident), warm (candidate for GPU upload), or cold (CPU execution). Cache policy must never change model routing or selected experts. Retain host weights for all experts; allocate GPU cache separately per layer/device. Track cache residency by layer, expert ID, model hash, quantization and device. Pin in-flight entries until fences complete. Use bounded memory and deterministic fallback to CPU.

Test static frequency, LRU, LFU, decaying LFU, layer-weighted, co-activation and cost-aware policies. Compare demand-only vs optional prefetch; measure prediction usefulness, upload bytes, wasted uploads and eviction cost. Persistent routing profiles should be opt-in and store IDs/statistics rather than prompt text. Investigate coding, engineering, statistics and generic chat workload locality; evaluate on held-out prompts to avoid overfitting. Prefer CPU execution when cache miss upload + GPU execution is slower than direct CPU execution.

### B. Tahiti-native Vulkan kernels

Implement and compare only after identifying costly dispatches. Wave64-friendly reductions, contiguous/coalesced reads, quant unpack/dequant in registers, FP32 compute and accumulation as appropriate. Query subgroup support; do not assume modern subgroup or dot-product extensions. Candidate kernels: Q4/Q5 matvec, fused gate/up projections, SwiGLU, down projection and weighted expert sum, RMSNorm, Gated DeltaNet recurrent update. Benchmark memory traffic, dispatch overhead, occupancy/register pressure and numerical errors. Avoid excessive fusion if it reduces occupancy. Preserve original quantized values in initial layout-only experiments.

### C. Concurrent CPU/GPU execution

Prototype a per-layer work queue that launches GPU-resident expert work and dispatches CPU misses concurrently. Use compact activation transfers; avoid copying entire expert tensors on each miss. Merge in a stable deterministic order where practical. Collect CPU, GPU, transfer, wait and merge timings; use critical path rather than summing overlapping times. Compare sequential vs concurrent execution at identical routing, weights and prompts. Consider adaptive work assignment based on cache and measured costs. Bound queue depth, handle cancellation and failures, and validate recurrent state restoration.

### D. Dual GPU strategy

Compare layer split (default), functional split (e.g. MTP or selected operations on second GPU), and expert split (both GPUs process experts within one layer). Measure inter-device transfers, host staging and synchronization; do not assume 528 GB/s aggregate is achievable in single-token decode. Check upstream Vulkan changes relevant to Tahiti and non-resizable BAR; previous discussion referenced llama.cpp PR #30468 as a reported fix for a 2–4x multi-GPU regression. Verify actual issue/PR, merge status and applicability before attributing performance. Test both GPUs independently to isolate driver/device variation.

### E. Native MTP

Verify model includes compatible MTP weights and upstream supports this architecture on Vulkan/CPU hybrid. Test depth 0,1,2,3,4; depth 1 first. Record proposed/accepted tokens, acceptance distribution, verification latency, rejected-token cost, draft overhead, rollback time and net wall-clock throughput. Native MTP is preferable to an extra draft model if effective. Group verification to improve expert weight reuse and amortize dispatch. Ensure correct KV and DeltaNet state rollback, position handling, sampling compatibility and output distribution. Do not claim exact equivalence for stochastic runs based solely on matching seeds. Investigate adaptive depth only after fixed-depth benchmarks. Disable speculation when unsupported sampling controls or correctness problems arise; prior ds4 penalty patch experience motivates explicit testing of presence/repetition penalties.

### F. Ivy Bridge CPU kernels

Verify CPUID, physical cores, hyperthreads, affinity and effective memory bandwidth. Benchmark AVX floating arithmetic, SSSE3 unpack, F16C conversion, aligned/block-packed weight storage, persistent worker pools, complete-expert vs row-group assignment. Test physical cores first and hyperthreads separately. No AVX2/FMA3 instructions in custom code. Compare against upstream CPU kernels rather than assuming custom code is faster. Keep CPU and GPU concurrency tests separate from standalone throughput; shared memory/PCIe contention can change the optimum.

### G. Hardware-native weight format (later)

Keep GGUF as interchange. Repack weights at load without changing quantized values first; test Q4_0 versus Q4_K_M separately as a model-quality experiment. Candidate mixed formats: routed experts Q4_0 or repacked Q4_K; shared experts Q5_K/Q6_K; attention Q5_K/Q6_K; router FP16/FP32; norms FP32; recurrent state FP32 initially; MTP Q4–Q8. These are experiments, not mandatory conversions. Validate round-trip representation, output accuracy, model size, load time and memory overhead. Aim for contiguous expert blocks, Wave64 alignment, simple scales/unpacking, shared CPU/GPU layout where profitable. Cache repacked files keyed by source hash and format version.

## 6. Provisional memory budget

All allocations are estimates; inspect actual GGUF tensor sizes and runtime allocations first. Per GPU budget (GiB): resident weights 1.65, expert cache 2.50, context/state 0.70, compute buffers 0.40, reserve 0.75. Total 6; active cap 5.25. Account for display/driver use, MTP weights, staging allocations, quantized KV and DeltaNet state; reduce cache dynamically to avoid allocation failure. System RAM illustrative budget (GiB): weights 22, working memory 6, OS/services 8, reserve 28. Avoid swap during benchmark runs; do not disable system swap automatically.

Expert size estimate: 3 * 2048 * 512 = 3,145,728 parameters; at 4.5 effective bits/parameter ~1.6875 MiB per expert. 5 GiB combined cache holds ~3034 experts, ~76 per layer or ~30% of the 10,240 expert slots, ignoring metadata/alignment/mixed precision. Uniform routing yields ~30% cache hit rate; higher requires measurable locality. Actual Q4_K_M sizes vary. Count bytes, not just expert IDs.

## 7. Performance hypothesis and targets

Routed reads per generated token: 40 * 8 * 1.6875 MiB = 540 MiB (~566 MB). Other active weights and state operations add traffic. Prior discussion used an illustrative 1100 MB non-routed read estimate; replace with actual tensor accounting. Do not interpret it as verified architecture traffic.

Illustrative model (decimal MB, GB/s, ms):

```
T_cpu = 566 * (1 - hit) / B_cpu
T_gpu_experts = 566 * hit / B_gpu
T_other_gpu = 1100 / B_gpu
T_decode = max(T_cpu, T_gpu_experts) + T_other_gpu + overhead_ms
estimated_tps = 1000 / T_decode * net_MTP_factor
```

Default prior simulator assumptions: hit=.55, B_cpu=22 GB/s, B_gpu=110 GB/s, overhead=40 ms, MTP factor=1. User-explored settings: hit=.55, B_cpu=44 GB/s, B_gpu=160 GB/s, overhead=40 ms, MTP factor=1.4. Both are scenarios, not measurements. This optimistic aggregate model neglects per-layer synchronization, cache upload cost, thermal and contention effects. Replace with sum of per-layer critical paths and measured verification cost. Do not optimize solely for cache hit rate.

Development targets (not measured or guaranteed): baseline first; 8–10 t/s minimum useful initial target, 10–15 t/s optimized hybrid, 15–20 t/s with MTP, 25+ stretch. Sustained 15 t/s Q4 at 32K context is an ambitious success target. Compare same-model baseline; earlier 5.984 t/s is for a different model. If data contradict targets, revise targets, not data.

## 8. Phase 0: hardware characterization

Create a read-only inventory script and save timestamped outputs. Suggested discovery commands (check availability):

```bash
uname -a
cat /etc/os-release
lscpu
free -h
lspci -nnk
lspci -tv
vulkaninfo --summary
lsblk -o NAME,SIZE,TYPE,MODEL
ls /sys/class/drm/
```

Inspect PCIe current/max link speed and width, Mesa version, Vulkan physical-device limits/features/extensions, VRAM heaps, memory types and queue families. Inspect actual clocks/temperatures via available hwmon/sysfs interfaces. Avoid requiring root for normal tests. Discover CPU affinity, memory channel/speed if accessible, graphics/display usage, existing model and llama.cpp commit.

Microbenchmark plan:

| Benchmark | Measurement |
|---|---|
| STREAM-like CPU memory | Read/copy/triad bandwidth; working sets exceed LLC |
| CPU quantized matvec | Expert-sized gate/up/down; quant and thread sweep |
| GPU VRAM streaming | Read/copy effective bandwidth for each card |
| GPU quantized matvec | Same shapes/weights as CPU, reference accuracy |
| Host-to-GPU / GPU-to-host | Latency and bandwidth over transfer sizes, pinned/staged if supported |
| GPU-to-GPU | Actual topology, direct vs host-staged transfer |
| Empty/minimal Vulkan dispatch | Submit, barrier, fence and timestamp overhead |
| Concurrent CPU/GPU | Bandwidth and latency under simultaneous loads |
| Sustained thermal | Throughput, temperature, clocks, errors over time |

Use warmups, repetitions, median and dispersion; save raw observations and environment metadata. No claim of measured performance until tests run on host. Start small and stop on instability or thermal safety concerns.

## 9. Phase 1: reproducible upstream baseline

Pin an upstream llama.cpp commit after confirming Qwen model support, Tahiti Vulkan stability and relevant fixes. Build separately. Illustrative commands (inspect actual CMake options/CLI help first):

```bash
cmake -S upstream/llama.cpp -B build/baseline -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/baseline -j 8
build/baseline/bin/llama-server --help
build/baseline/bin/llama-bench --help
```

Historical environment and proposed initial server invocation:

```bash
export RADV_DEBUG=syncshaders,novm
export RADV_PERFTEST=aco,gpl
export GGML_VK_VISIBLE_DEVICES=0,1
./build/baseline/bin/llama-server \
  -m /models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
  -ngl 99 --cpu-moe --split-mode layer --tensor-split 1,1 \
  --fit off --flash-attn off --threads 12 --ctx-size 16384 \
  --parallel 1 --jinja --host 127.0.0.1 --port 8080
```

Placeholder model path and port: discover existing file and choose unused port. Do not blindly apply old RADV flags or unsupported CLI syntax. Start with known stable settings, test alternatives one at a time, record exact command. CPU-MoE baseline, CPU-only control, each GPU individually and dual GPU. Verify actual placement, context/state size, model hash and memory usage. Use llama-bench where supported plus server API tests with fixed prompt/generation lengths. Measure prefill and decode separately. Check upstream MoE cache documentation and tuning script if present, then MTP baseline. Establish numerical/token correctness relative to upstream CPU or another validated backend before optimization.

## 10. Phase 2: routing instrumentation and simulator

Instrument token/layer routing and timing in a bounded, optional trace mode. Avoid intrusive synchronization solely for timing; measure instrumentation overhead by toggling tracing. Use Vulkan timestamps where supported; CPU monotonic timestamps otherwise. Proposed JSONL/CSV schema:

```
run_id,model_hash,commit,token_idx,layer_idx,expert_id,router_weight,
phase,device,cache_hit,cache_action,bytes_read,bytes_uploaded,
cpu_us,gpu_us,transfer_us,wait_us,merge_us,reuse_distance
```

Add run-level config, MTP depth, proposal/acceptance stats, context, temperature, seed, warm/cold status. No prompt text in traces by default. Implement Python replay simulator comparing static/LRU/LFU/decaying LFU/coactivation/cost-aware caches; support per-device/per-layer capacity in bytes, compulsory/capacity misses, in-flight protections, upload costs, CPU execution costs. Report hit rate, byte hit rate, predicted critical path, uploads, evictions and locality by workload. Train policies on one prompt set, evaluate on another. Validate simulator predictions against real runs before using it to select production policy.

## 11. Remaining phases and gates

| Phase | Work | Exit gate |
|---|---|---|
| 0 | Hardware characterization | Inventory and reproducible microbenchmarks |
| 1 | Pinned baseline | Stable Qwen3.6 run, verified placement, raw metrics |
| 2 | Routing instrumentation | Valid traces and replay simulator |
| 3 | Adaptive expert cache | Demonstrated throughput gain vs baseline, within cap |
| 4 | Concurrent CPU/GPU scheduler | Measured critical-path reduction and correctness |
| 5 | Tahiti Vulkan kernels | Microbench + end-to-end gain; numerical validation |
| 6 | MTP optimization | Net gain after verification/rejection, rollback tests |
| 7 | CPU kernel specialization | Gains against upstream on actual Xeon |
| 8 | Native weight packing | Proven speed benefit, quality preserved or quantified |
| 9 | Standalone runtime | Only if profiling proves generic scheduler is limiting |

Phases may reorder based on evidence; upstream MTP/cache should be evaluated early in baseline. Initial effort allocation (planning estimate): cache/scheduling 35%, Vulkan 25%, MTP 20%, CPU kernels 10%, weight format 10%.

## 12. Benchmarking and acceptance criteria

Screen variables sequentially or via efficient DOE, not a massive full factorial. Baseline quant Q4_K_M; Q4_0, Q5_K_M for later comparisons. Context 4K,16K,32K,64K; distinguish allocated context from actual occupied prompt length. Threads 4,8,12,16 subject to actual CPU. Single/dual/adaptive GPUs; disabled/static/dynamic cache; MTP depth 0–4. Workloads: coding, reasoning, statistical analysis (Paul-AI-style), generic chat; reuse existing B1–B6 suite if accessible and appropriate. Fixed prompt set, model hash, seed, sampling controls, output token count, context occupancy, warm/cold conditions. Greedy decoding for deterministic correctness tests; stochastic quality tests separately.

Record: decode t/s, prefill t/s, TTFT, total wall time, inter-token latency median/p95, peak VRAM per card, peak RSS, swap activity, cache hits and byte hits, MTP acceptance, temperature/clock, crash/hang/corruption, quality scores. Suggested initial protocol: at least 3 warmup runs where feasible and 5 measured repetitions per candidate; report median and spread, increase replication if noisy. Sustained test at least 30 minutes with safety monitoring after short tests pass. No artificial throughput from counting rejected draft tokens. Compare at equal generated/accepted token counts and identical workload.

Required gates before merging an optimization: no unexplained correctness regression; no recurrent-state/rollback bug; within 5.25 GiB per GPU under tested workload; no OOM, device loss, or unexpected swapping; reproducible end-to-end improvement beyond observed noise; documented tradeoffs. Suggested initial practical threshold +5% median throughput for isolated changes unless justified by stability or memory benefit. Establish reference tolerances from repeatability and backend precision, do not demand arbitrary bitwise equivalence across GPU/CPU. Compare logits/perplexity, deterministic completions, routing and model-specific tests as appropriate. Quantization changes need separate quality validation. Maintain rollback and baseline build.

## 13. Repository structure

```text
Tahiti-LLM/
  AGENTS.md                 # copy relevant instructions from this handover
  README.md
  upstream/llama.cpp/        # pinned submodule or isolated checkout
  patches/{vulkan,scheduler,cpu}/
  kernels/{tahiti,ivybridge}/
  runtime/{expert_cache,scheduler,memory,speculative}/
  benchmarks/{hardware,inference,quality}/
  profiler/{routing,timing}/
  simulator/{cache_replay.py,scheduler_model.py}
  scripts/{inventory.sh,build.sh,benchmark.sh,autotune.py}
  configs/macpro_d700.yaml
  docs/{ARCHITECTURE.md,ROADMAP.md,BENCHMARKS.md,DECISIONS.md}
  results/                  # timestamped raw data, logs, summaries
  tests/
```

Use Git commits per experiment, record upstream revision, compiler flags, model SHA256, OS/driver and config. Avoid committing GGUF, credentials, huge traces or private prompts. Use machine-readable results plus a concise markdown report. Pin Python dependencies as required. Keep paths configurable. Preserve OpenAI-compatible API, streaming, chat templates and cancellation for Paul-AI/Open WebUI/Cline; localhost default, secure remote access via existing user-approved configuration.

## 14. Starting references (verify live before implementation)

The planning discussion identified these leads; they are not a guarantee of current availability or compatibility. Verify exact URLs, upstream revisions and licenses. Prefer official source/config over secondary summaries.

- https://github.com/ggml-org/llama.cpp
- https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json
- https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF
- https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- https://github.com/ggml-org/llama.cpp/pull/30468 — reported dual Tahiti regression fix; verify.
- https://github.com/ggml-org/llama.cpp/pull/22673 — MTP implementation lead; verify.
- https://arxiv.org/abs/2504.05897 — HybriMoE research lead; verify paper and applicability.
- https://huggingface.co/blog/moe-expert-streaming — Strata/expert streaming lead.
- https://github.com/Sachin0496/colibri_for_qwen3.6_35B_A3B — model-specific runtime lead.
- https://github.com/pin24/llama.cpp_MoE_cache — cache implementation lead.

## 15. First coding-agent session: executable task list

- [ ] Inspect host and existing inference setup without changing it.
- [ ] Create isolated repo/scaffold, inventory script and initial config; initialize Git if appropriate.
- [ ] Resolve exact model metadata, GGUF location/hash and MTP availability; ask before large downloads.
- [ ] Inspect upstream Vulkan/MoE/MTP code and identify candidate baseline revision; document sources.
- [ ] Establish compiler/driver availability; propose required dependencies if missing.
- [ ] Build pinned baseline separately; preserve working services.
- [ ] Run small CPU/GPU smoke and correctness tests, then controlled benchmark matrix.
- [ ] Produce first report with observed bottleneck, measured memory budget and next experiment.
- [ ] Implement routing trace instrumentation only after baseline is reliable.
- [ ] Update DECISIONS.md and roadmap as measurements invalidate assumptions.

**First prompt for a VS Code agent:**

> Read TAHITI_LLM_HANDOVER.md in full and use it as the project specification. Start only with Phase 0 and Phase 1. Inspect the host, existing models and llama.cpp installation; scaffold a separate Tahiti-LLM repo and create reproducible hardware inventory and benchmark scripts. Preserve existing services and builds. Verify current upstream Qwen3.6 support, MoE cache, Vulkan Tahiti fixes and MTP before selecting a commit. Record real results; do not fabricate data or begin custom kernel development before we establish a baseline. Present the initial findings and recommend the next measured experiment.

## 16. Known uncertainties / explicit planning decisions

No new benchmark, implementation, live upstream verification, hardware inspection or model download was performed when creating this handover. The exact Xeon SKU, PCIe topology, bandwidth, driver versions, model tensor sizes, upstream cache/MTP compatibility and optimal context are unresolved. All memory budgets, performance targets and simulator inputs are provisional. The plan prioritizes text-only single-user decode, Q4 quality, 16K–32K context and a llama.cpp-derived runtime; these were design choices, not hard user requirements. A standalone engine remains an option if warranted. Do not treat the two GPUs as a single unified memory device or assume nominal bandwidth is achievable. Optimize measured end-to-end performance without changing the model's intended semantics.
