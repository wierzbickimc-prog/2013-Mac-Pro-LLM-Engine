# Mac Pro D700 engine results

November 30, 2026. Same-model tests used the verified Qwen3.6-35B-A3B
Q4_K_M GGUF, llama.cpp `3e23348`, Mesa RADV 25.2.8, one sequence,
eight CPU threads, and a 4,096-token allocation. Each request generated
32 tokens with greedy sampling and KV prefix reuse disabled. Timings
begin after the model is loaded. Speculation was disabled.

## 512-token screening

| Configuration | Prefill tok/s | Decode tok/s | First token | Peak VRAM by PCI device |
|---|---:|---:|---:|---:|
| CPU only, mmap | 19.4 | 5.9 | 26.4 s | 0.01 / 0.58 GiB |
| Two D700s, CPU experts, mmap | 23.3 | 10.3 | 22.0 s | 1.16 / 1.91 GiB |
| Two D700s, CPU experts, RAM load | 51.7 | 9.9 | 9.9 s | 1.19 / 1.90 GiB |
| One D700, CPU experts, RAM load | 54.8 | 10.9 | 9.3 s | 2.46 / 0.58 GiB |
| Two D700s, 4 GiB dynamic expert cache, RAM load | 56.9 | 11.9 | 9.0 s | 3.19 / 3.90 GiB |
| Two D700s, eight resident expert banks, RAM load | 58.5 | 11.9 | 8.7 s | 2.88 / 3.59 GiB |
| Two D700s, 15 resident expert banks, RAM load | 64.7 | 13.7 | 7.9 s | 4.56 / 4.86 GiB |

The 15-bank row is the median of two measurements. Other rows in this
table are individual screening runs. Device order in the VRAM column
is `0000:02:00.0`, then `0000:06:00.0`. It includes the display.

## 1,536-token confirmation

| Configuration | Prefill tok/s | Decode tok/s | First token | Trials |
|---|---:|---:|---:|---:|
| Two D700s, CPU experts, mmap | 23.6 | 10.6 | 65.2 s | 1 |
| One D700, CPU experts, RAM load | 53.8 | 10.8 | 28.6 s | 2 |
| Two D700s, 15 resident expert banks, RAM load | 63.0 | 13.6 | 24.4 s | 2 |

The main prefill gain came from `--load-mode none`, which loads into
allocated RAM. The 15-bank configuration uses a 128-token microbatch
and puts eight entire routed-expert banks on the first D700 and seven
on the second. All other routed expert banks remain in host memory.
The placement uses the original quantized weights and router. The
one-D700 configuration matched all 32 greedy tokens of the first trial
at both prompt lengths against the two-D700 mmap baseline. The 15-bank
configuration first differed at token 8 on the short prompt and token 4
on the long prompt. A raw log-probability check reproduced the first
seven tokens on the short prompt. At token 8, the mmap baseline's two
leading candidates were separated by 0.046 log-probability units and
the 15-bank configuration chose the baseline's runner-up. This
spot check covers one position and one prompt.

The 64-token microbatch reduced prefill on this model from 23.3 to
15.0 tok/s with mmap and from 51.7 to 32.5 tok/s with the RAM load.
A 32-token microbatch with the 4 GiB cache reached 12.4 tok/s decode
but took 34.6 seconds to reach the first token on the short prompt.
Twelve CPU threads gave 64.7 tok/s prefill and 13.0 tok/s decode with
15 resident banks at 512 tokens, so the eight-thread case remains faster
for decode.

## 32,768-token allocation

The following runs processed 4,096 input tokens and generated 64 tokens.

| Resident expert banks | Prefill tok/s | Decode tok/s | Peak VRAM by PCI device |
|---|---:|---:|---:|
| 15 | 60.7 | 13.0 | 4.97 / 5.39 GiB |
| 14 | 59.9 | 13.2 | 4.97 / 5.04 GiB |

Dropping one bank from the display GPU brought both devices under the
5.25 GiB target. Each row is one run. The measured prompt used 4,096
tokens of the allocated context.

## Vulkan upload asymmetry

At 1.6875 MiB per copy, the pinned host allocation reached median
6.45–7.38 GB/s to logical Vulkan0 and 2.73–3.19 GB/s to Vulkan1
across the two device orders. Grouping up to eight pinned copies per
synchronization raised Vulkan0 to 8.41–9.12 GB/s. Both cards delivered
about 2.7–2.9 GB/s with individual pageable uploads. The fast path
followed logical Vulkan0 when the physical cards were swapped.

The current Vulkan backend allocates its pinned host buffer on device
zero on this setup. Explicitly copying pageable weights into a staging
slab before each timed upload yielded 2.69–2.70 GB/s at 1.6875 MiB per
copy even with groups of eight. That is close to the pageable path on
this host. The first patch candidate is direct pinned host backing on
each expert bank's owning GPU, so prefill can submit batched DMA without
copying the source bank into a staging slab on each use. The engine
benefit still needs a same-model end-to-end check.

## Reproduce

```bash
LOAD_MODE=none REPETITIONS=2 DECODE=32 WARMUP_DECODE=16 \
  bash benchmarks/tahiti-pilot.sh static15 results/static15-reproduction

LOAD_MODE=none CONTEXT=32768 PROMPTS=4096 REPETITIONS=1 DECODE=64 WARMUP_DECODE=16 \
  bash benchmarks/tahiti-pilot.sh static14 results/static14-context32k
```

Raw data and exact commands are under `results/` in the dated
`qwen35-placement`, `qwen35-tuning`, `qwen35-combined`,
`qwen35-confirmation`, `qwen35-extended`, `qwen35-final`, and
`vulkan-upload-batched` directories.
See [benchmarks setup](README.md) for the pinned build and model hash.

## Phase 0 microbenchmarks (step 1)

Raw data: `results/20261130_105629-phase0-micro`. Tools:
`benchmarks/mem-bw.c` and `benchmarks/matvec-probe.cpp`. The 9B service
was idle but resident during these runs; all runs pinned off CPU 0.

| Probe | Vulkan0 (PCI order 1,0) | Vulkan1 | CPU 8 thr | CPU 14 thr |
|---|---:|---:|---:|---:|
| Round trip: 8 KiB up, 1 op, 8 KiB down | 290 µs | 300 µs | 1.4 µs | 2.9 µs |
| Chained tiny op (slope, 1→100 ops) | ~20 µs | ~21 µs | 0.4 µs | 0.4 µs |
| Independent tiny op | ~14 µs | ~7 µs | — | — |
| Q8_0 2048x8192 matvec x30 (535 MB) | 183 GB/s | 154 GB/s | 21.7 GB/s | 44.5 GB/s |

Host memory (4 x 16 GB DDR3 RDIMM, four channels): 44–49 GB/s read with
four or more threads, 11.9 GB/s single thread.

Findings:

- GPU weight streaming is near the 264 GB/s rating once dispatch cost is
  removed (~230 GB/s). The cost per dependent GPU op is ~15–20 µs, and
  GGML_VK_PERF_LOGGER timestamps put ~15 µs of that on the GPU itself.
  A decode step with thousands of nodes would spend tens of ms here.
- The core clock sat at 450 MHz for most of a dispatch-bound probe and
  reached 850 MHz only part of the time (`hwmon freq1_input`). DPM is
  `auto`/`balanced`; forcing `high` needs root.
- CPU 0 carries an ACPI GPE 16 storm (21 runnable `kacpi_notify`
  kworkers; ~9 GPE/s since boot). A thread pinned to CPU 0 got ~1.5% CPU.
- CPU Q8_0 matvec doubles from 8 to 14 threads and reaches memory
  bandwidth, so the earlier 12-thread result needs a retest pinned off
  CPU 0.
- The production 9B service runs with `RADV_DEBUG=syncshaders`, which
  serializes every dispatch.
- The Q4_K expert probe at 4 layers fits in L3 on the CPU; ignore its CPU
  rows.
- MTP sidecars `mtp-Qwen3.6-35B-A3B-{Q4_0,Q8_0}.gguf` from
  ggml-org/Qwen3.6-35B-A3B-GGUF are downloaded and SHA-256 verified.

## Step 1: end-to-end decode profile (static15, before root fixes)

Raw data: `results/20261130_115252-step1-before`. 512-token prompt,
128 decoded tokens, three repetitions, 9B service stopped.

| Threads and placement | Prefill tok/s | Decode tok/s (median, range) |
|---|---:|---:|
| 8, unpinned | 64.1 | 12.19 (12.06–12.43) |
| 8, `--cpu-mask 0xFFFE --cpu-strict 1` | 65.0 | **13.79** (13.64–13.86) |
| 14, `--cpu-mask 0xFFFC --cpu-strict 1` | 64.8 | 12.51 (11.83–12.57) |

Keeping threads off CPU 0 (ACPI storm) gives +13% decode. More threads
lose in real decode even though the isolated matvec doubled.

`GGML_VK_PERF_LOGGER` (patched build, `patches/0001`; upstream asserts on
a pending compute context in hybrid splits) over 15 decode tokens:
~1,500 GPU dispatches and ~25 GPU splits per token, ~40 ms of GPU time
per token with timestamps inserted (decode slows to 133 ms/token while
logging). Streaming the 2.1 GB of dense weights accounts for ~9 ms.

| Op | ms/token | count/token | µs each |
|---|---:|---:|---:|
| TOPK_MOE (softmax + top-8 of 256) | 4.69 | 37.5 | 125 |
| Q8_0 matvec 2048→8192 (DeltaNet qkv) | 4.23 | 37.5 | 113 |
| ADD | 4.19 | 367 | 11.4 |
| Output head Q8_0 2048→248320 | 2.88 | 1 | 2,875 |
| Q8_0 matvec 2048→512 (shared expert) | 2.45 | 94 | 26 |

TOPK_MOE at 125 µs per layer is a kernel target; the many 10–25 µs tiny
ops point to dispatch cost and fusion. Full table: `summary.txt`.

## Step 1: after root fixes (GPU DPM `high`, ACPI GPE 16 masked)

Raw data: `results/20261130_130840-step1-after`. Same protocol as above.

| Threads and placement | Before decode | After decode (range) |
|---|---:|---:|
| 8, unpinned | 12.19 | **14.54** (14.18–14.58) |
| 8, off CPU 0 | 13.79 | 14.13 (13.77–14.31) |
| 14, CPUs 2–15 | 12.51 | 12.84 |

Prefill 65.3 tok/s in all three. Masking GPE 16 frees CPU 0 and is the
main gain; the 8-thread unpinned setup is now best. Forcing DPM `high`
did not change per-op GPU cost (chained tiny op still ~19 µs, TOPK_MOE
still 124 µs) but raised the second card's Q8_0 matvec from 154 to
172 GB/s. GPU temperature reached 69 °C. Both settings reset on reboot:

    echo high | sudo tee /sys/class/drm/card{1,2}/device/power_dpm_force_performance_level
    echo disable | sudo tee /sys/firmware/acpi/interrupts/gpe16

Conclusion: GPU dispatch overhead is intrinsic to RADV on SI, not
clock-driven. Fewer dispatches (fusion) and a faster TOPK_MOE kernel
are the GPU-side levers; they move to step 5.

## Step 2: re-quantize the non-expert weights (rejected)

Raw data: `results/20261130_133129-step2-dense-requant`. Variants made by
`benchmarks/requant-dense.sh` from the original Q4_K_M with
`configs/dense-{q6_k,q5_k}.tensor-types`; `benchmarks/verify-requant.py`
confirmed the 17.23 GiB of unchanged tensors (all experts, embeddings,
router, DeltaNet alpha/beta) are byte-identical. Non-expert bytes went
from 1,939 MiB to 1,497 MiB (Q6_K) and 1,319 MiB (Q5_K); the output head
is Q6_K in both. Speed: 512-token prompt, 128 tokens, 3 repetitions, 8
unpinned threads, root fixes active. Quality: `benchmarks/kld.sh`,
wikitext-2 test, 32 chunks of 512, static15 placement, original model
logits as reference.

| Model | Banks | Decode tok/s | Prefill tok/s | Peak VRAM GiB | Mean KLD | Same top |
|---|---:|---:|---:|---:|---:|---:|
| Original (dense Q8_0) | 15 | **14.46** | 62.8 | 4.56 / 5.28 | ref (PPL 5.50) | ref |
| Dense Q6_K | 15 | 14.23 | 61.1 | 4.39 / 5.02 | 0.0085 | 96.0% |
| Dense Q5_K | 15 | 13.84 | 62.8 | 4.30 / 4.94 | 0.0162 | 94.3% |
| Dense Q6_K | 17 | 14.31 | 63.6 | 4.82 / 5.44 | — | — |
| Dense Q5_K | 17 | 14.13 | 65.3 | 4.72 / 5.36 | — | — |

Peak VRAM is by PCI device `02:00.0` / `06:00.0`; `06:00.0` drives the
display and starts at ~1.0 GiB, so its 15-bank peak exceeds the
5.25 GiB cap from the handover. Bank 17 adds layer 19 (first card) and
39 (second card).

Smaller dense weights decode slower: Q5_K/Q6_K unpacking costs more than
the bandwidth saved on Tahiti, which has no integer dot product. Extra
banks did not recover it. Keep the Q8_0 non-expert weights.

The CPU-expert "noise floor" KLD run measured exactly zero: during
batched prompt evaluation the CPU experts are uploaded and run on the
GPU in both placements, so it compares identical arithmetic. A real
CPU-vs-GPU expert noise floor needs decode-mode logits.

## Step 7 (run early on request): native MTP

Raw data: `results/20261130_141730-step7-mtp`; script
`benchmarks/batch-step7-mtp.sh`. Main model: original Q4_K_M. Draft:
`mtp-Qwen3.6-35B-A3B-Q4_0.gguf` from ggml-org/Qwen3.6-35B-A3B-GGUF
(SHA-256 `44464ffa...c9f1`), `--spec-type draft-mtp -md <sidecar>`.
Same protocol as step 2: 512-token prompts, 128 greedy tokens, three
repetitions, 8 unpinned threads, root fixes active, baseline build
`3e23348`. "13 banks" drops layers 2 and 18 from the first card to make
room for the draft layer there (`-devd Vulkan0 -ngld all`).

| Case | Banks | Draft depth | Decode tok/s (median, range) | Accepted drafts | Peak VRAM GiB |
|---|---:|---:|---:|---:|---:|
| No MTP | 15 | — | 14.62 (14.54–14.71) | — | 4.56 / 5.31 |
| No MTP | 13 | — | 14.44 (14.12–14.68) | — | 3.72 / 5.29 |
| MTP, draft on GPU | 13 | 1 | 16.67 (16.02–17.30) | 83% | 4.48 / 5.30 |
| MTP, draft on GPU | 13 | 2 | **17.46** (17.06–20.25) | 74% | 4.49 / 5.29 |
| MTP, draft on GPU | 13 | 3 | 15.95 (15.71–19.41) | 63% | 4.49 / 5.29 |
| MTP, draft experts on CPU | 15 | 2 | 17.13 (16.66–18.29) | 74% | 5.02 / 5.30 |

MTP at depth 2 gives +19% decode over the best same-protocol baseline
(17.46 vs 14.62). Prefill drops ~4% (60–62 vs 62–64 tok/s). The upper end
of each range is the prompt with the most repetitive continuation;
acceptance is prompt-dependent. Depth 3 loses: the third draft token is
accepted too rarely to pay for the larger verification batch.

Greedy output: the two non-MTP baselines already differ from each other
(first divergence at tokens 22, 51 and 23 of the three prompts), so
placement alone flips near-ties. Every MTP run matches one of the two
baselines up to those positions, with later first divergences at tokens
35 and 82 on one prompt. Batched verification uses different kernels
from single-token decode, so this is consistent with numerical near-ties
rather than an MTP bug, but it is not proof; a logit-level check is
still open. Sampling with penalties and DeltaNet state rollback over
long generations are untested.

## Step 5 (first kernel): TOPK_MOE argmax via subgroup reductions

Patch `patches/0002-vulkan-topk-moe-reduce.patch`, opt-in with
`GGML_VK_TOPK_MOE_REDUCE=1`. The stock shader picks each of the 8
experts with 6 rounds of `subgroupShuffleXor` on three values; GCN 1.0
(GFX6) has no DPP or `ds_bpermute`, so arbitrary lane shuffles are slow.
The patch uses `subgroupMax` / `subgroupMin` reductions with the same
lowest-index tie-break. `test-backend-ops test -o TOPK_MOE` passes all
694 cases against CPU for both variants.

Raw data: `results/20261130_143633-step5-topk-moe`, same dev binary for
both arms, static15, original Q4_K_M, 512-token prompt, 128 tokens,
three repetitions, root fixes active.

| | Stock | Reduce |
|---|---:|---:|
| TOPK_MOE per layer (perf logger) | 124 µs | 36.7 µs |
| GPU time per token (perf logger) | 43.1 ms | 39.6 ms |
| Decode tok/s (median, range) | 14.52 (14.37–14.77) | **15.32** (15.06–15.39) |
| Prefill tok/s | 65.4 | 65.5 |

Greedy outputs are identical on all three prompts. An earlier run of
this batch (`...-INVALID-concurrent-download`) overlapped a model
download and is excluded.

## Qwen3.5-9B MTP test (requested; production service untouched)

Raw data: `results/20261130_145542-9b-mtp`; script
`benchmarks/batch-9b-mtp.sh`. Launch flags mirror `mfg-local-model`
(both GPUs, `--split-mode layer --tensor-split 1,1`, all layers on GPU,
16,000 context, flash attention off) but use this project's build
`3e23348` and a separate model copy. 512- and 1,536-token prompts, 128
greedy tokens, three repetitions each, 8 threads, root fixes active.
The service unit, its model file and `~/llama.cpp` were not changed; the
service was restarted afterwards.

Model files:

- Production: unsloth/Qwen3.5-9B-GGUF `Qwen3.5-9B-Q4_K_M.gguf`
  (SHA-256 `03b74727...b7e8`), 427 tensors, no MTP layer.
- MTP: unsloth/Qwen3.5-9B-MTP-GGUF `Qwen3.5-9B-Q4_K_M.gguf`
  (`e8dd9481...41fe`), stored as `models/9b/Qwen3.5-9B-MTP-Q4_K_M.gguf`.
  No sidecar is published; the MTP layer is block 32 (15 tensors,
  160 MiB, `nextn_predict_layers = 1`) inside a full model.
- Compatibility: same base model (`Qwen/Qwen3.5-9B`), identical tokenizer
  (248,320 tokens, same merges), different chat template revision. It is
  a separate Unsloth imatrix quantization: 173 of 427 shared tensors
  differ in bytes and some types differ (`attn_qkv`, `attn_v`,
  `ssm_alpha/beta` F32). The clean MTP comparison is therefore the MTP
  file with MTP off vs on.

| Case | Decode tok/s 512 / 1536 | Prefill tok/s 512 / 1536 | Accepted |
|---|---:|---:|---:|
| Production file, service RADV env (`syncshaders,novm`, `aco,gpl`) | 17.11 / 16.93 | 185.6 / 226.6 | — |
| Production file | 17.80 / 17.61 | 188.1 / 229.7 | — |
| MTP file, MTP off | 18.31 / 18.07 | 186.1 / 228.1 | — |
| MTP file, `draft-mtp`, depth 1 | 19.33 / 17.20 | 172.6 / 187.7 | 88% / 83% |
| MTP file, `draft-mtp`, depth 2 | **21.11 / 19.23** | 171.5 / 187.0 | 87% / 81% |
| MTP file, `draft-mtp`, depth 3 | 20.71 / 19.17 | 173.2 / 188.0 | 77% / 74% |
| MTP file, `-md` same file, depth 2 | 15.38 / 14.13 | 147.8 / 157.9 | 87% / 81% |

`draft-mtp` uses the embedded MTP layer without `-md`; passing the file
again as `-md` loads a second copy and is slower. Decode ranges at
depth 2: 20.48–23.00 and 18.66–20.78.

Output: with MTP on, all greedy outputs at every depth match the same
file with MTP off token for token. The production and MTP files differ
from each other (first divergence at 53 on one 512-token prompt; 11, 36
and 3 on the 1,536-token prompts), as expected for different quants.

Summary: MTP depth 2 adds +15% (512) and +6% (1,536) decode over the
same file without MTP, and +23% / +14% over the service as configured,
but costs 8% / 18% prefill. Omitting the service RADV environment
improved decode by about 4% with identical output on these fixtures.
That comparison changed `RADV_DEBUG` and `RADV_PERFTEST` together, so
it does not isolate `syncshaders`.

### 9B latency review and remaining checks

Medians calculated from the same raw trials, three per prompt size.
Wall time includes the 128 generated tokens. Peak VRAM is per case across
both prompt sizes, listed in physical GPU order (display GPU second).
All four cases ran on benchmark build `3e23348`. As of Dec 1, the
serving binary reports `92e854ab8`; include that binary in the live
configuration baseline.

| Case | First token, 512 / 1,536 | Wall time, 512 / 1,536 | Peak VRAM GiB |
|---|---:|---:|---:|
| Production GGUF, service RADV environment | 2.76 / 6.78 s | 10.18 / 14.27 s | 2.61 / 4.12 |
| Production GGUF, benchmark RADV environment | 2.72 / 6.69 s | 9.87 / 13.91 s | 2.61 / 4.13 |
| MTP GGUF, MTP off | 2.75 / 6.74 s | 9.71 / 13.77 s | 2.62 / 4.13 |
| MTP GGUF, depth 2 | 2.99 / 8.21 s | 8.98 / 14.82 s | 2.62 / 4.56 |

With the same GGUF, depth 2 finished the 512-token fixture 0.73 s
sooner and the 1,536-token fixture 1.05 s later. Its first token
arrived later on both. At the observed 1,536-token prefill and decode
rates, the estimated crossover is roughly 440 generated tokens. That
estimate assumes constant rates and needs a longer-generation check.
The display GPU stayed below 4.6 GiB out of 6 GiB with embedded MTP
and the desktop active. These fixture runs do not measure the effect
of LLM mode or establish headroom for a filled 16K context. The later
[LLM mode MTP comparison](#llm-mode-with-mtp-on-9b-and-35b) adds a
matched 15,000-token fixture.

Keep the current service configuration pending representative chat
measurements. Compare the current service configuration with the MTP
GGUF at depths 0 and 2 on short structured requests and longer
retrieval-based answers. Measure time to first visible token, total time,
output correctness, draft acceptance and peak VRAM. Use the same model,
binary, request and flags for paired desktop and LLM-mode runs. Include
a longer prompt near the 16K budget if long inputs matter operationally.
An isolated RADV test would retain the other service settings while
removing only `syncshaders`.

## Step 3: huge pages for host expert weights (rejected)

With `--load-mode none`, llama.cpp stores CPU-side weights in the first
GPU device's Vulkan host (pinned) buffer, not in `malloc` memory, so
transparent huge pages cannot apply. `--no-host` moves them to plain
`ggml_aligned_malloc` memory; `patches/0003-ggml-hugepages-cpu-buffers.patch`
adds opt-in `GGML_HUGEPAGES=1`, which 2 MiB-aligns large CPU buffers and
calls `madvise(MADV_HUGEPAGE)`. `benchmarks/check-thp.sh` confirmed
10.8 GiB of 11.0 GiB server RSS in huge pages with no fallbacks.

Raw data: `results/20261130_150637-step3-hugepages`. Dev build with
`GGML_VK_TOPK_MOE_REDUCE=1`, static15, 512-token prompt, 128 tokens,
three repetitions.

| Host weight memory | Decode tok/s (range) | Prefill tok/s |
|---|---:|---:|
| Vulkan pinned host buffer (default) | 15.26 (15.25–15.46) | **65.6** |
| `--no-host`, 4 KiB pages | 15.27 (14.94–15.28) | 39.8 |
| `--no-host`, 2 MiB pages | 14.71 (14.55–14.76) | 39.3 |

Decode is not TLB-bound. Leaving the pinned buffer costs 40% prefill
because offloaded prompt batches then upload weights from pageable
memory. Keep the default. This also explains the step 0 upload
asymmetry: the pinned buffer belongs to logical Vulkan0, so only that
device gets the fast DMA path.

## Step 4: prefill microbatch (adopted: 1024)

With weights in a host buffer, `ggml_backend_sched` offloads each
prompt-batch op to the first backend that accepts it (`b = 0..`), so all
CPU-bank expert work during prefill runs on logical Vulkan0, which
re-uploads the 25 CPU-resident banks (~10.8 GB) from its own pinned
buffer every microbatch. The slow staged path to the second card is not
involved. A per-device host buffer patch would therefore not help
prefill; a larger microbatch amortizes the upload instead.

Raw data: `results/20261130_152111-step4-ubatch`. Dev build with
`GGML_VK_TOPK_MOE_REDUCE=1`, static15, 1,536-token prompt, 64 tokens,
three repetitions. ub1024 also sets `--batch-size 1024`.

| Microbatch | Prefill tok/s | First token | Decode tok/s | Peak VRAM GiB |
|---:|---:|---:|---:|---:|
| 128 | 63.7 | 24.1 s | 14.70 | 4.56 / 5.28 |
| 256 | 100.5 | 15.3 s | 15.11 | 4.57 / 5.33 |
| 512 | 149.4 | 10.3 s | 14.94 | 4.59 / 5.42 |
| **1024** | **179.8** | **8.5 s** | 15.05 | 4.73 / 5.60 |

Prefill rises 2.8x with no decode change. The cost is compute-buffer VRAM
on the display card (`06:00.0`, 5.60 GiB at ub1024). Next prefill lever:
offload each layer's expert ops to the GPU that owns the layer so both
PCIe links carry uploads.

## Checkpoint: adopted settings combined

Raw data: `results/20261130_152645-combined`; script
`benchmarks/batch-combined.sh`. Dev build, `GGML_VK_TOPK_MOE_REDUCE=1`,
`--batch-size 1024 --ubatch-size 1024`, root fixes, 8 threads, three
repetitions per prompt length, 128 greedy tokens. MTP cases use the
Q4_0 sidecar at depth 2 with `--spec-draft-n-ubatch 512`.

| Case | Decode 512 | Decode 1536 | Prefill 512 / 1536 | First token 1536 | Accepted 512 / 1536 | Peak VRAM GiB |
|---|---:|---:|---:|---:|---:|---:|
| No MTP, 15 banks | 15.29 | 15.44 | 146.8 / 180.4 | 8.5 s | — | 4.73 / 5.60 |
| MTP, draft on GPU, 13 banks | **18.35** | 15.90 | 138.5 / 169.2 | 9.1 s | 74% / 70% | 4.79 / 5.60 |
| MTP, draft experts on CPU, 15 banks | 17.93 | 14.69 | 139.1 / 169.7 | 9.1 s | 75% / 65% | 5.23 / 5.59 |

Session start for comparison: 13.6 decode and 63.0 prefill (1,536-token
prompt, 24.4 s to first token).

MTP gains depend on the workload: +20% decode on the 512-token fixtures
but only +3% on the 1,536-token fixtures, where acceptance is lower. The
step 7 result (+19%) used 512-token prompts only. MTP should be judged on
the real workload (Paul-AI and manufacturing prompts) before adoption.

## Step 5: where per-op GPU cost comes from

`benchmarks/vk-dispatch.cpp` records 1,000 tiny compute dispatches in one
command buffer and times them with GPU timestamps on Tahiti (RADV, single
graphics+compute queue family):

| Shader | No barrier | Compute barrier | ggml full barrier |
|---|---:|---:|---:|
| Own 2,048-float scale (512 threads x 1) | 0.98 µs | 3.19 µs | 3.25 µs |
| ggml `scale_f32` SPIR-V (128 threads x 4, fastdiv indexing) | 0.18 µs | **15.25 µs** | 15.24 µs |
| ggml scale, no fastdiv | — | 5.69 µs | — |
| ggml scale, 512 threads x 1 | — | 5.50 µs | — |
| ggml scale, both | — | 3.34 µs | — |

Descriptor set per dispatch and 128-byte push constants cost nothing
measurable. A compute-only barrier (`GGML_VK_LEAN_BARRIER`, in the dev
tree) did not change per-op time. The ~15 µs per dependent op is the
latency of ggml's own elementwise shaders: each thread runs 4 serial
iterations of fastdiv index math, load and store (loads cannot move
above stores because source and destination may alias). The hardware
floor for a dependent dispatch is ~3.2 µs.

CPU side, measured with `benchmarks/sampler.c` (unprivileged
`LD_PRELOAD` SIGPROF sampler) on the probe: ~6 µs per node to record and
submit; fusion pattern checks alone cost ~1.3 µs per node
(`GGML_VK_DISABLE_FUSION`).

### Elementwise shaders at 512 threads x 1 iteration

`patches/0004`: `scale`, `contig_copy` (128 x 4) and `add`, `add1`,
`sub`, `mul`, `div`, `multi_add` (256 x 2) now run 512 threads x 1
iteration; dispatch geometry is unchanged. `test-backend-ops` pass
counts for ADD, SUB, MUL, DIV, SCALE, CPY, CONT, DUP, RMS_NORM, ADD_ID,
CONCAT match the previous build exactly with no failures (one ADD_ID
case asserts on `maxComputeWorkGroupCount` in both builds).

Raw data: `results/20261130_162138-step5-elementwise`; same server
binary, previous shaders via `LD_LIBRARY_PATH`. Adopted settings
(TOPK reduce, ubatch 1024, static15), 128 tokens, three repetitions.

| | Decode 512 | Decode 1536 | ADD µs | MUL µs | GPU ms/token |
|---|---:|---:|---:|---:|---:|
| Before | 15.39 | 15.36 | 11.4 | 17.1 | 39.6 |
| After | 15.68 | 15.56 | 7.6 | 10.9 | 37.1 |

Greedy outputs now differ (first divergence at tokens 3–51): the fused
add + RMS-norm partial sums reduce across 8 subgroups instead of 4, which
changes rounding. A KLD check is pending before adoption.

## Real-workload MTP check (Paul-AI RAG prompt, contents private)

Requested via the user's MacBook session. The prompt is a Paul-AI
retrieval-based chat prompt (system + user, 1,005 tokens) kept under
`data/private/` (gitignored); replies are stored only there. Scripts:
`benchmarks/batch-real-prompt-mtp.sh` and `benchmarks/chat-bench.py`
(OpenAI chat endpoint, greedy, up to 4,096 reply tokens including
thinking, two repetitions; records timings, draft counts, peak VRAM and
reply SHA-256 only). Adopted settings: dev build, TOPK reduce, ubatch
1024, 8 threads, 16,384-token context.

Raw data: `results/20261130_164009-real-prompt-mtp` (baselines with VRAM)
and `results/20261130_*-real-prompt-mtp` from the first run (MTP arms).

| Case | Reply tokens | Decode tok/s | Prefill tok/s | Accepted | Peak VRAM GiB |
|---|---:|---:|---:|---:|---:|
| No MTP, 15 banks | 1,758 | 11.46 / 11.57 | 38 | — | 5.70 / 5.41 |
| No MTP, 13 banks | 1,450 | 15.24 / 15.29 | 188 | — | 4.86 / 5.41 |
| MTP depth 1, 13 banks | 1,629 | 16.08 / 16.03 | 171 | 89% | — |
| MTP depth 2, 13 banks | 1,391 | **17.39 / 17.29** | 173 | 79% | — |

Each case's two repetitions produced byte-identical replies. Replies
differ between cases (placement and batched verification change
near-tie greedy choices); all finished with `stop`.

Findings:

- On this real prompt MTP depth 2 gives +14% decode (17.3 vs 15.3) with
  79% acceptance, between the 512-token (+20%) and 1,536-token (+3%)
  fixture results. Prefill drops ~8%.
- **15 banks is not safe at 16K context with ubatch 1024**: the first
  card peaks at 5.70 of 6 GiB and throughput collapses (decode 11.5,
  prefill 38), consistent with the driver spilling to system memory
  without any log message. Use 13 banks for 16K contexts; the adopted
  15-bank results above hold only at 4K context.

KLD check of the elementwise patch (with TOPK reduce) against the step 2
reference logits: mean KLD ~0, maximum 5.8e-5, same top token 100%,
PPL ratio 1.0005 (`results/20261130_165549-step5-matvec/kld-*`). The
greedy divergences above are near-tie flips. **Adopted.**

### Matvec rows per workgroup (rejected)

`GGML_VK_RM_STDQ` / `GGML_VK_RM_KQ` / `GGML_VK_DMMV_LARGE_M` (dev tree)
override rows per workgroup and the large-workgroup choice. Under
`GGML_VK_PERF_LOGGER`, `RM_STDQ=1` looked 9–12 µs faster on the small
Q8_0 matvecs and `RM_KQ=2` 5% faster on the Q4_K expert matvec. End to
end (`results/20261130_165549-step5-matvec`, 13 banks, identical greedy
output) decode was 15.55 vs 15.77 (512) and 15.35 vs 15.85 (1536), and
the scheduler profile below shows no change in GPU split time. The perf
logger adds a timestamp and barrier around every op, so its per-op times
are not reliable for latency tuning; use end-to-end and scheduler
profile numbers.

### Decode timeline (scheduler profile)

`GGML_SCHED_PROFILE=N` (dev tree, `ggml-backend.cpp`) synchronizes after
every split and prints wall time per backend every N graphs. Decode speed
with profiling on: 15.76 tok/s (unprofiled 15.77), so the
synchronization does not distort it. 13 banks, adopted settings,
`results/20261130_170*-step5-sched-profile2`:

| Per decode token | Splits | Input copies | Compute + sync |
|---|---:|---:|---:|
| Vulkan0 | 16 | 1.6 ms | 19.6 ms |
| Vulkan1 | 13 | 1.5 ms | 20.4 ms |
| CPU | 28 | 3.5 ms | 14.3 ms |
| Total 61 ms | 57 | 6.6 ms | 54.3 ms |

Everything runs strictly in sequence. The GPUs take ~40 ms per token,
the CPU experts 14.3 ms (338 MB at ~24 GB/s), and moving 8 KiB
activations between devices 6.6 ms (~100–120 µs per transfer).

### Eager handoff copies (adopted, small gain)

`GGML_SCHED_EAGER_COPY` (dev tree, `ggml-backend.cpp`). Bit 1 queues the
readback of a GPU split's results for the next (CPU) split right after
the split's compute, so the CPU waits once instead of waiting for the
compute and then for a separate readback. Bit 2 waits for async host
uploads after the split computes instead of before, so upload and
compute share one wait. Both copies keep their barriers; greedy output
is bit-identical (same token IDs and reply hash for 0 / 1 / 3).

Interleaved in rotating order, 13 banks, 3 rounds x 3 repetitions
(`results/20261130_203044-step5-eager-interleaved`):

| `GGML_SCHED_EAGER_COPY` | Decode tok/s (medians per round) | Mean |
|---|---|---:|
| 0 | 15.79 / 15.68 / 15.66 | 15.71 |
| 1 | 15.64 / 15.78 / 15.87 | 15.76 |
| 3 | 15.82 / 16.01 / 16.05 | 15.96 |

+1.6%, about 1 ms per token, not the ~6 ms the profile's copy column
suggested. With eager readback the CPU copy time drops from 3.5 to
0.27 ms, but the wait moves into the GPU split: most of each handoff's
cost is the GPU-done-to-host-wakeup latency, paid once per split
whatever is queued behind it. An earlier sequential (non-interleaved)
run (`results/20261130_202226-step5-eager`) showed a misleading 14.0
for variant 0 in first position; compare handoff variants interleaved.
The remaining handoff cost is removed only by overlapping devices
(step 6) or by having fewer splits. **Adopted: `GGML_SCHED_EAGER_COPY=3`.**

## Step 6: hot-expert placement, sizing

`benchmarks/route-trace.cpp` records the 8 selected experts per layer and
token (teacher-forced over text, which matches decode routing for that
text); `benchmarks/route-stats.py` scores hot sets chosen on one trace
against another. Traces of the private RAG prompt and its reply stay in
`data/private/routes`; only aggregates are below. Budget: 3328 expert
slots = the VRAM of the 13 adopted banks (5.48 GiB, 1.69 MiB per expert).
Whole-layer banks serve exactly 32.5% of expert uses.

| Hot set chosen from -> tested on | Coverage | CPU expert uses / token (of 320) |
|---|---:|---:|
| wikitext (8K tokens) -> real RAG reply | 47-48% | 169 |
| wikitext -> public chat reply | 29-30% | 226 |
| public chat reply -> real RAG reply | 54% | 148 |
| real RAG prompt only (~1K tokens) -> its reply | 65% | 115 |
| reply itself (in-sample upper bound) | 81% | 61 |

Routing is broad (median layer uses ~114 of 256 experts effectively) and
domain-dependent: a static hot set learned on other text serves 30-48%,
about what whole-layer banks serve now. A hot set chosen from the
request's own prompt serves ~65%.

Time model at 66 us per CPU expert use (14.3 ms / 216): hybrid layers
everywhere add ~24 handoffs (~2.4 ms) and GPU expert ops in 27 more
layers, unless those overlap with the CPU. At 65% coverage the CPU saves
~6.6 ms, so the net is ~+5-8% with full CPU/GPU overlap and around zero
without it; a static placement (30-48%) is break-even or a loss. A
per-request hot set also needs ~5 GiB re-uploaded per request (about
1 s added to time to first token, or a background upload). The earlier
10-20% estimate does not hold.

### CPU-layer experts at Q3_K (rejected)

`benchmarks/requant-cpu-experts.sh` with `configs/cpu-exps13-*.tensor-types`:
the experts of the 27 CPU layers (13-bank placement) re-quantized from
Q4_K to Q3_K (-24% bytes), GPU-layer experts and all other tensors
unchanged. Interleaved, 3 rounds x 3 repetitions, adopted settings
(`results/20261201_084323-cpu-q3k`):

| Model | Decode tok/s (medians per round) | Mean KLD | Same top | PPL ratio |
|---|---|---:|---:|---:|
| Q4_K_M base | 14.33 / 14.65 / 14.74 | - | - | - |
| gate+up+down Q3_K | 12.94 / 12.89 / 12.80 | 0.0335 | 92.4% | 1.025 |
| gate+up Q3_K, down Q4_K | 12.32 / 12.30 / 12.88 | 0.0230 | 93.4% | 1.015 |

Q3_K is 10-15% slower despite fewer bytes: on this AVX-only (no AVX2)
CPU the Q3_K dot product costs more compute than the bandwidth it
saves, so the CPU expert path is compute-bound (~24 GB/s effective), not
bandwidth-bound. Quality also drops (requantized from Q4_K, no imatrix).
Base decode in this run (14.6) is below the 15.96 of the eager-copy run;
three ~20 GB models shared 64 GB of page cache. Next lever on the CPU
side would be the Q4_K x Q8_K AVX kernel itself.

## LLM mode: thread placement and expert banks vs context

LLM mode (`tools/llm-mode`) stops the desktop so the display GPU
(`0000:06:00.0`) gives up the desktop's VRAM and the CPU loses the
desktop's background load. All runs below used the adopted settings
(TOPK reduce, elementwise patch, `GGML_SCHED_EAGER_COPY=3`, ubatch
1024, `--load-mode none`), root fixes active, no MTP, run over SSH with
the 9B service stopped.

Headless GPU access: without a desktop login the user had no access to
`/dev/dri/renderD*` (logind grants it only to the active seat session),
so llama.cpp saw no Vulkan device and the first attempt
(`results/20261201_104955-llm-mode-threads`) failed. The 9B service also
restarted on the CPU ("no usable GPU found"). Adding the user to the
`render` and `video` groups and rebooting fixed both. This is a likely
cause of the 9B service running on the CPU on 2026-11-17.
Depending on open apps, LLM mode freed 0.4-1.1 GiB on the display GPU.

The LLM mode console now also shows CPU busy %, RAM used and the CPU
package and GPU temperatures, read from `/proc` and `/sys` on its
existing 5 s refresh.

### Thread placement (`results/20261201_111608-llm-mode-threads`)

`benchmarks/batch-llm-mode-threads.sh`: 13 banks (6/7), 512-token
prompt, 128 tokens, three rounds with the variant order rotated.

| Threads | Round 1 | Round 2 | Round 3 | Median |
|---|---:|---:|---:|---:|
| 8 unpinned | 16.59 | 17.05 | 16.98 | 16.98 |
| 8 pinned one per core (`--cpu-mask 0x5555`) | 17.32 | 17.47 | 17.41 | **17.41** |
| 12 pinned (CPUs 2-13) | 16.52 | 16.70 | 16.83 | 16.70 |

Pinned 8 won every round (+2.5%). Against 15.96 with the desktop
running on 2026-11-30, LLM mode is worth roughly +6%; that comparison
crosses days. Prefill was ~144 tok/s in all cases. In the probe sweep
the Q4_K CPU experts ran at 31-44 GB/s with nothing competing, against
10-38 GB/s with the desktop running.

### Expert banks vs context, short prompts (`results/20261201_113748-banks-context`)

`benchmarks/batch-banks-context.sh`: 512-token prompt, 64 tokens, one
run per cell, 8 threads pinned. Banks split as layers 0-19 (PCI
`02:00.0`) / 20-39 (PCI `06:00.0`, display); adding layer 18 raised
`02:00.0` and layers 38-39 raised `06:00.0`, confirming the mapping.

| Context | 13 (6/7) | 14 (7/7) | 15 (7/8) | 16 (7/9) |
|---|---:|---:|---:|---:|
| 4K | 17.65 | 17.51 | 17.68 | 17.96 |
| 8K | 17.37 | 17.45 | 17.47 | 16.94 |
| 16K | 15.90 | 16.01 | 17.16 | 17.49 |
| 32K | 17.36 | 17.30 | 15.63 | 16.72 |

A short prompt reserves the context but does not fill it, so this
table overstates what fits (below).

### Long prompts (`results/20261201_115232-banks-long`, `results/20261201_121731-banks-32k`)

`benchmarks/batch-banks-long.sh` and `benchmarks/batch-banks-32k.sh`:
15,000-token prompt at 16K and 31,000 at 32K, 128 tokens, one run each.
The 32K runs at 15 and 16 banks were stopped early and replaced by 11
and 9 banks.

| Context | Banks | Decode | Prefill | First token | Peak VRAM GiB `02` / `06` |
|---|---:|---:|---:|---:|---|
| 16K | 13 | 14.34 | 142 | 105 s | 5.55 / 5.59 |
| 16K | 15 | 9.99 | 116 | 129 s | 5.30 / 5.89 |
| 16K | 16 | 14.07 | 98 | 153 s | 5.27 / 5.99 |
| 32K | 13 | 11.41 | 48 | 645 s | 5.82 / 5.97 |
| 32K | 11 | 6.60 | 57 | 544 s | 5.66 / 5.95 |
| 32K | 9 | 11.27 | 70 | 441 s | 5.24 / 5.97 |

Use 13 banks up to 16K. At 15-16 banks the display GPU reaches
5.9-6.0 GiB once the context fills and prefill or decode drops. At 32K
the display GPU stays near 6 GiB even with 9 banks, so its context and
compute buffers, not the banks, are the limit. Untested next steps for
32K: a smaller ubatch, or a tensor split that moves layers to
`02:00.0`, which had ~0.7 GiB spare at 9 banks.

## LLM mode with MTP on 9B and 35B

Run on 2026-12-01. Raw data and launch script are under
`results/20261201_125719-llm-mode-mtp`. One greedy fixture per cell,
512 or 15,000 input tokens and 256 output tokens. MTP off and depth 2
used the same target model, fixture and target placement. All cases
ran with the desktop off and both GPUs on high DPM.

The 9B arms used the same embedded-MTP Q4_K_M GGUF with the study build,
16,000-token context, 8 threads and microbatch 128. The 35B arms used
the patched study build, 16,384-token context, 13 expert banks (6/7),
8 threads pinned one per core and microbatch 1024. The 35B MTP arm
used the Q4_0 sidecar on logical Vulkan0 with draft microbatch 512.

| Model | Input tokens | MTP | Prefill tok/s | Decode tok/s | First token (s) | Total (s) | Draft acceptance |
|---|---:|---|---:|---:|---:|---:|---:|
| 9B | 512 | Off | 182.74 | 18.40 | 2.80 | 16.67 | — |
| 9B | 512 | Depth 2 | 172.81 | 22.24 | 2.96 | 14.43 | 91.7% |
| 9B | 15,000 | Off | 219.37 | 15.14 | 68.39 | 85.23 | — |
| 9B | 15,000 | Depth 2 | 168.03 | 10.74 | 89.28 | 113.03 | 84.7% |
| 35B | 512 | Off | 143.70 | 17.62 | 3.56 | 18.04 | — |
| 35B | 512 | Depth 2 | 137.26 | 19.77 | 3.73 | 16.63 | 74.5% |
| 35B | 15,000 | Off | 141.87 | 14.17 | 105.74 | 123.74 | — |
| 35B | 15,000 | Depth 2 | 83.04 | 6.26 | 180.63 | 221.35 | 62.1% |

The table shows peak VRAM across both prompt lengths in physical GPU order.

| Model | MTP off | MTP depth 2 |
|---|---:|---:|
| 9B | 2.64 / 3.28 | 2.65 / 3.74 |
| 35B | 4.86 / 5.59 | 5.96 / 5.96 |

Depth 2 cut total time 13% on the 9B short fixture and 8% on the 35B
short fixture. The first token came later in both cases. At 15,000
input tokens, depth 2 raised total time 33% on 9B and 79% on 35B. The
35B MTP arm approached the VRAM limit on both GPUs. The 9B output tokens
matched for both prompt lengths. The 35B output first differed at tokens
8 and 22 on the short and long fixtures, respectively. These synthetic
timing runs do not evaluate answer quality or isolate the effect of
switching the desktop off.

Use MTP off for near-full 16K inputs on both models with these settings.
Depth 2 remains a candidate for short inputs with longer answers.
The desktop and the production 9B service were restored. The health
endpoint responded and the production process had both render nodes open.

## 35B MTP depth and VRAM residency

Run on 2026-12-01 in LLM mode. Raw trials, launch flags, and memory
samples are under `results/20261201_131455-35b-depth-memory`. The two
11-bank runs are in its `11-bank` and `11-bank-depth1` subdirectories.
Each condition ran once per synthetic prompt (512 and 15,000 input
tokens), with a fixed 256 greedy output tokens and 16,384 context.

The 13-bank target placement uses layers 5, 7, 10, 12, 14, 16 and
22, 24, 27, 29, 31, 34, 36 (6/7 across the GPUs). The documented
11-bank placement removes layers 16 and 36 (5/6). Both used the same
patched target build, Q4_K_M target, Q4_0 draft sidecar on Vulkan0,
pinned 8 threads, layer split 1:1, target batch 1024, and draft
microbatch 512. The target microbatch and draft depth are listed below.

| Banks | Target microbatch | Draft depth | Short decode tok/s | Short total (s) | Long first token (s) | Long decode tok/s | Long total (s) | Peak evicted VRAM (MiB, GPU 02 / 06) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 1024 | 1 | 19.25 | 16.99 | 181.87 | 5.66 | 226.93 | 1,520 / 900 |
| 13 | 1024 | 2 | 19.99 | 16.51 | 181.11 | 6.28 | 221.75 | 1,520 / 900 |
| 13 | 512 | 1 | 19.32 | 16.94 | 137.80 | 6.70 | 175.88 | 580 / 0 |
| 13 | 512 | 2 | 19.84 | 16.60 | 137.86 | 8.10 | 169.33 | 580 / 0 |
| 11 | 512 | 1 | 19.42 | 16.92 | 126.61 | 6.95 | 163.30 | 0 / 0 |
| 11 | 512 | 2 | 21.46 | 15.65 | 126.68 | 8.24 | 157.64 | 0 / 0 |

The script sampled device VRAM and GTT and the inference process's
AMDGPU `amd-evicted-vram` counter at roughly 250 ms intervals. At 13
banks and microbatch 1024, the first GPU's evicted VRAM rose from 580
to 1,520 MiB as prompt processing passed 10,240 tokens. Global GTT on
that GPU rose by about 940 MiB at the same time. The second GPU
subsequently recorded up to 900 MiB evicted. Both draft depths showed
the same pattern. At microbatch 512 the 13-bank runs held their initial
580 MiB eviction with no mid-prompt increase. The 11-bank runs
recorded zero evicted VRAM on either GPU throughout the samples.

Depth 1 had higher draft acceptance in all matched pairs. At 11 banks
its short and long acceptance was 81.4% and 86.8%, compared with
76.6% and 74.5% at depth 2. Depth 2 finished sooner on both fixtures in
all three depth comparisons. Within each matched depth pair the
generated token IDs were identical.

Among the tested MTP configurations, use 11 banks (5/6), target
microbatch 512 and depth 2. For the 15,000-token fixture, the earlier
13-bank run at microbatch 1024 with MTP off still finished sooner
(123.74 s versus 157.64 s). These single-fixture results do not
establish the best draft depth for other workloads. The desktop and
9B production service were restored and verified on both GPUs.

## Qwen4-35B-A3B on the D700s (December 4–5, 2026)

The study is still running, and its working notes are in `results/Q4-STATUS.md`. This section records the results so far and the production setup. The engine is b12977 (`1579b02`) plus `patches/0007-qwen4-b12977-tahiti-dev.patch`, which contains:

- the ported Qwen3.6 patches 0001, 0002, 0004, 0005 and 0006
- a Vulkan lightning indexer that needs no shaderFloat16 (264/264 test-backend-ops)
- `mul_mat_vec_smallk.comp`, a single-column matvec for k ≤ 512: q8_0 8192x256 dropped from 38.5 to 24.9 µs, and 774/774 MUL_MAT n=1 tests pass
- a SIGMOID → SCALE → DSV4_HC_POST fusion for the hyper-connection gate (169 fewer dispatches per token; greedy output unchanged)
- PR #33682 for QSA K/V rows, which only takes effect with flash attention

### Decode build-up (desktop on, 512-token prompt)

| Step | Decode tok/s |
|---|---:|
| stock b12977 | 7.8 |
| + no-fp16 lightning indexer | 8.5 |
| + ported 3.6 patches | ~11.3 |
| + LARGE_M=300, lazy off, sigmoid-gate fusion | ~11.7 |
| + small-k matvec, LARGE_M=600 | ~11.85 |
| b14 banks (desktop on / LLM mode) | 12.2 / 14.2 |

### MTP: kept off

Two causes made MTP slow on a real Paul AI prompt at 16K: 7.98 tok/s with MTP against 13.64 without.

1. With the draft at 16K, the display card was oversubscribed. A draft n_ubatch of 128, combined with either `--cpu-moe-draft` or a main ubatch of 512, removed the GTT spill.
2. Verifying 2 tokens took 1.64x the time of a single step: 114.0 against 69.4 ms. CPU expert time rose 2.6x (12.4 to 32.4 ms) because expert work grows with the number of distinct experts across the verified tokens.

After the fix, depth 1 reached 12.63 tok/s (85% accepted). That is 7% slower than no MTP (13.50), with 25–35% slower prefill. A faster CPU kernel for 2 rows per expert cannot go below reading the union of experts, so the possible gain is about 8–10 ms per step.

### Context size and flash attention (desktop mode, desktop bank profile)

The prompts were built from Paul AI knowledge-base text (contents private). Generation was capped at 128 tokens. Results are in `results/20261205_085333-q4-ctx-test` and `results/20261205_094210-q4-ctx-test-fa20k`.

| Setup | 4.9K prompt prefill / decode | 15.7K prompt prefill / decode / wall | 15.7K GTT spill | VRAM loaded (02 / 06) |
|---|---|---|---:|---|
| 16K, FA off, ub 1024 | 162 / 13.0 | 62 / 7.2 / 270 s | +1,024 MiB | 5,150 / 4,431 MiB |
| 32K, FA off, ub 512 | 121 / 12.8 | 85 / 10.7 / 197 s | +565 MiB | 5,265 / 4,596 MiB |
| 64K, FA on, ub 1024 | 153 / 12.4 | 131 / 11.8 / 131 s | 0 | 5,830 / 4,187 MiB |
| **20K, FA on, ub 1024 (adopted)** | **154 / 12.3** | **131 / 12.1 / 131 s** | **0** | **5,198 / 3,452 MiB** |

At 64K, a 35,284-token prompt ran at 113 tok/s prefill and 11.4 tok/s decode with no spill. That setup left only about 300 MiB free on `02:00.0`. Without flash attention, the KQ buffer (n_kv × ubatch × 16 heads × 4 B) is what spills near the end of the window. Flash attention costs about 5% on short prompts.

### Bandwidth ceiling

From the GGUF, one token reads 2.52 GiB of dense weights, mostly Q8_0 attention and output plus BF16 hyper-connection mixers. It also reads 0.53 GiB of routed experts (8 of 256 in each of 40 layers). In the desktop profile, 29 CPU layers read 0.41 GB from DDR3-1866, whose theoretical bandwidth is 59.7 GB/s, which takes 6.9 ms. The GPUs read 2.86 GB at 264 GB/s per card, which takes 10.8 ms because the layer split runs serially. The floor is therefore about 17.7 ms, or about 56 tok/s. At 13.0 tok/s, the model reaches 23% of that floor. The scheduler profile puts the CPU side at about 50% of its floor (12.4 against 6.2 ms with b14). The GPU side is at about 21% (52 against 11 ms), so most of the headroom is in GPU dispatch and small ops.

### Production

See `deploy/qwen4/`. The service uses mode-aware bank profiles, a 20K context, flash attention on and MTP off. A watcher restarts the model when LLM mode turns on or off.
