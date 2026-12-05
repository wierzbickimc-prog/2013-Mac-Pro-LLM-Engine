# 2013 Mac Pro LLM Engine

## Executive summary

A 2013 Mac Pro with two 6 GiB AMD FirePro D700 GPUs can run Qwen3.6-35B-A3B Q4_K_M at useful speeds. On the short synthetic tests, decode rose from **5.9 tokens/s on CPU** to **17.41 tokens/s in LLM mode without MTP**. The best tested MTP configuration reached **21.46 tokens/s** with 11 resident expert banks, target microbatch 512, and draft depth 2. On a separate 1,536-token prefill test, the adopted changes raised throughput from **63.0 to 180.4 tokens/s**.

Choose the configuration by workload. A nearly full 16K prompt finished fastest with **13 banks, microbatch 1024, and MTP off**. At 32K, even nine banks left the display GPU near its 6 GiB limit once the prompt filled the context. Keep the current Qwen3.5-9B production configuration until MTP is validated on representative service requests. In LLM mode, its depth-2 configuration finished the short synthetic request sooner and the long one later.

| Workload | Best measured choice or current recommendation | Result |
|---|---|---|
| 35B, short input with substantial output | LLM mode, 11 banks (5/6), target microbatch 512, MTP depth 2 | 21.46 decode tokens/s and 15.65 s total for 512 input and 256 output tokens. Zero sampled VRAM evictions. |
| 35B, nearly full 16K context | LLM mode, 13 banks (6/7), microbatch 1024, MTP off | 14.17 decode tokens/s and 123.74 s total for 15,000 input and 256 output tokens. |
| 35B, 32K context | Defer deployment at this length | A 31,000-token prompt took 441 s to first token at nine banks. The display GPU peaked at 5.97 GiB. |
| 9B, production | Keep the current Qwen3.5-9B configuration | Depth 2 saved 2.24 s on the 512-token headless fixture and added 27.80 s on the 15,000-token fixture. |

These results describe specific tests on the November 30–December 1, 2026 build and hardware. The short and long headless tests used one synthetic fixture per condition. The production 9B binary and model file differ from the benchmark's embedded-MTP setup.

## What the experiments found

| Experiment | Hypothesis | Finding |
|---|---|---|
| GPU placement and loading | GPUs accelerate the dense graph. RAM loading and resident experts reduce weight-access overhead. | In the first 512-token screen, dual-GPU RAM loading raised prefill from 23.3 to 51.7 tokens/s. Fifteen resident banks reached 64.7 prefill and 13.7 decode tokens/s. |
| Pinned transfers and huge pages | Pinned uploads improve bandwidth. Huge pages may reduce CPU-side translation overhead. | Batched pinned uploads on logical Vulkan0 reached 8.41–9.12 GB/s in the transfer probe. Switching to pageable host buffers cut prefill by about 40%, and huge pages produced no decode gain. |
| Clocks, interrupts, and threads | CPU interrupt load and affinity can bottleneck a mixed CPU/GPU graph. | Masking ACPI GPE 16 and setting high GPU DPM raised the eight-thread baseline from 12.19 to 14.54 tokens/s. Eight pinned physical cores later won all three LLM-mode thread rounds. |
| Dense and CPU-expert quantization | Smaller weights may free VRAM or reduce host bandwidth demand. | Dense Q6_K and Q5_K, even with two extra banks, failed to recover baseline decode. Requantizing CPU experts to Q3_K also slowed decode and reduced logit agreement. |
| Target microbatch | Larger microbatches amortize uploads of CPU expert weights. | At 1,536 input tokens, microbatch 128 to 1024 lifted prefill from 63.7 to 179.8 tokens/s and reduced first-token time from 24.1 to 8.5 s. Larger buffers used more VRAM. |
| Vulkan shaders | Faster expert selection and simpler elementwise kernels reduce dependent GPU work. | TOPK_MOE subgroup reductions raised decode from 14.52 to 15.32 tokens/s and passed 694 backend cases. The elementwise patch raised short-input decode from 15.39 to 15.68. Matvec row tuning was slower end to end. |
| Handoffs and individual hot experts | Earlier copies can save waits. Per-request expert placement could move more routed work to GPU. | Eager copies improved decode about 1.6%. The routing study estimated roughly 0–8% upside from per-request hot sets, depending on overlap, with an added upload cost. Whole-layer banks remain the measured choice. |
| LLM mode and context capacity | Stopping the desktop frees display-GPU VRAM. The usable bank count depends on how much context is filled. | LLM mode freed about 0.4–1.1 GiB on the display GPU. Thirteen banks held up on the near-16K no-MTP run, and the 31,000-token tests showed why the short 32K allocation tests overstated headroom. |

## MTP and VRAM

Multi-token prediction (MTP) drafts tokens for the target model to verify. Short prompts can benefit when cheaper verification saves enough generation time. Longer prompts can raise both prefill cost and memory demand.

| Model | Input tokens | Total with MTP off | Total at depth 2 |
|---|---:|---:|---:|
| 9B | 512 | 16.67 s | 14.43 s |
| 9B | 15,000 | 85.23 s | 113.03 s |
| 35B | 512 | 18.04 s | 16.63 s |
| 35B | 15,000 | 123.74 s | 221.35 s |

The table uses paired LLM-mode runs with 256 generated tokens. The 35B arms above used 13 banks and target microbatch 1024. In the follow-up, AMDGPU recorded about **940 MiB of additional GPU-resident data moving to GPU-accessible host memory** after the long prompt passed 10,240 tokens. The same pattern occurred at draft depths 1 and 2. Reducing the target microbatch to 512 avoided the mid-prompt jump. Dropping one bank from each GPU eliminated the sampled evictions.

With 11 banks and microbatch 512, depth 1 accepted more drafts, and depth 2 decoded faster on both prompts. The short run finished in **16.92 s at depth 1** and **15.65 s at depth 2**. The long run finished in **163.30 s** and **157.64 s**, respectively. Within each matched depth pair, generated tokens were identical. The earlier desktop-on 35B retrieval test reached about 17.3 decode tokens/s at depth 2 versus 15.3 with MTP off, with roughly 8% slower prefill.

## Qwen4-35B-A3B in production

Qwen4-35B-A3B replaced the Qwen3.5-9B service on December 4, 2026. It runs on b12977 with `patches/0007-qwen4-b12977-tahiti-dev.patch`.

- **Expert banks:** the bank profile depends on the mode. LLM mode puts 6 banks on the display card. Desktop mode puts 3 there, so desktop apps cannot push the model into GTT.
- **Context:** 20K, with flash attention on.
- **MTP:** off.

On a 15.7K-token prompt, the switch to flash attention at 20K doubled prefill to 131 tok/s and raised decode from 7.2 to 12.1 tok/s. Short prompts run at 154 tok/s prefill and 12.3 tok/s decode. See `deploy/qwen4/README.md` and the Qwen4 section of `benchmarks/RESULTS.md`.

## Reproduce and inspect

- [Full experiments, hypotheses, timings, and quality checks](benchmarks/RESULTS.md)
- [Build and benchmark instructions](benchmarks/README.md)
- [Initial Tahiti handover and investigation plan](TAHITI_LLM_HANDOVER.md)
- [Host LLM-mode utilities](tools/llm-mode)

The benchmark harness builds a pinned llama.cpp revision and uses an isolated server for timing. Prompts, generated token counts, context allocations, and placement vary by experiment. Use matched rows when drawing conclusions. The paired LLM-mode tests isolate MTP within headless mode, and the separate desktop-on results provide workload context.

Open questions include making a nearly full 32K context practical, validating MTP on representative 9B requests, and checking long sampled generations and logit-level equivalence.
