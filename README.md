# `qwen4-radeon-500-tok-sec` — 525+ tok/s (`599` Peak) `Qwen4-35B-A3B` on a Single Radeon RX 7900 XTX

Bare-metal **ROCm 7.14 (`LLVM 23`) HIP C++ & RDNA3 ISA** inference engine for **`Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` + `Q8_0`/`Q4_0` DFlash2 + PLE)** on a single consumer **AMD Radeon RX 7900 XTX (`24 GB`, `gfx1100`)** running Linux (`Pop!_OS 26.04 LTS`).

Sustains **`525.7 tok/s` average / `599.0 tok/s` peak** across all 164 official `HumanEval` problems in `DFLASH2` mode (**`92.68% pass@1`**, `152 / 164`), **`934.6 tok/s` peak (`657.9 tok/s` avg)** on `HumanEval-40` full-regen in `HYBRID` mode (`1,154.8 tok/s` on `1K` code edits), **`5,490.9 tok/s` cold raw prefill** (`6,167 tok/s` pure target body; `0.018 s` prefix-cached TTFT), and **`138.4 tok/s` (`7.226–7.331 ms/step`)** in `NOSPEC` single-stream decode (**`83.5%` of the card's physical `960 GB/s` GDDR6 bandwidth roofline**)—with **`100%` bit-exact `0-DIFF` lossless verification parity**.

For the complete engineering write-up, step-latency breakdown, and RDNA3 silicon analysis (Phases 4, 5, and 6), see **[PHASE4_LINUX_ROCM_WHITEPAPER_ADDENDUM.md](PHASE4_LINUX_ROCM_WHITEPAPER_ADDENDUM.md)**. Ready-to-run `.q4iq` + `DFlash2` + `PLE` weights and `450`-matrix surgical deltas are published on Hugging Face at **[`smoothovalrock/Qwen4-35B-A3B-Plato-v5`](https://huggingface.co/smoothovalrock/Qwen4-35B-A3B-Plato-v5)**.

---

## Scoreboard (`RX 7900 XTX 24 GB`, ROCm 7.14 `LLVM 23`, `400 W COMPUTE`)

| Suite / Mode | Metric | Windows Phase 3 | Linux Phase 4 | Linux Phase 5 | **Linux Phase 6 (`gfx1100` Final)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Official `HumanEval-164` (`DFLASH2`)** | Avg / Peak `tok/s` | `408.1` / `481.3` | `468.5` / `528.6` | `517.7` / `589.3` | **`525.7` avg / `599.0` peak** |
| **Official `HumanEval-164` (`DFLASH2`)** | `pass@1` | `149 / 164` (`90.85%`) | `151 / 164` (`92.07%`) | `150 / 164` (`91.46%`) | **`152 / 164` (`92.68%`)** |
| **`HumanEval-40` Full-Regen (`DFLASH2`)** | Avg / Peak `tok/s` | `367.9` / `414.3` | `493.4` / `545.4` | — | **`541.5` avg / `598.3` peak** |
| **`HumanEval-40` Full-Regen (`HYBRID`)** | Avg / Peak `tok/s` | `447.6` / `619.7` | `585.1` / `770.3` | `—` / `841.2` | **`657.9` avg / `934.6` peak (`1,154.8` `1K` edit)** |
| **`NOSPEC` Single-Stream Decode (`T=1`)** | Step / Sustained `tok/s` | `7.908 ms` / `126.4` | `8.325 ms` / `120.1` | `7.226 ms` / `138.4` | **`7.331 ms` (`7.226` best) / `136.4–138.4`** |
| **`40×` MoE (`T=8`)** | Step Latency | `6.656 ms` | `5.142 ms` | `3.918 ms` | **`3.424 ms`** |
| **`DFlash2` Draft (`5L` HIP Graph)** | Step Latency | — | `1.687 ms` | `1.606 ms` | **`1.290 ms`** |
| **`DF+Verify` Mega-Step (HIP Graph)** | Step Latency | `16.726 ms` | `14.820 ms` | `12.576 ms` | **`12.029 ms` (`13.385 ms` @ `6K`)** |
| **Cold Raw Prefill (`2K / 4K / 7.5K`)** | Raw `tok/s` | — | — | `4,444 / 4,469 / 4,403` | **`5,491 / 5,402 / 5,292 tok/s` (`6,167` body)** |
| **Prefix-Cached Prefill (`2K – 7.5K`)** | Cached `TTFT` | — | — | `0.018 s – 0.019 s` | **`0.018 s – 0.019 s` (`397,980 tok/s` eff.)** |
| **Canonical Speculative Parity** | `NOSPEC = DFLASH2 = HYBRID` | `0-DIFF` | `0-DIFF` | `2,048 / 2,048` `0-DIFF` | **`3,015 / 3,015` (`100%` `0-DIFF`)** |

---

## Core RDNA3 (`gfx1100`) Optimizations

- **Phase 6 — `96K` `cl100k_base` DFlash2 Shortlist + 512-Token Dynamic Prompt/History Supplement + 4-Bit `Q4_0` MLP (`csrc/kernels_iq_w4.cuh`, `csrc/engine_iq.cu`):** Inspired in part by algorithmic ideas from [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (Apache-2.0) and tailored to Qwen4's `248,320`-token BPE layout (where `ID 0..95,999` holds the entire `cl100k_base` ASCII/code block). Combines a zero-barrier per-warp `96K` static shortlist + special control tokens + an incremental 512-token (`32`-tile) dynamic prompt & rolling-output supplement (`k_df_gather_supp_q4`), on-GPU `Q8_0 → s8tc_tile_q4_0` DFlash2 MLP repacking (`-90 MiB` VRAM), VRAM-resident selector codebooks, and fused `BF16` WMMA `conv_proj + grouped_conv` (`-10` launches/draft), cutting `DFlash2` draft latency by **`24.5%`** (`1.606 → 1.290 ms`) while keeping `96 MB` Infinity Cache residency intact.
- **Phase 6 — 1-Barrier Pre-Softmax Top-8 Router, Coalesced `s_x` MoE Staging & Async Prefill `ple_stream` (`csrc/kernels_iq_w4.cuh`, `csrc/kernels_iq_sm86.cuh`, `csrc/engine_iq.cu`):** Selects Top-8 directly on raw FP32 router logits before running an 8-lane warp softmax (`-80` block barriers/step, `-97%` `__expf`/`fdiv`), stages multi-token `Q8_1` MoE activations via 256-thread coalesced `uint32_t` LDS loads (`40× MoE T=8` cut from `3.918 → 3.424 ms`), pre-faults `10.73 GiB` `ple_iq4_nl.gguf` via `madvise(MADV_WILLNEED)` (`5.16 s → 0.92 s` init), and overlaps prefill PCIe PLE lookups on a high-priority `ple_stream` across Layer 0.
- **Phase 6 — `5,491 tok/s` Bare-Metal Cold Prefill (`+20%` to `+37%` Faster Across `2K / 4K / 7.5K`):** Replaces `rocBLAS`'s `9.1 TFLOPS` mixed-type `BF16 × BF16 → FP32` scalar fallback with a bare-metal `32×64` Wave32 WMMA kernel (`k_bf16_wmma_pf_32x64_f32_amd`, **`4.34×` faster** on `80× hc_down_inj`: `76.53 → 17.63 ms`), upgrades prefill MoE to `0`-reload `sXq[64][68]` + `128`-row outer-`kbx` `down` (`-983,040` blocks per 2K chunk) with nontemporal `d_moe_part8` Infinity Cache bypass hints (`132.96 → 100.68 ms`), and introduces 2-token (`16`-query-row `100%` `16×16×16` FP16 WMMA + `2×` KV reuse) causal prefill QSA (`k_qsa_gqa8_2tok_f16tc_amd`, `26.16 → 18.58 ms`).
- **Phase 5 — Zero `flat_load` (`__attribute__((address_space(1)))`) + 1-Cycle `v_mul_u32_u24` SWAR Sign Unpack (`csrc/ggml_iq_common.cuh`, `csrc/kernels_iq_sm86.cuh`):** Replaces ROCm's ~80-instruction software-emulated byte-sign intrinsics across all 13 heterogeneous GSQ-RCO I-quant formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, etc.) with a single-cycle `0x00204081u` SWAR broadcast (`2.27×` faster `IQ3_S` `GU` `B=8`, `16 waves/SIMD` max occupancy, `0` register spills).
- **Phase 4/5 — `~400+` Launches/Step Eliminated via Self-Resetting Device-Scope Atomic Retirement (`csrc/kernels_iq_w4.cuh`, `csrc/engine_iq.cu`):** Overcomes Linux KFD's `2.36 µs` AQL barrier floor by fusing GDN Conv1D saves, Hyper-Connection up-mix + shared-expert gates, packed `attn.q/k/v` + `BF16` WMMA `idx_qk` tail-wave co-scheduling, `sh_g/u + SwiGLU + F32 router`, dual `BF16` `w_ple_key+val`, and compute-queue token mirroring (`0` cross-engine SDMA copies inside `graph_df_verify`).
- **RAM-Only `gfx1100` ISA Forge (`tools/asm_forge_gfx1100.py`):** Rapid register/spill/disassembly profiler (`v_wmma`, `global_load`, `flat_load`, `vgpr_count`, `vgpr_spill_bytes`) operating purely in `/dev/shm`.

---

## Build & Run

```bash
# 1. Download ready-to-run Plato-v5 .q4iq + DFlash2 + PLE bundle from Hugging Face
hf download smoothovalrock/Qwen4-35B-A3B-Plato-v5 --include "q4iq-IQ3_XXS/*" --local-dir ~/models/plato-v5

# 2. Optional: uncork RX 7900 XTX to COMPUTE power profile + 2301 MHz FCLK / 1249 MHz MCLK
sudo ./uncork_7900xtx.sh

# 3. Compile with ROCm 7.14 LLVM 23 / system hipcc (or ./build_cuda_linux.sh on NVIDIA SM86/SM89/SM90)
./build_hip_linux.sh

# 4. Launch OpenAI-compatible HTTP server (DFLASH2 / HYBRID speculative engine)
EXT4_DIR=~/models/plato-v5/q4iq-IQ3_XXS ./start_plato_v5_hip_linux.sh 8080 hybrid
```

To patch an existing `plato_v4_iq3xxs.q4iq` (or any `Qwen4-35B-A3B` `.gguf`) directly in ~17s on CPU with zero MoE expert re-quantization:

```bash
python3 tools/patch_qwen4_v5.py \
  --src ~/models/plato_v4_iq3xxs.q4iq \
  --dst ~/models/plato_v5_iq3xxs.q4iq \
  --delta plato_v5_from_v4_clean_delta.safetensors
```

## License

MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`) — see [`LICENSE`](./LICENSE).