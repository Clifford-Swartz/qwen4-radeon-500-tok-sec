# `qwen4-gfx1100-hip` — Bare-Metal RDNA3 (`gfx1100`) HIP / ISA Superoptimizer for `Qwen4-35B-A3B`

Bare-metal **ROCm 7.14 (`LLVM 23`) HIP C++ & RDNA3 ISA** inference engine for **`Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` + `Q8_0` DFlash2 + PLE)** on a single consumer **AMD Radeon RX 7900 XTX (`24 GB`, `gfx1100`)** running Linux (`Pop!_OS 26.04 LTS`).

Sustains **`517.7 tok/s` average / `589.3 tok/s` peak** across all 164 official `HumanEval` problems in `DFLASH2` mode (`91.5%–92.1% pass@1`), **`841.2 tok/s` peak** in `HYBRID` mode (`1,154.8 tok/s` on `1K` code edits), and **`138.4 tok/s` (`7.226 ms/step`)** in `NOSPEC` single-stream decode (**`83.5%` of the card's physical `960 GB/s` GDDR6 bandwidth roofline**)—with **`100%` bit-exact `0-DIFF` lossless verification parity**.

For the complete engineering write-up, step-latency breakdown, and RDNA3 silicon analysis, see **[PHASE4_LINUX_ROCM_WHITEPAPER_ADDENDUM.md](PHASE4_LINUX_ROCM_WHITEPAPER_ADDENDUM.md)**.

---

## Scoreboard (`RX 7900 XTX 24 GB`, ROCm 7.14 `LLVM 23`, `400 W COMPUTE`)

| Suite / Mode | Metric | Windows Phase 3 | Linux Phase 4 | **Linux Phase 5 (`gfx1100` ISA)** |
| :--- | :--- | :---: | :---: | :---: |
| **Official `HumanEval-164` (`DFLASH2`)** | Avg / Peak `tok/s` | `408.1` / `481.3` | `468.5` / `528.6` | **`517.7` avg / `589.3` peak** |
| **Official `HumanEval-164` (`DFLASH2`)** | `pass@1` | `149 / 164` (`90.85%`) | **`151 / 164` (`92.07%`)** | **`150 / 164` (`91.46%`)** |
| **`HumanEval-40` Full-Regen (`HYBRID`)** | Peak `tok/s` | `619.7` | `770.3` | **`841.2` (`1,154.8` on `1K` edit)** |
| **`NOSPEC` Single-Stream Decode (`T=1`)** | Step / Sustained `tok/s` | `7.908 ms` / `126.4` | `8.325 ms` / `120.1` | **`7.226 ms` / `138.4 tok/s`** |
| **`40×` MoE (`T=8`)** | Step Latency | `6.656 ms` | `5.142 ms` | **`3.918 ms`** |
| **`DF+Verify` Mega-Step (HIP Graph)** | Step Latency | `16.726 ms` | `14.820 ms` | **`12.576 ms`** |
| **Cold Raw Prefill (`2K / 4K / 7.5K`)** | Raw `tok/s` | — | — | **`4,444 / 4,469 / 4,403 tok/s`** |
| **Prefix-Cached Prefill (`2K – 7.5K`)** | Cached `TTFT` | — | — | **`0.018 s – 0.019 s`** |
| **Canonical Speculative Parity** | `NOSPEC = DFLASH2 = HYBRID` | `0-DIFF` | `0-DIFF` | **`2,048 / 2,048` (`100%` `0-DIFF`)** |

---

## Core RDNA3 (`gfx1100`) Optimizations

- **Zero `flat_load` (`__attribute__((address_space(1)))`) + 1-Cycle `v_mul_u32_u24` SWAR Sign Unpack (`csrc/ggml_iq_common.cuh`, `csrc/kernels_iq_sm86.cuh`):** Replaces ROCm's ~80-instruction software-emulated byte-sign intrinsics across all 13 heterogeneous GSQ-RCO I-quant formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, etc.) with a single-cycle `0x00204081u` SWAR broadcast (`2.27×` faster `IQ3_S` `GU` `B=8`, `16 waves/SIMD` max occupancy, `0` register spills).
- **`~400+` Launches/Step Eliminated via Self-Resetting Device-Scope Atomic Retirement (`csrc/kernels_iq_w4.cuh`, `csrc/engine_iq.cu`):** Overcomes Linux KFD's `2.36 µs` AQL barrier floor by fusing GDN Conv1D saves, Hyper-Connection up-mix + shared-expert gates, packed `attn.q/k/v` + `BF16` WMMA `idx_qk` tail-wave co-scheduling, `sh_g/u + SwiGLU + F32 router`, and compute-queue token mirroring (`0` cross-engine SDMA copies inside `graph_df_verify`).
- **100% Hardware Wave32 WMMA Prefill & Decode:** Native `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, `bf16_w32`, and `i32_16x16x16_iu8_w32` across QSA GQA-8 attention, Chunk-64 Gated DeltaNet WY prefill (`7.35×` speedup), and prefill MoE.
- **RAM-Only `gfx1100` ISA Forge (`tools/asm_forge_gfx1100.py`):** Rapid register/spill/disassembly profiler (`v_wmma`, `global_load`, `flat_load`, `vgpr_count`, `vgpr_spill_bytes`) operating purely in `/dev/shm`.

---

## Build & Run

```bash
# Optional: uncork RX 7900 XTX to COMPUTE power profile + 2301 MHz FCLK / 1249 MHz MCLK
sudo ./uncork_7900xtx.sh

# Compile with ROCm 7.14 LLVM 23 (or system hipcc)
./build_hip_linux.sh

# Launch OpenAI-compatible HTTP server (DFLASH2 / HYBRID speculative engine)
MODELS_DIR=/path/to/models ./start_plato_v4_hip_linux.sh 8080 hybrid
```

## License

MIT
