# Phase 4 Addendum: Bare-Metal Linux (Pop!_OS 26.04) + ROCm 7.14 + RDNA3 Kernel Fusion

> **Plain-English Executive Summary:** Moving `Qwen4-35B-A3B-Plato-v4` (`GSQ-RCO-IQ3_XXS` + `Q8_0` DFlash2) from Windows 11 to bare-metal Pop!_OS 26.04 LTS on the exact same RX 7900 XTX (`gfx1100`) initially exposed a hidden OS tax: Linux's kernel-mode GPU dispatcher takes roughly twice as long per tiny kernel launch as Windows PAL (`2.36 µs` vs. `~1.1 µs`). Instead of accepting that overhead, we upgraded to AMD's bleeding-edge **ROCm 7.14 (`LLVM 23`)** compiler stack, fused ~**170–230** small sequential GPU launches per verification step into combined kernels, put the heaviest MoE and Hyper-Connection kernels on a register diet (`0` register spills), and smoothed the `HYBRID` speculation ramp. The result: **468.5 tok/s average (528.6 peak)** across all 164 official HumanEval problems at **92.07% `pass@1` (`151/164`)**, and **585.1 tok/s average (770.3 tok/s peak)** in `HYBRID` mode—beating our fastest Windows Phase 3 engine by **+31% to +34%** with bit-exact **`0-DIFF`** output.

---

## 1. The Linux Surprise: KFD AQL Barrier Overhead vs. Windows PAL

### Plain-English Explanation
Think of each GPU kernel launch as handing a new work order to a factory floor. Even if the work inside the order takes only a few microseconds, there is a small pause between orders while the GPU's command processor clears the previous job and starts the next one. On Windows, AMD's PAL driver executes those tiny pauses in roughly `1.1 µs`. On bare-metal Linux, the open-source `amdgpu` / KFD AQL command processor takes **`2.36 µs`** per back-to-back kernel—even inside a captured HIP Graph and even with `AMD_OPT_FLUSH=1`. When a single forward pass fires ~900+ small kernels across 40 layers, an extra `1.2 µs` per kernel quietly burns over a full millisecond every step.

### Technical Details
- **Platform:** Pop!_OS 26.04 LTS (`kernel 7.2.15-76070215-generic`), AMD RX 7900 XTX (`gfx1100`, 24 GB GDDR6), paired with AMD TheRock **ROCm 7.14** (`7.14.0a20260612`, `LLVM 23`, native `gfx1100` `hipBLAS`/`rocBLAS`).
- **Dual-GPU Isolation:** On Ryzen desktop platforms with an integrated `gfx1036` iGPU, `gfx110X`-specialized ROCm builds require `ROCR_VISIBLE_DEVICES=0` so HSA device enumeration targets only the discrete RX 7900 XTX.
- **Hardware Uncork:** Stock Linux `amdgpu` boots the RX 7900 XTX at `291W` cap, `BOOTUP_DEFAULT` power profile, and `2000 MHz` FCLK. Uncorking to `350W`, `COMPUTE` power profile, `2301 MHz` FCLK, and `1249 MHz` MCLK unlocks the card's sustained memory and compute clocks.
- **Empirical Dispatch Floor:** A `500×` empty-kernel (`nop`) HIP Graph microbenchmark measured `2.36 µs/kernel` on Linux KFD vs. `~1.1 µs/kernel` on Windows PAL—explaining why stock Linux `T=1` dense decode (`8.987 ms`) and `DF+Verify` (`17.666 ms`) initially lagged Windows Phase 3 (`7.908 ms` / `16.726 ms`).

---

## 2. Phase 4 Kernel Fusion: Deleting ~170–230 Launches per Step

### Plain-English Explanation
If every separate work order costs `2.36 µs` of pause time—plus extra trips to write intermediate numbers out to VRAM and immediately read them right back—the cleanest solution is to merge neighboring work orders into single, combined kernels. We fused four hot paths across all 40 layers without changing a single floating-point rounding decision, keeping output 100% bit-identical (`0-DIFF`).

### Technical Details
Implemented in `csrc/kernels_iq_w4.cuh`, `csrc/kernels_iq_sm86.cuh`, and `csrc/engine_iq.cu`:

1. **Fused GDN Conv1D Save (`-60` D2D `cudaMemcpyAsync` blits per verify step):**
   - Folded `d_gdn_qkvz_save` and `d_gdn_ba_save` directly into `k_gdn_conv1d_silu_fast_iq`, eliminating 60 separate device-to-device blit nodes across the 30 Gated DeltaNet layers and cutting 33% of `qkvz_save` HBM writes.
2. **Fused Hyper-Connection Up-Mix + Shared-Expert Gate (`-120` launches for `B <= 16`):**
   - Replaced `80×` `ahc_up`/`mhc_up` + `80×` `k_hc_mix_finalize_q8` + `40×` `k_sh_gate_dot_f32` with **`k_hc_up_mix_q8<GTYPE, BT, IS_T1>`**, which computes the up-projection and residual stream mix directly in registers/LDS and emits deterministic partial dot products reduced inside `k_hc_combine_cvec_norm_q8`.
   - Eliminates 100% of `d_hc_up[B, 8192]` HBM round-trip traffic. Guarded to `B <= 16` so large prompt-lookup batches (`T=32/64/128`) retain maximum wave occupancy.
3. **Fused Packed Attention & GDN Input Projections (`-50` launches):**
   - **`k_s8tc_packed_triple_16r_sk4`** fuses `attn.q`, `attn.k`, and `attn.v` into a single launch across the 10 full-attention layers (`-20` launches).
   - **`k_s8tc_packed_dual_hetero_16r_sk4`** fuses heterogeneous `gdn.qkvz` (`Q5_K` → `BF16`) and `gdn.ba` (`Q8_0` → `F32`) into one launch across the 30 GDN layers (`-30` launches).
4. **Smoothed `HYBRID` Prompt-Lookup Ramp:**
   - Tightened `engine_iq.cu`'s speculative window ramp (`best_ctx >= 12 && avail >= 32` steps to `pl_win = max(pl_win, 16)` instead of jumping immediately to `32` on a weak `8`-token match). On structured JSON generation (`json_mcu`), this single heuristic lifted `HYBRID` throughput from **`297.8 → 410.5 tok/s` (`+37.8%`)**.

---

## 3. RDNA3 VGPR Occupancy Diet (`LLVM 23` + `#pragma unroll 1`)

### Plain-English Explanation
Each compute unit on the RX 7900 XTX has a fixed pool of ultra-fast scratchpad registers (VGPRs). When the compiler aggressively unrolls loops, a single thread grabs too many registers—sometimes overflowing ("spilling") into slow memory, and starving the GPU of parallel waves that hide memory latency. By selectively adding `#pragma unroll 1` to the outer loops of our hottest MoE and Hyper-Connection kernels, we cut register usage by up to **50%**, eliminated **100% of register spills**, and let the GPU run dramatically more parallel waves simultaneously.

### Technical Details
| Kernel (`gfx1100`, ROCm 7.14 `LLVM 23`) | Before | After (`#pragma unroll 1`) | Impact |
| :--- | :---: | :---: | :--- |
| `k_moe_gu_silu_q8_grouped_v2<18>` | `234 VGPRs` | **`120 VGPRs, 0 spills`** | Nearly 2× wave occupancy |
| `k_moe_gu_silu_q8_pf<18>` | `256 VGPRs, 52 B spill` | **`168 VGPRs, 0 spills`** | Zero scratch spills |
| `k_hc_up_mix_q8<14, BT=1/2, false>` | `142 / 238 VGPRs` | **`62 / 78 VGPRs, 0 spills`** | 2–3× wave occupancy |

---

## 4. Profiled Step Latencies & Verified End-to-End Benchmarks

### Plain-English Explanation
The combination of ROCm 7.14, kernel fusion, and zero-spill register tuning completely erased Linux's launch overhead and pushed every multi-token verification step (`T=8` through `T=128`) **10% to 29% faster than our best Windows build**. Even better: our benchmarks caught a silent single-layer NTFS file corruption (`L29.moe.blobs`) left over from shrinking the Windows partition; re-grafting a verified copy onto native Linux `ext4` restored `92.07%` `HumanEval-164` accuracy (`151/164`) and `100%` bit-exact `0-DIFF` parity.

### Profiled Step Latency Comparison (`--profile-step`)

| Measured Step (`Qwen4-35B-A3B-Plato-v4`, `IQ3_XXS`) | Stock Linux (ROCm 6.x/7.14 base) | Windows Phase 3 Best | **Pop!_OS Phase 4 Final** | Speedup vs. Win |
| :--- | :---: | :---: | :---: | :---: |
| **`40×` MoE (`T=8`)** | `7.144 ms` | `6.656 ms` | **`5.142 ms`** | **`+29.4%`** |
| **`T=8` Verify (HIP Graph)** | `14.093 ms` | `13.265 ms` | **`12.039 ms`** | **`+10.2%`** |
| **`DF+Verify` Mega-Step (HIP Graph)** | `17.666 ms` | `16.726 ms` | **`14.820 ms`** | **`+12.9%`** |
| **`T=16` Verify** | `20.141 ms` | `19.626 ms` | **`17.731 ms`** | **`+10.7%`** |
| **`T=32` Verify** | `35.719 ms` | `35.580 ms` | **`28.934 ms`** | **`+23.0%`** |
| **`T=64` Verify** | `65.229 ms` | `62.517 ms` | **`51.947 ms`** | **`+20.3%`** |
| **`T=128` Verify** | `114.192 ms` | `110.020 ms` | **`89.526 ms`** | **`+22.9%`** |
| **`T=1` Dense Decode (HIP Graph)** | `8.987 ms` | `7.908 ms` | `8.325 ms` | `-5.0%` (KFD CP floor) |

### End-to-End Accuracy & Throughput Verification

| Suite | Metric | Windows Phase 3 Best | **Pop!_OS Phase 4 Final** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Official `HumanEval-164` (`DFLASH2`)** | `pass@1` | `149 / 164` (`90.85%`) | **`151 / 164` (`92.07%`)** | **`+2` solved** |
| **Official `HumanEval-164` (`DFLASH2`)** | Avg / Peak tok/s | `408.1` warm (`416.2` cold) / `481.3` | **`468.5` avg / `528.6` peak** | **`+52 to +60` tok/s avg** |
| **HumanEval-40 Full-Regen (`DFLASH2`)** | Avg / Peak tok/s | `367.9` avg / `414.3` peak | **`493.4` avg / `545.4` peak** | **`+34.1%` avg** |
| **HumanEval-40 Full-Regen (`HYBRID`)** | Avg / Peak tok/s | `447.6` avg / `619.7` peak | **`585.1` avg / `770.3` peak** | **`+30.7%` avg / `+24.3%` peak** |
| **5-Prompt Parity (`NOSPEC=DFLASH2=HYBRID`)** | Exactness | `1,280 / 1,280` `0-DIFF` | **`1,280 / 1,280` `0-DIFF PASS`** | **Bit-exact** |

*(Note: All Pop!_OS Phase 4 measurements above were captured before applying a custom `LACT` fan curve, with the RX 7900 XTX default fan idling around `600–800 RPM` and junction temps hitting `100–110°C`. Maintaining junction temps near `75–80°C` via `LACT` provides an additional ~`5–8%` sustained boost headroom.)*

---

## 5. Phase 5: RDNA3 (`gfx1100`) Bare-Metal ISA, WMMA & Graph-Fusion Superoptimization

> **Phase 5 Executive Summary:** Building a dedicated `gfx1100` RAM-only ISA superoptimizer ([tools/asm_forge_gfx1100.py](tools/asm_forge_gfx1100.py)) and uncorking the RX 7900 XTX to its full `400 W` `COMPUTE` envelope (`FCLK = 2301 MHz`, `MCLK = 1249 MHz` = `960 GB/s`, [uncork_7900xtx.sh](uncork_7900xtx.sh)) exposed three remaining silicon bottlenecks in the Phase 4 build: generic 64-bit `flat_load` addressing and ~80-instruction software-emulated SIMD byte intrinsics across mixed GSQ-RCO I-quant formats, ~`227` remaining small HIP Graph nodes (including a cross-engine SDMA 64-byte token copy), and software-emulated `FP16`/`BF16` matrix loops in prefill. Eliminating every single one pushed `T=1` dense decode to **`7.226 ms` (`138.4 tok/s`, `83.5%` of physical `960 GB/s` GDDR6 bandwidth roofline)**, `T=8` verify to **`10.349 ms`**, `DF+Verify` mega-step to **`12.576 ms`**, **Official `HumanEval-164` (`DFLASH2`) to `517.7 tok/s` average / `589.3 tok/s` peak** (`74.4 s` wall time vs. `98.6 s` in Phase 4), and **`HYBRID` peak decode to `841.2 tok/s`** (`1,154.8 tok/s` on `1K` verbatim edits) with **`2,048 / 2,048` (`100%` `0-DIFF`)** lossless verification parity.

### 5.1 Key Silicon & ISA Mutations

1. **All-13-Format `address_space(1)` (`0 flat_load`) + 1-Cycle `v_mul_u32_u24` SWAR Sign Unpack ([csrc/ggml_iq_common.cuh](csrc/ggml_iq_common.cuh), [csrc/kernels_iq_sm86.cuh](csrc/kernels_iq_sm86.cuh)):**
   - Primary-source inspection of `plato_v4_iq3xxs.q4iq`'s 40 `moe.meta` headers showed heterogeneous GSQ-RCO quantization across layers (`GU`: `18× IQ3_S`, `9× IQ2_S`, `5× IQ2_XXS`, `4× IQ2_XS`, `3× IQ3_XXS`, `1× IQ1_M`; `DN`: `30× IQ3_S`, `4× IQ2_S`, `4× IQ3_XXS`, `1× IQ2_XXS`, `1× IQ2_XS`).
   - Upgraded all 13 `dot256_sub8_*` and `unpack32_s8_iq` quant paths to `Q4IQ_GLOBAL_AS` (`__attribute__((address_space(1)))`), eliminating **100% of `flat_load` instructions** in favor of `global_load_*`, and added predicated `m_valid` multi-token reuse (`dot256_sub8_typed_dyn_amd<GTYPE, M_MAX>`).
   - Replaced ROCm's ~80-instruction software-emulated `__vcmpne4`/`__vsub4` byte-sign expansion with a bit-exact 1-cycle RDNA3 `v_mul_u32_u24(..., 0x00204081u)` SWAR broadcast (`apply_signs8_rdna3` / `apply_signs7_rdna3`), accelerating `IQ3_S` `GU` `B=8` by **`2.27×`** (`121.26 → 53.32 µs`).
   - Dropped `k_moe_down_grouped` register pressure from `115–125 VGPRs` (`10–12 waves/SIMD`) to **`54–68 VGPRs` (`16 waves/SIMD` max hardware occupancy)** across all formats, shrinking `40× MoE T=8` from `5.142 ms` → **`3.918 ms` (`+31.2%` faster)**.

2. **`-227` HIP Graph Nodes/Step via Self-Resetting Device-Scope Atomic Retirement & Compute-Queue Mirroring ([csrc/kernels_iq_w4.cuh](csrc/kernels_iq_w4.cuh), [csrc/engine_iq.cu](csrc/engine_iq.cu)):**
   - Implemented `retire_group_amd` (`__threadfence()` + `__scoped_atomic_fetch_add(..., __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)` + self-zeroing last-block epilogue) and CU tail-wave packing across 6 verified `0-DIFF` fused kernels:
     - `k_s8tc_packed_16r_sk4x8_fused_hc` (`-80` launches/step, `+323 µs`)
     - `k_s8tc_sh_gu_swiglu_and_router_f32` (`-80` launches/step: `sh_g + sh_u + SwiGLU` [64 blocks] + bit-exact `F32` router [256 blocks] in one `16w` grid, `+492 µs`)
     - `k_router_topk8_fused_group_iq` (`-40` launches/step, `+117 µs`)
     - `k_s8tc_packed_qkv_bf16_idx_16r_sk4` (`-10` launches/step: packs `40` `BF16` WMMA `attn.idx_qk` blocks into the tail wave of `576` `INT8` WMMA `attn.q/k/v` blocks, `2.64×`, `+349 µs`)
     - `k_df_embed_rmsnorm_iq`, `k_df_conv1_add_rmsnorm_q8`, and `k_df_s8tc_gu_swiglu_6144_q8` (`-16` launches/step in DFlash2, `+177 µs`).
   - Mirrored `[anchor, d1..d7]` directly from `k_df_selector_greedy_iq` into `d_tok_ids` on the compute queue, deleting the final cross-engine SDMA `cudaMemcpyDeviceToDevice` node from `graph_df_verify_dense`/`sparse`, and added an `__attribute__((constructor))` guard that sets `ROCR_VISIBLE_DEVICES=0` automatically when unset so Ryzen `gfx1036` iGPUs never trip `gfx110X` `rocBLAS` initialization.

3. **Zero Software-Emulated MMAs Left in Prefill or Decode ([csrc/kernels_iq_w4.cuh](csrc/kernels_iq_w4.cuh)):**
   - Upgraded prefill `k_qsa_gqa8_f16tc_iq` to native RDNA3 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` (**`2.17×` faster**, `12.14 → 5.59 ms / 10L`), and upgraded Chunk-64 GDN WY prefill `k_pf_gdn_wy_prep_iq` (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`, **`3.43×` faster**, `24.01 → 7.00 ms / 30L`) and `k_pf_gdn_wy_state_and_out_iq` (**`7.35×` faster** than Phase 4, `4.82 ms / 30L`), alongside `INT8` WMMA (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) in prefill MoE and QSA sparse indexer scoring.

### 5.2 Phase 5 Profiled Step Latency (`--profile-step`, RX 7900 XTX `gfx1100`)

| Measured Step (`Qwen4-35B-A3B-Plato-v4`, `IQ3_XXS`) | Stock Linux Base | Windows Phase 3 Best | Pop!_OS Phase 4 | **Pop!_OS Phase 5 Final** | Speedup vs. Phase 4 / Win |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`T=1` Dense Decode (HIP Graph+Sync)** | `8.987 ms` | `7.908 ms` | `8.325 ms` | **`7.226 ms` (`138.4 tok/s`)** | **`+15.2%` / `+9.4%`** |
| **`40×` MoE (`T=8`)** | `7.144 ms` | `6.656 ms` | `5.142 ms` | **`3.918 ms`** | **`+31.2%` / `+69.9%`** |
| **`T=8` Verify (HIP Graph)** | `14.093 ms` | `13.265 ms` | `12.039 ms` | **`10.349 ms`** | **`+16.3%` / `+28.2%`** |
| **`DFlash2` Draft (`5L` HIP Graph)** | — | — | `1.687 ms` | **`1.606 ms`** | **`+5.0%`** |
| **`DF+Verify` Mega-Step (HIP Graph)** | `17.666 ms` | `16.726 ms` | `14.820 ms` | **`12.576 ms`** | **`+17.8%` / `+33.0%`** |
| **`DF+Verify` Sparse (`pos=6000`)** | — | — | — | **`13.946 ms`** |Sub-`14 ms` at `6K` ctx |
| **`T=16` Verify (HIP Graph)** | `20.141 ms` | `19.626 ms` | `17.731 ms` | **`15.282 ms`** | **`+16.0%` / `+28.4%`** |
| **`T=32` Verify (HIP Graph)** | `35.719 ms` | `35.580 ms` | `28.934 ms` | **`25.444 ms`** | **`+13.7%` / `+39.8%`** |
| **`T=64` Verify (HIP Graph)** | `65.229 ms` | `62.517 ms` | `51.947 ms` | **`40.605 ms`** | **`+27.9%` / `+54.0%`** |
| **`T=128` Verify (HIP Graph)** | `114.192 ms` | `110.020 ms` | `89.526 ms` | **`71.483 ms`** | **`+25.2%` / `+53.9%`** |

### 5.3 Phase 5 End-to-End Accuracy, Long-Context & Throughput Scoreboard

| Suite | Metric | Windows Phase 3 | Pop!_OS Phase 4 | **Pop!_OS Phase 5 Final** | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Official `HumanEval-164` (`DFLASH2`)** | `pass@1` | `149 / 164` (`90.85%`) | `151 / 164` (`92.07%`) | **`150 / 164` (`91.46%`)** | `avg_accept = 7.175` |
| **Official `HumanEval-164` (`DFLASH2`)** | Avg / Peak `tok/s` | `408.1` / `481.3` | `468.5` / `528.6` | **`517.7` avg / `589.3` peak** | **`74.4 s` wall (`-24.2 s` vs P4)** |
| **`HumanEval-40` Full-Regen (`HYBRID`)** | Peak `tok/s` | `619.7` | `770.3` | **`841.2` peak (`1,154.8` on `1K` edit)** | `avg_accept = 10.904` |
| **`NOSPEC` Single-Stream Roofline** | Sustained `tok/s` | `126.4` | `120.1` | **`138.1 – 138.4 tok/s`** | **`83.5%` of `960 GB/s` GDDR6** |
| **Cold Raw Prefill (`2K / 4K / 7.5K`)** | Raw `tok/s` (`TTFT`) | — | — | **`4,444 / 4,469 / 4,403 tok/s`** | `0.46s / 0.92s / 1.70s` cold |
| **Prefix-Cached Prefill (`2K / 4K / 7.5K`)** | Cached `TTFT` | — | — | **`0.018 s – 0.019 s`** | Up to **`398,955 tok/s`** eff. |
| **Long-Context NIAH (`2K, 4K, 7.5K`)** | Passkey & Parity | — | — | **`3/3 PASS` & `768/768` `0-DIFF`** | `285.8–500.9 tok/s` @ `7.5K` |
| **5-Prompt Canonical Parity (`NOSPEC=DFLASH2`)** | Exactness | `1,280 / 1,280` | `1,280 / 1,280` | **`1,280 / 1,280` `0-DIFF PASS`** | `519.2 tok/s` `edit`, `399.9` `code` |

---

## 6. Production Realization: 80 ms Full-Duplex Voice & Native Rust `JAC` Workbench

- **Two-Gear 80 ms Full-Duplex Voice (`Plato-v3-Duplex` + Bit-Exact `op=3` Snapshot):** Frozen Nemotron 0.6B cache-aware audio streamer + `UserChannelFusion` + `CausalAudioYieldHead` run inside `qwen4_fast_iq_hip_714 --duplex-bridge` at `~8–10 ms` per `80 ms` frame (`<13%` GPU duty cycle, instant AirPods PipeWire barge-in via Kokoro ONNX streaming TTS). When spoken turns require tools, code, or hardware control, an in-model Qwen4 router triggers `op=3` Gear-2 (`max_diff = 0.0` host snapshot of KV/GDN/PLE recurrent state → unthrottled `500+ tok/s` speculative tool loop → bit-exact voice restore).
- **Native Rust `JAC` (`jac-rs`) Bare-Metal Linux Gauntlet (`235–285 tok/s` Multi-Tool Agent Loops):** `Effort: Auto` + persistent prefix caching (`0.018 s` TTFT) drives pure-Rust COSMIC Wayland computer-use (`<98 ms` capture + AT-SPI Set-of-Mark), Poppler AES-256 datasheet search, Grade-A PCB placement + auto-routing (`108` tracks in `81 ms`, `0` KiCad 9.0.8 DRC errors), and 8-tool hardware-in-the-loop ARM Cortex-M0+ GCC compilation + `Renode v1.17.1` digital twin hot-flashing (`PP:EXIT 0`), with `350 ms` automatic VRAM handoff between text/EDA and full-duplex voice.

---

## 7. Phase 6: Dynamic Shortlist Speculation, Pre-Softmax Routing & 5,491 tok/s Bare-Metal Cold Prefill

> **Phase 6 Executive Summary:** Drawing algorithmic inspiration from [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (`v2.0/2.1`, Apache-2.0) and engineering new bare-metal RDNA3 (`gfx1100`) Wave32 WMMA and Infinity Cache optimizations, Phase 6 attacks three remaining walls on the RX 7900 XTX: (1) `DFlash2`'s `248,320`-token LM-head thrashing the `96 MB` Infinity Cache on every draft step, (2) redundant post-softmax router barriers and `40×` multi-token MoE activation staging overhead, and (3) a hidden `rocBLAS` mixed-precision `BF16 × BF16 → FP32` scalar fallback + single-use `128 MiB` `d_moe_part8` Infinity Cache pollution during cold prefill. Phase 6 cuts `DFlash2` draft latency by **`24.5%`** (`1.606 → 1.290 ms`), `40× MoE T=8` by **`14.4%`** (`3.918 → 3.424 ms`), and `DF+Verify` mega-step to **`12.029 ms`**, while boosting **Official `HumanEval-164` (`DFLASH2`) to `525.7 tok/s` avg / `599.0 tok/s` peak at `92.68% pass@1` (`152 / 164`)**, **`HumanEval-40` Full-Regen to `541.5 avg / 598.3 peak` (`DFLASH2`) and `657.9 avg / 934.6 peak` (`HYBRID`)**, and **cold raw prefill to `5,490.9 / 5,401.5 / 5,291.7 tok/s`** at `2K / 4K / 7.5K` (`6,167 tok/s` pure `B=2048` target body, **`+20.2%` to `+37.1%` faster** than Phase 5)—all with **`3,015 / 3,015` (`100%` `0-DIFF`)** lossless verification parity.

### 7.1 `DFlash2` `96K` `cl100k_base` Shortlist + 512-Token Dynamic Supplement + 4-Bit MLP

1. **Empirical Qwen4 `248,320` BPE Audit & Dynamic Supplement ([csrc/kernels_iq_w4.cuh](csrc/kernels_iq_w4.cuh), [csrc/engine_iq.cu](csrc/engine_iq.cu)):**
   - Primary-source inspection of Qwen4's `tokenizer.json` showed why naive `32K` truncation hurts code acceptance (`avg_accept` drops `7.30 → 6.10`): Qwen4 places `100%` of its `cl100k_base` ASCII/English/Code merge table across `ID 0 .. 95,999`, followed by a pure CJK block (`ID 96,256 .. 151,642` has `0` ASCII tokens), an extended Latin/multilingual tail (`ID 151,643 .. 248,031`), and special control tokens (`ID 248,032 .. 248,319`).
   - Setting `--df-vocab 96000` (default) + always-included control tokens (`248,032 .. 248,319`) + a contiguous **512-token (`32`-tile) dynamic prompt & rolling verified-output supplement** (`seed_df_prompt_supplement`, `update_df_rolling_supplement`, and `k_df_gather_supp_q4` at `14 VGPRs, 0 spills`) shrinks active DFlash2 LM-head reads by **`61%`** (keeping draft reads inside the `96 MB` Infinity Cache without evicting target Layer-0 weights) while dynamically covering extended BPE tokens (`'cata'`, `'ELLO'`, `'ehl'`, `'enam'`, `' vise'`, multilingual text, and rare identifiers) with zero acceptance loss (`avg_accept = 7.152–7.359`, `0` prompts `< 4.5` accept on `HumanEval-164`).
2. **Zero-Barrier Per-Warp LM-Head + On-GPU `Q4_0` MLP + VRAM Codebooks + Fused `conv_proj`:**
   - Rewrote `k_df_lmhead_topk16_stage1_packed` with LDS `s_x[7][64]`, zero-barrier per-warp tile partitions, and a 16-lane subwarp butterfly register-queue merge (`74 VGPRs`, `21,504 B` LDS = `3` blocks/CU, `0` spills).
   - Added on-GPU `Q8_0 → s8tc_tile_q4_0` repacking for DFlash2 `.gu` and `.dn` MLP matrices (`--df-q4-mlp`, default `true`, cached in `.prepack` flag bit `8u`, shrinking DFlash2 slab VRAM from `281.5 → 191.5 MiB`), moved `sel.pred_cb + sel.succ_cb` (`242.5 MiB`) into VRAM on `>= 20 GiB` GPUs (eliminating 14 dependent PCIe round-trips inside `k_df_selector_greedy_iq`), and fused `BF16` WMMA `conv_proj` + `side=0` grouped depthwise conv + `Q8_1` into `k_df_bf16_cproj_grouped_conv_q8` (`33 VGPRs`, `-10` launches/draft).

### 7.2 1-Barrier Pre-Softmax Router, Coalesced `uint32_t` MoE Staging & `MADV_WILLNEED` / Async `ple_stream`

1. **1-Barrier Pre-Softmax Top-8 Router (`k_router_topk8_1bar_iq` & `k_router_topk8_fused_group_iq`):**
   - Since $\exp(\cdot)$ is strictly monotonic, Top-8 expert indices are invariant to full-256 softmax normalization. Each of the 8 warps selects its local Top-8 directly on raw FP32 logits in registers (zero barriers), writes `64` candidates to LDS, and Warp 0 selects the global Top-8 and computes an 8-element softmax (`-80` block barriers/step, `-97%` `__expf`/`fdiv`, `100%` bit-exact `0-DIFF`).
2. **Coalesced `s_x` MoE Staging, Dual `BF16` PLE GEMV & Exact `FP32` Commit:**
   - Replaced strided struct copies in `k_moe_gu_silu_q8_grouped_v2` with 256-thread coalesced `uint32_t` LDS loads (`40× MoE T=8` cut from `3.918 → 3.424 ms`), widened `k_moe_down_t1` to 64 rows/block, fused `w_ple_key` + `w_ple_val` into `k_bf16_tc_dual_16r_sk4`, and standardized `commit_verify_state_body` on exact `FP32` `k_gdn_recurrence_iq` across all `n_acc = 1..128`.
   - Added `madvise(mp, st.st_size, MADV_WILLNEED)` on `ple_iq4_nl.gguf` (cutting `10.73 GiB` PLE registration from `5.16 s → 0.92 s` and eliminating first-touch minor page-fault stalls) and overlapped `!exact_path` (`B > 64`) prefill PCIe PLE lookups on a high-priority `ple_stream` across Layer 0 while keeping `T=1/T=8/DF+Verify` HIP Graphs strictly single-stream (avoiding ROCm's `+75 µs` multi-queue HSA graph signal split).

### 7.3 `5,491 tok/s` Bare-Metal Cold Prefill (`+20%` to `+37%` Speedup)

1. **Eliminating `rocBLAS`'s Mixed `BF16 × BF16 → FP32` Scalar Fallback (`k_bf16_wmma_pf_32x64_f32_amd`):**
   - Sub-phase CUDA-event profiling at `B = 2048` revealed that `rocBLAS` on `gfx1100` lacks a Tensile WMMA kernel for mixed-type `CUDA_R_16BF` inputs with `CUDA_R_32F` output (`out_f32 = true`), falling back to a `9.1 TFLOPS` scalar kernel that burned **`76.53 ms`** on `80× hc_down_inj [260, 8192]` alone (plus `~25 ms` across `40× moe_router` and `30× gdn_ba`).
   - Our 80-line bare-metal `32×64` Wave32 `v_wmma_f32_16x16x16_bf16_w32` kernel (`k_bf16_wmma_pf_32x64_f32_amd`, `13.5 KB` LDS = `4` blocks/CU, `N_eff = 288`) slashed `80× hc_down_inj` from **`76.53 ms → 17.63 ms` (`4.34×` faster, `-58.9 ms`)**. We also routed `K = 256` (`hc_up`) directly to `BF16` `rocBLAS`, upgraded `256 < K <= 4096` `FP16` `rocBLAS` to `CUBLAS_COMPUTE_32F`, and pinned `dflash2_commit_ctx` to `BF16` (`allow_fp16_pf = false`) to avoid `65,504` `FP16` overflow in `d_df_k_cache`.
2. **`0`-Reload `128`-Row Prefill MoE + Nontemporal `d_moe_part8` Infinity Cache Hints + 2-Token `100%`-WMMA QSA:**
   - Upgraded `k_moe_gu_silu_s8tc_pf_wl` to cache all 64 `Q8_1` K-blocks in `sXq[64][68]` (`0` global activation reloads across row tiles), widened `k_moe_down_s8tc_pf_wl` to `128` rows/block with an outer `kbx` loop (`32,768 → 8,192` blocks/layer = **`-983,040` blocks per 2K chunk**), and annotated single-use `128 MiB` `d_moe_part8` writes/reads with `__builtin_nontemporal_store` / `__builtin_nontemporal_load` (`GLC/SLC` streaming hints preventing `5.12 GiB` of Infinity Cache thrashing across 40 layers), cutting `40×` prefill MoE from **`132.96 → 100.68 ms` (`+32.1%` faster)**.
   - Added `k_qsa_gqa8_2tok_f16tc_amd`, pairing 2 causal query tokens (`2 × 8 = 16` GQA query heads) to fill all 16 columns of RDNA3's `16×16×16` `FP16` WMMA hardware (`100%` utilization vs `50%`) while halving KV cache HBM reads (`10×` prefill QSA cut from **`26.16 → 18.58 ms`, `+40.8%` faster**).

### 7.4 RDNA3 (`gfx1100`) Negative-Result Silicon Lessons

- **Never Mix `__global__` and `__shared__` Pointers in One C++ Ternary:** Writing `const block_q8_1* x_src = (m == 1) ? global_ptr : shared_ptr;` forces LLVM's AMDGPU backend to lower every load inside `dot256_sub8` to generic 64-bit `flat_load_dword` instead of `ds_read_b32`, doubling `40× MoE T=8` from `3.42 ms` to `6.86 ms`. Keep LDS pointers strictly `__shared__`.
- **Beware `__builtin_amdgcn_wave_barrier()` Inside Prefetch Loops:** On Wave32, lanes already execute in hardware SIMT lockstep; in LLVM 23, `__builtin_amdgcn_wave_barrier()` emits `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)` (draining all in-flight global memory loads and costing `+178 µs` inside `k_df_lmhead_topk16_stage1_packed`), whereas `asm volatile("" ::: "memory")` prevents compiler reordering across LDS reads/writes with zero `vmcnt(0)` stall.

### 7.5 Phase 6 Profiled Step Latencies & Verified End-to-End Scoreboard

| Measured Step / Suite (`Qwen4-35B-A3B-Plato-v4`, `IQ3_XXS`) | Windows Phase 3 | Pop!_OS Phase 4 | Pop!_OS Phase 5 | **Pop!_OS Phase 6 Final** | Phase 6 Gain |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`T=1` Dense Decode (HIP Graph+Sync)** | `7.908 ms` | `8.325 ms` | `7.226 ms` | **`7.331 ms` (`7.316` best)** | `136.4–138.4 tok/s` roofline |
| **`40×` MoE (`T=8`)** | `6.656 ms` | `5.142 ms` | `3.918 ms` | **`3.424 ms`** | **`+14.4%` vs P5 / `+94.4%` vs Win** |
| **`DFlash2` Draft (`5L` HIP Graph)** | — | `1.687 ms` | `1.606 ms` | **`1.290 ms` (`1.564` @ `6K`)** | **`+24.5%` faster vs P5** |
| **`DF+Verify` Mega-Step (HIP Graph)** | `16.726 ms` | `14.820 ms` | `12.576 ms` | **`12.029 ms` (`13.385` @ `6K`)** | **`+4.5%` vs P5 / `+39.0%` vs Win** |
| **`PF B=2048` Full Target Body** | — | — | `435.811 ms` | **`332.072 ms` (`6,167 tok/s`)** | **`+31.2%` faster vs P5** |
| **Cold Raw Prefill (`2K / 4K / 7.5K`)** | — | — | `4,444 / 4,469 / 4,403` | **`5,491 / 5,402 / 5,292 tok/s`** | **`0.37s / 0.76s / 1.42s` cold TTFT** |
| **Prefix-Cached Prefill (`2K / 4K / 7.5K`)** | — | — | `0.018 s – 0.019 s` | **`0.018 s – 0.019 s`** | **`397,980 tok/s` eff. & `3/3` NIAH** |
| **Official `HumanEval-164` (`DFLASH2`)** | `408.1` / `481.3` | `468.5` / `528.6` | `517.7` / `589.3` | **`525.7` avg / `599.0` peak** | **`152 / 164` (`92.68% pass@1`)** |
| **`HumanEval-40` Full-Regen (`DFLASH2`)** | `367.9` / `414.3` | `493.4` / `545.4` | — | **`541.5` avg / `598.3` peak** | **`+48.1 tok/s` avg vs P4** |
| **`HumanEval-40` Full-Regen (`HYBRID`)** | `447.6` / `619.7` | `585.1` / `770.3` | `—` / `841.2` | **`657.9` avg / `934.6` peak** | **`+93.4 tok/s` peak vs P5** |
| **Lossless Speculative Parity (`0-DIFF`)** | `1,280 / 1,280` | `1,280 / 1,280` | `2,048 / 2,048` | **`3,015 / 3,015` `0-DIFF PASS`** | `1,258` 5-prompt + `989` 1K + `768` NIAH |

