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
