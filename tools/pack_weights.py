#!/usr/bin/env python3
"""
One-time fast weight packer: converts HuggingFace safetensors
(RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2)
into 64-byte-aligned flat binary files (.q4b) for zero-overhead C++/CUDA loading.

Also pre-fuses QKVZ/BA/QKV projections, concatenates 256 NVFP4 experts per layer
into contiguous device banks, and builds an FP8 copy of lm_head for lossless
ultra-fast DFlash2 candidate generation.
"""
import argparse
import json
import os
import struct
import time
import numpy as np
import torch
from safetensors import safe_open

Q4B_MAGIC   = 0x314234514A53434E
Q4B_VERSION = 1

DTYPE_CODE = {
    torch.bfloat16:     0,
    torch.float32:      1,
    torch.float8_e4m3fn: 2,
    torch.uint8:        3,
    torch.int64:        4,
}


def align64(x: int) -> int:
    return (x + 63) & ~63


class Q4BWriter:
    HEADER_RESERVE = 512 * 1024  # 512 KB reserved header (fits >2,700 tensors, 0 tmp file!)

    def __init__(self, out_path: str):
        self.out_path = out_path
        self.entries = []
        self.f_out = open(out_path, "wb")
        self.f_out.write(b"\x00" * self.HEADER_RESERVE)
        self.cur_off = 0

    def add_tensor(self, name: str, t: torch.Tensor):
        t = t.contiguous().cpu()
        dcode = DTYPE_CODE[t.dtype]
        shape = list(t.shape)
        raw = t.view(torch.uint8).numpy().tobytes()
        nbytes = len(raw)
        off = align64(self.cur_off)
        if off > self.cur_off:
            self.f_out.write(b"\x00" * (off - self.cur_off))
        self.f_out.write(raw)
        self.cur_off = off + nbytes
        self.entries.append((name, off, nbytes, dcode, shape))

    def finalize(self):
        n = len(self.entries)
        hdr_size = 32 + n * 184
        assert hdr_size <= self.HEADER_RESERVE, f"Header overflow: {hdr_size} > {self.HEADER_RESERVE}"
        data_start = self.HEADER_RESERVE
        total_size = data_start + self.cur_off

        self.f_out.seek(0)
        self.f_out.write(struct.pack("<QIIQQ", Q4B_MAGIC, Q4B_VERSION, n, data_start, total_size))
        for name, rel_off, nbytes, dcode, shape in self.entries:
            nb = name.encode("ascii")
            assert len(nb) < 128, f"Tensor name too long: {name}"
            nb = nb + b"\x00" * (128 - len(nb))
            s4 = (shape + [0, 0, 0, 0])[:4]
            self.f_out.write(nb)
            self.f_out.write(struct.pack("<QQII4q", data_start + rel_off, nbytes, dcode, len(shape), *s4))
        self.f_out.close()
        print(f"Wrote {self.out_path}: {n} tensors, {total_size / 1e9:.3f} GB", flush=True)


def quantize_rowwise_fp8(w_bf16: torch.Tensor):
    """Row-wise FP8 E4M3 quantization for lossless fast DFlash2 drafting (GPU-accelerated!)."""
    if torch.cuda.is_available():
        w_f32 = w_bf16.to("cuda", dtype=torch.float32)
        max_abs = w_f32.abs().amax(dim=-1).clamp_min(1e-8)
        scale = max_abs / 448.0
        w_q = (w_f32 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return w_q.cpu(), scale.to(torch.float32).cpu()
    w_f32 = w_bf16.float()
    max_abs = w_f32.abs().amax(dim=-1).clamp_min(1e-8)
    scale = max_abs / 448.0  # FP8 E4M3 max normal = 448.0
    w_q = (w_f32 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return w_q, scale.to(torch.float32)


def quantize_mxfp8(w_bf16: torch.Tensor):
    """Block-32 OCP MXFP8 (E4M3 weights + UE8M0 uint8 scales), matching csrc/kernels_gemm.cuh."""
    M, K = w_bf16.shape
    assert K % 32 == 0, f"MXFP8 requires K % 32 == 0, got {K}"
    w_blk = w_bf16.float().reshape(M, K // 32, 32)
    amax = w_blk.abs().amax(dim=-1)
    ratio = (amax / 448.0).clamp_min(1e-30)
    bits = ratio.view(torch.int32)
    e_i = ((bits + 0x007FFFFF) >> 23).clamp(1, 253)
    inv_sc = ((254 - e_i).to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    w_q = (w_blk * inv_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(M, K)
    return w_q, e_i.to(torch.uint8)


def pack_target(model_dir: str, out_gpu_path: str):
    t0 = time.perf_counter()
    idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))
    wm = idx["weight_map"]
    handles = {fn: safe_open(f"{model_dir}/{fn}", framework="pt", device="cpu")
               for fn in sorted(set(wm.values()))}

    def get(name: str) -> torch.Tensor:
        return handles[wm[name]].get_tensor(name)

    def get_mxfp8(base: str):
        w = get(f"{base}.weight")
        sk = f"{base}.weight_scale"
        if sk in wm:
            return w, get(sk)
        return quantize_mxfp8(w)

    w = Q4BWriter(out_gpu_path)

    # Global embeddings & lm_head
    print("Packing global embed_tokens, lm_head, hc_mixer...", flush=True)
    w.add_tensor("embed_tokens", get("model.language_model.embed_tokens.weight"))
    lm_head = get("lm_head.weight")
    w.add_tensor("lm_head", lm_head)
    # Also store FP8 row-wise copy of lm_head (509 MB) for ultra-fast lossless DFlash2 drafting
    lm_q, lm_s = quantize_rowwise_fp8(lm_head)
    w.add_tensor("lm_head_fp8.w", lm_q)
    w.add_tensor("lm_head_fp8.s", lm_s)
    del lm_head, lm_q, lm_s

    w.add_tensor("hc_mixer.norm", get("model.language_model.hyper_connection_mixer.hc_norm.weight"))
    w.add_tensor("hc_mixer.down", get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"))
    w.add_tensor("hc_mixer.up",   get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"))

    # PLE metadata & GPU weights (layer 1; the 20.48 GB 128-shard FP8 host table is loaded directly from safetensors)
    p = "model.language_model.layers.1.ple"
    w.add_tensor("ple.key_proj",   get(f"{p}.key_proj.weight"))
    w.add_tensor("ple.value_proj", get(f"{p}.value_proj.weight"))
    w.add_tensor("ple.norm_key",   get(f"{p}.norm_key.weight"))
    w.add_tensor("ple.norm_query", get(f"{p}.norm_query.weight"))
    w.add_tensor("ple.norm_conv",  get(f"{p}.norm_conv.weight"))
    w.add_tensor("ple.conv1d",     get(f"{p}.conv1d.weight").squeeze(1))  # [8192, 4]
    w.add_tensor("ple.multipliers", get(f"{p}.ple_embedding.layer_multipliers"))
    w.add_tensor("ple.offsets",     get(f"{p}.ple_embedding.ngram_heads_offsets"))
    w.add_tensor("ple.vocab_sizes", get(f"{p}.ple_embedding.ngram_heads_vocab_sizes"))
    w.add_tensor("ple.weight_scale", get(f"{p}.ple_embedding.ngram_embedding.weight_scale").float())

    for l in range(40):
        lp = f"model.language_model.layers.{l}"
        # Hyper-connections
        for tag, sub in [("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")]:
            w.add_tensor(f"L{l}.{tag}.norm", get(f"{lp}.{sub}.hc_norm.weight"))
            w.add_tensor(f"L{l}.{tag}.down", get(f"{lp}.{sub}.input_mix_weight_down.weight"))
            w.add_tensor(f"L{l}.{tag}.up",   get(f"{lp}.{sub}.input_mix_weight_up.weight"))
            w.add_tensor(f"L{l}.{tag}.inj",  get(f"{lp}.{sub}.block_inject_weight.weight"))

        if l % 4 != 3:
            # Gated DeltaNet (linear_attention)
            # Fuse in_proj_qkv [8192,2048] + in_proj_z [4096,2048] -> [12288,2048] MXFP8
            qkv_w, qkv_s = get_mxfp8(f"{lp}.linear_attn.in_proj_qkv")
            z_w,   z_s   = get_mxfp8(f"{lp}.linear_attn.in_proj_z")
            w.add_tensor(f"L{l}.gdn.qkvz.w", torch.cat([qkv_w, z_w], dim=0))
            w.add_tensor(f"L{l}.gdn.qkvz.s", torch.cat([qkv_s, z_s], dim=0))
            # Fuse in_proj_b [32,2048] + in_proj_a [32,2048] -> [64,2048] BF16
            b_w = get(f"{lp}.linear_attn.in_proj_b.weight")
            a_w = get(f"{lp}.linear_attn.in_proj_a.weight")
            w.add_tensor(f"L{l}.gdn.ba.w", torch.cat([b_w, a_w], dim=0))
            w.add_tensor(f"L{l}.gdn.conv", get(f"{lp}.linear_attn.conv1d.weight").squeeze(1))  # [8192, 4]
            # Store -exp(A_log) directly in FP32 and dt_bias in FP32
            neg_A = -torch.exp(get(f"{lp}.linear_attn.A_log").float())
            w.add_tensor(f"L{l}.gdn.neg_A", neg_A)
            w.add_tensor(f"L{l}.gdn.dt_bias", get(f"{lp}.linear_attn.dt_bias").float())
            w.add_tensor(f"L{l}.gdn.norm", get(f"{lp}.linear_attn.norm.weight"))
            out_w, out_s = get_mxfp8(f"{lp}.linear_attn.out_proj")
            w.add_tensor(f"L{l}.gdn.out.w", out_w)
            w.add_tensor(f"L{l}.gdn.out.s", out_s)
        else:
            # QSA Full Attention
            q_w, q_s = get_mxfp8(f"{lp}.self_attn.q_proj")
            k_w, k_s = get_mxfp8(f"{lp}.self_attn.k_proj")
            v_w, v_s = get_mxfp8(f"{lp}.self_attn.v_proj")
            w.add_tensor(f"L{l}.attn.qkv.w", torch.cat([q_w, k_w, v_w], dim=0))
            w.add_tensor(f"L{l}.attn.qkv.s", torch.cat([q_s, k_s, v_s], dim=0))
            w.add_tensor(f"L{l}.attn.q_norm", get(f"{lp}.self_attn.q_norm.weight"))
            w.add_tensor(f"L{l}.attn.k_norm", get(f"{lp}.self_attn.k_norm.weight"))
            o_w, o_s = get_mxfp8(f"{lp}.self_attn.o_proj")
            w.add_tensor(f"L{l}.attn.o.w", o_w)
            w.add_tensor(f"L{l}.attn.o.s", o_s)
            w.add_tensor(f"L{l}.attn.idx_qk", get(f"{lp}.self_attn.indexer.index_qk_proj.weight"))
            w.add_tensor(f"L{l}.attn.idx_qn", get(f"{lp}.self_attn.indexer.q_layernorm.weight"))
            w.add_tensor(f"L{l}.attn.idx_kn", get(f"{lp}.self_attn.indexer.k_layernorm.weight"))

        # Router + Shared Expert
        w.add_tensor(f"L{l}.moe.router", get(f"{lp}.mlp.gate.weight"))
        sh_g = get(f"{lp}.mlp.shared_expert.gate_proj.weight")
        sh_u = get(f"{lp}.mlp.shared_expert.up_proj.weight")
        w.add_tensor(f"L{l}.moe.sh_gu", torch.cat([sh_g, sh_u], dim=0))
        w.add_tensor(f"L{l}.moe.sh_down", get(f"{lp}.mlp.shared_expert.down_proj.weight"))
        w.add_tensor(f"L{l}.moe.sh_gate", get(f"{lp}.mlp.shared_expert_gate.weight"))

        # Contiguous 256-expert NVFP4 banks
        # Stack gate[512] + up[512] -> [256, 1024, 1024] U8, scales [256, 1024, 128] F8_E4M3, s2 [256, 2] F32
        gu_w  = torch.empty((256, 1024, 1024), dtype=torch.uint8)
        gu_s  = torch.empty((256, 1024, 128),  dtype=torch.float8_e4m3fn)
        gu_s2 = torch.empty((256, 2),          dtype=torch.float32)
        dn_w  = torch.empty((256, 2048, 256),  dtype=torch.uint8)
        dn_s  = torch.empty((256, 2048, 32),   dtype=torch.float8_e4m3fn)
        dn_s2 = torch.empty((256,),            dtype=torch.float32)
        for e in range(256):
            ep = f"{lp}.mlp.experts.{e}"
            gu_w[e, :512]  = get(f"{ep}.gate_proj.weight")
            gu_w[e, 512:]  = get(f"{ep}.up_proj.weight")
            gu_s[e, :512]  = get(f"{ep}.gate_proj.weight_scale")
            gu_s[e, 512:]  = get(f"{ep}.up_proj.weight_scale")
            gu_s2[e, 0]    = get(f"{ep}.gate_proj.weight_scale_2").item()
            gu_s2[e, 1]    = get(f"{ep}.up_proj.weight_scale_2").item()
            dn_w[e]        = get(f"{ep}.down_proj.weight")
            dn_s[e]        = get(f"{ep}.down_proj.weight_scale")
            dn_s2[e]       = get(f"{ep}.down_proj.weight_scale_2").item()
        w.add_tensor(f"L{l}.moe.gu_w",  gu_w)
        w.add_tensor(f"L{l}.moe.gu_s",  gu_s)
        w.add_tensor(f"L{l}.moe.gu_s2", gu_s2)
        w.add_tensor(f"L{l}.moe.dn_w",  dn_w)
        w.add_tensor(f"L{l}.moe.dn_s",  dn_s)
        w.add_tensor(f"L{l}.moe.dn_s2", dn_s2)

        if (l + 1) % 8 == 0:
            print(f"  Packed layers 0..{l} ({time.perf_counter()-t0:.1f}s)", flush=True)

    w.finalize()
    print(f"Target packing done in {time.perf_counter()-t0:.1f}s", flush=True)


def pack_dflash2(dflash_dir: str, out_path: str):
    t0 = time.perf_counter()
    f = safe_open(f"{dflash_dir}/model.safetensors", framework="pt", device="cpu")
    w = Q4BWriter(out_path)

    # Context projection & selector
    fc = f.get_tensor("fc.weight")
    w.add_tensor("fc.bf16", fc)
    fc_q, fc_s = quantize_rowwise_fp8(fc)
    w.add_tensor("fc.fp8_w", fc_q)
    w.add_tensor("fc.fp8_s", fc_s)
    w.add_tensor("hidden_norm", f.get_tensor("hidden_norm.weight"))
    w.add_tensor("norm", f.get_tensor("norm.weight"))

    w.add_tensor("sel.hproj", f.get_tensor("candidate_selector.hidden_projection.weight"))
    w.add_tensor("sel.pred_cb", f.get_tensor("candidate_selector.predecessor_codebook"))
    w.add_tensor("sel.succ_cb", f.get_tensor("candidate_selector.successor_codebook"))

    for l in range(5):
        lp = f"layers.{l}"
        w.add_tensor(f"D{l}.in_norm",   f.get_tensor(f"{lp}.input_layernorm.weight"))
        w.add_tensor(f"D{l}.post_norm", f.get_tensor(f"{lp}.post_attention_layernorm.weight"))
        w.add_tensor(f"D{l}.q_norm",    f.get_tensor(f"{lp}.self_attn.q_norm.weight"))
        w.add_tensor(f"D{l}.k_norm",    f.get_tensor(f"{lp}.self_attn.k_norm.weight"))

        # Fused QKV [2560, 2048] + O [2048, 2048] (both BF16 and FP8 for speed comparison!)
        qkv = torch.cat([
            f.get_tensor(f"{lp}.self_attn.q_proj.weight"),
            f.get_tensor(f"{lp}.self_attn.k_proj.weight"),
            f.get_tensor(f"{lp}.self_attn.v_proj.weight"),
        ], dim=0)
        o_w = f.get_tensor(f"{lp}.self_attn.o_proj.weight")
        gu  = torch.cat([
            f.get_tensor(f"{lp}.mlp.gate_proj.weight"),
            f.get_tensor(f"{lp}.mlp.up_proj.weight"),
        ], dim=0)
        dn  = f.get_tensor(f"{lp}.mlp.down_proj.weight")

        for tag, mat in [("qkv", qkv), ("o", o_w), ("gu", gu), ("dn", dn)]:
            w.add_tensor(f"D{l}.{tag}.bf16", mat)
            mq, ms = quantize_rowwise_fp8(mat)
            w.add_tensor(f"D{l}.{tag}.fp8_w", mq)
            w.add_tensor(f"D{l}.{tag}.fp8_s", ms)

        w.add_tensor(f"D{l}.aconv.base", f.get_tensor(f"{lp}.attention_conv.base_kernel"))
        w.add_tensor(f"D{l}.aconv.proj", f.get_tensor(f"{lp}.attention_conv.kernel_projection.weight"))
        w.add_tensor(f"D{l}.mconv.base", f.get_tensor(f"{lp}.mlp_conv.base_kernel"))
        w.add_tensor(f"D{l}.mconv.proj", f.get_tensor(f"{lp}.mlp_conv.kernel_projection.weight"))

    w.finalize()
    print(f"DFlash2 packing done in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pack Qwen4-35B-A3B NVFP4 + DFlash2 into flat .q4b files.")
    ap.add_argument("--model-dir",  default="/root/models/qwen4_nvfp4")
    ap.add_argument("--dflash-dir", default="/root/models/dflash2")
    ap.add_argument("--out-gpu",    default="/root/models/qwen4_gpu.q4b")
    ap.add_argument("--out-dflash", default="/root/models/dflash2.q4b")
    ap.add_argument("--threads",    type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    pack_dflash2(args.dflash_dir, args.out_dflash)
    pack_target(args.model_dir, args.out_gpu)
