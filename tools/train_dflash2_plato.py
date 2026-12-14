#!/usr/bin/env python3
"""
Local PyTorch ROCm BF16 Fine-Tuner for Qwen4-35B-A3B DFlash2 Drafter on Plato-v4.
Matches csrc/kernels_dflash2.cuh + RadixArk/Qwen4-35B-A3B-Dflash2 bit-for-bit.
"""
import argparse
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_gguf_iq import pack_dflash2_iq

Q4IQ_MAGIC = 0x31514934514E434E
TAPS_MAGIC = 0x54503451  # "Q4PT"
DF_MASK_TOKEN_ID = 248077
ROPE_THETA = 10_000_000.0
RMS_NORM_EPS = 1e-6
SLIDING_WIN = 2048


def dequant_q6_k_chunk(raw_bytes: bytes, n_elems: int) -> np.ndarray:
    """Vectorized GGML Q6_K -> float32 dequantizer (210 B per 256 elems)."""
    n_blk = n_elems // 256
    b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blk, 210)
    ql = b[:, 0:128]
    qh = b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(n_blk, 1)

    out = np.empty((n_blk, 256), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = sc[:, half * 8 : (half + 1) * 8]
        q1 = ((ql_h[:, 0:32] & 0xF) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0xF) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
        base = half * 128
        for i, qv in enumerate((q1, q2, q3, q4)):
            s0 = d * sc_h[:, 2 * i : 2 * i + 1]
            s1 = d * sc_h[:, 2 * i + 1 : 2 * i + 2]
            out[:, base + i * 32 : base + i * 32 + 16] = s0 * qv[:, 0:16].astype(np.float32)
            out[:, base + i * 32 + 16 : base + i * 32 + 32] = s1 * qv[:, 16:32].astype(np.float32)
    return out.reshape(n_elems)


def load_embed_and_lmhead_from_q4iq(q4iq_path: str):
    """Load exact Plato-v4 embed_tokens (BF16) and lm_head (Q6_K->BF16) onto CPU."""
    with open(q4iq_path, "rb") as f:
        magic, ver, nt, ds, ts = struct.unpack("<QIIQQ", f.read(32))
        assert magic == Q4IQ_MAGIC
        entries = {}
        for _ in range(nt):
            raw = f.read(184)
            name = raw[:128].split(b"\x00", 1)[0].decode("ascii")
            off, nb, gt, nd, s0, s1, s2, s3 = struct.unpack("<QQII4q", raw[128:])
            entries[name] = (off, nb, gt, [s0, s1, s2, s3][:nd])

        # embed_tokens (BF16 [248320, 2048])
        off, nb, gt, shape = entries["embed_tokens"]
        assert gt == 30, f"Expected BF16 embed_tokens, got {gt}"
        f.seek(off)
        emb_u16 = np.frombuffer(f.read(nb), dtype=np.uint16).copy()
        embed_w = torch.from_numpy(emb_u16).view(torch.bfloat16).reshape(shape)

        # lm_head (Q6_K [248320, 2048]) -> chunked BF16
        off, nb, gt, shape = entries["lm_head"]
        assert gt == 14, f"Expected Q6_K lm_head, got {gt}"
        rows, cols = shape
        row_bytes = (cols // 256) * 210
        lm_w = torch.empty((rows, cols), dtype=torch.bfloat16)
        f.seek(off)
        step = 4096
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            raw = f.read((r1 - r0) * row_bytes)
            f32 = dequant_q6_k_chunk(raw, (r1 - r0) * cols).reshape(r1 - r0, cols)
            lm_w[r0:r1] = torch.from_numpy(f32).to(torch.bfloat16)
    return embed_w, lm_w


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_NORM_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """x: [..., H, 128], positions: [...] int/long -> Neox RoPE (theta=1e7)."""
    half = 64
    pair = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = 1.0 / (ROPE_THETA ** (2.0 * pair / 128.0))
    ang = positions.to(torch.float64).unsqueeze(-1) * inv_freq  # [..., 64]
    cs = torch.cos(ang).to(torch.float32).unsqueeze(-2)  # [..., 1, 64]
    sn = torch.sin(ang).to(torch.float32).unsqueeze(-2)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cs - x2 * sn, x2 * cs + x1 * sn], dim=-1)
    return out.to(x.dtype)


def grouped_conv_2tap(x: torch.Tensor, coeffs: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
    """
    Exact match to k_dflash_grouped_conv:
      x:      [K, 8, 2048]
      coeffs: [K, 8, 512] -> [K, 8, 2(side), 2(tap), 128(group)]
      base:   [2, 2, 2048]
    """
    K, B, D = x.shape
    c = coeffs.view(K, B, 2, 2, 128)[:, :, side]  # [K, 8, 2, 128]
    c = c.repeat_interleave(16, dim=-1)            # [K, 8, 2, 2048]
    c0 = base[side, 0].view(1, 1, D) + c[:, :, 0]
    c1 = base[side, 1].view(1, 1, D) + c[:, :, 1]
    out = c0 * x
    x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))     # zero at pos_in_blk == 0
    out = out + c1 * x_prev
    return out


class DFlash2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm_weight = nn.Parameter(torch.empty(2048, dtype=torch.bfloat16))
        self.post_attention_layernorm_weight = nn.Parameter(torch.empty(2048, dtype=torch.bfloat16))
        self.q_norm_weight = nn.Parameter(torch.empty(128, dtype=torch.bfloat16))
        self.k_norm_weight = nn.Parameter(torch.empty(128, dtype=torch.bfloat16))
        self.q_proj = nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(2048, 256, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(2048, 256, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16)
        self.gate_proj = nn.Linear(2048, 6144, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(2048, 6144, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(6144, 2048, bias=False, dtype=torch.bfloat16)
        self.aconv_base = nn.Parameter(torch.empty(2, 2, 2048, dtype=torch.bfloat16))
        self.aconv_proj = nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16)
        self.mconv_base = nn.Parameter(torch.empty(2, 2, 2048, dtype=torch.bfloat16))
        self.mconv_proj = nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16)

    def forward_blocks(
        self,
        x: torch.Tensor,          # [K, 8, 2048]
        ctx_h: torch.Tensor,      # [L, 2048]
        ctx_pos: torch.Tensor,    # [L]
        anchors: torch.Tensor,    # [K]
    ) -> torch.Tensor:
        K, B, _ = x.shape
        L = ctx_h.shape[0]
        device = x.device

        # Context K/V (computed once for all K blocks in this sequence!)
        k_ctx = self.k_proj(ctx_h).view(L, 2, 128)
        v_ctx = self.v_proj(ctx_h).view(L, 2, 128)
        k_ctx = apply_neox_rope(rms_norm(k_ctx, self.k_norm_weight), ctx_pos)  # [L, 2, 128]

        # Attention branch
        xn = rms_norm(x, self.input_layernorm_weight)
        acoeffs = self.aconv_proj(xn)
        c1 = grouped_conv_2tap(xn, acoeffs, self.aconv_base, side=0)

        q = self.q_proj(c1).view(K, B, 16, 128)
        k_blk = self.k_proj(c1).view(K, B, 2, 128)
        v_blk = self.v_proj(c1).view(K, B, 2, 128)

        blk_pos = anchors.unsqueeze(1) + torch.arange(B, device=device).unsqueeze(0)  # [K, 8]
        q = apply_neox_rope(rms_norm(q, self.q_norm_weight), blk_pos)         # [K, 8, 16, 128]
        k_blk = apply_neox_rope(rms_norm(k_blk, self.k_norm_weight), blk_pos) # [K, 8, 2, 128]

        # Expand GQA 2 -> 16 KV heads
        k_ctx_e = k_ctx.unsqueeze(0).expand(K, L, 2, 128)
        v_ctx_e = v_ctx.unsqueeze(0).expand(K, L, 2, 128)
        k_all = torch.cat([k_ctx_e, k_blk], dim=1).repeat_interleave(8, dim=2).transpose(1, 2)  # [K, 16, L+8, 128]
        v_all = torch.cat([v_ctx_e, v_blk], dim=1).repeat_interleave(8, dim=2).transpose(1, 2)  # [K, 16, L+8, 128]
        q_t = q.transpose(1, 2)  # [K, 16, 8, 128]

        # Build exact causal + sliding-window mask [K, 1, 8, L+8]
        # Context slot j is valid for block k, offset b iff: (ctx_pos[j] < anchors[k]) AND (ctx_pos[j] >= anchors[k] + b - SLIDING_WIN + 1)
        b_idx = torch.arange(B, device=device).view(1, B, 1)
        anc = anchors.view(K, 1, 1)
        cpos = ctx_pos.view(1, 1, L)
        win_start = (anc + b_idx) - SLIDING_WIN + 1
        ctx_mask = (cpos < anc) & (cpos >= win_start)  # [K, 8, L]
        blk_mask = torch.tril(torch.ones(B, B, device=device, dtype=torch.bool)).unsqueeze(0).expand(K, B, B)
        attn_mask = torch.cat([ctx_mask, blk_mask], dim=-1).unsqueeze(1)  # [K, 1, 8, L+8]

        attn_out = F.scaled_dot_product_attention(q_t, k_all, v_all, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(K, B, 2048)

        o_out = self.o_proj(attn_out)
        c2 = grouped_conv_2tap(o_out, acoeffs, self.aconv_base, side=1)
        x = x + c2

        # MLP branch
        xn = rms_norm(x, self.post_attention_layernorm_weight)
        mcoeffs = self.mconv_proj(xn)
        mc1 = grouped_conv_2tap(xn, mcoeffs, self.mconv_base, side=0)
        mlp_out = self.down_proj(F.silu(self.gate_proj(mc1)) * self.up_proj(mc1))
        mc2 = grouped_conv_2tap(mlp_out, mcoeffs, self.mconv_base, side=1)
        x = x + mc2
        return x


class DFlash2DraftModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10240, 2048, bias=False, dtype=torch.bfloat16)
        self.hidden_norm_weight = nn.Parameter(torch.empty(2048, dtype=torch.bfloat16))
        self.norm_weight = nn.Parameter(torch.empty(2048, dtype=torch.bfloat16))
        self.sel_hproj = nn.Linear(2048, 256, bias=False, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([DFlash2Layer() for _ in range(5)])

    def load_safetensors(self, st_path: str):
        with safe_open(st_path, framework="pt", device="cpu") as f:
            self.fc.weight.data.copy_(f.get_tensor("fc.weight"))
            self.hidden_norm_weight.data.copy_(f.get_tensor("hidden_norm.weight"))
            self.norm_weight.data.copy_(f.get_tensor("norm.weight"))
            self.sel_hproj.weight.data.copy_(f.get_tensor("candidate_selector.hidden_projection.weight"))
            pred_cb = f.get_tensor("candidate_selector.predecessor_codebook").to(torch.bfloat16)
            succ_cb = f.get_tensor("candidate_selector.successor_codebook").to(torch.bfloat16)
            for l, layer in enumerate(self.layers):
                lp = f"layers.{l}"
                layer.input_layernorm_weight.data.copy_(f.get_tensor(f"{lp}.input_layernorm.weight"))
                layer.post_attention_layernorm_weight.data.copy_(f.get_tensor(f"{lp}.post_attention_layernorm.weight"))
                layer.q_norm_weight.data.copy_(f.get_tensor(f"{lp}.self_attn.q_norm.weight"))
                layer.k_norm_weight.data.copy_(f.get_tensor(f"{lp}.self_attn.k_norm.weight"))
                layer.q_proj.weight.data.copy_(f.get_tensor(f"{lp}.self_attn.q_proj.weight"))
                layer.k_proj.weight.data.copy_(f.get_tensor(f"{lp}.self_attn.k_proj.weight"))
                layer.v_proj.weight.data.copy_(f.get_tensor(f"{lp}.self_attn.v_proj.weight"))
                layer.o_proj.weight.data.copy_(f.get_tensor(f"{lp}.self_attn.o_proj.weight"))
                layer.gate_proj.weight.data.copy_(f.get_tensor(f"{lp}.mlp.gate_proj.weight"))
                layer.up_proj.weight.data.copy_(f.get_tensor(f"{lp}.mlp.up_proj.weight"))
                layer.down_proj.weight.data.copy_(f.get_tensor(f"{lp}.mlp.down_proj.weight"))
                layer.aconv_base.data.copy_(f.get_tensor(f"{lp}.attention_conv.base_kernel"))
                layer.aconv_proj.weight.data.copy_(f.get_tensor(f"{lp}.attention_conv.kernel_projection.weight"))
                layer.mconv_base.data.copy_(f.get_tensor(f"{lp}.mlp_conv.base_kernel"))
                layer.mconv_proj.weight.data.copy_(f.get_tensor(f"{lp}.mlp_conv.kernel_projection.weight"))
        return pred_cb, succ_cb

    def save_safetensors(self, st_path: str, pred_cb: torch.Tensor, succ_cb: torch.Tensor):
        sd = {
            "fc.weight": self.fc.weight.detach().cpu().to(torch.bfloat16),
            "hidden_norm.weight": self.hidden_norm_weight.detach().cpu().to(torch.bfloat16),
            "norm.weight": self.norm_weight.detach().cpu().to(torch.bfloat16),
            "candidate_selector.hidden_projection.weight": self.sel_hproj.weight.detach().cpu().to(torch.bfloat16),
            "candidate_selector.predecessor_codebook": pred_cb.detach().cpu().to(torch.bfloat16),
            "candidate_selector.successor_codebook": succ_cb.detach().cpu().to(torch.bfloat16),
        }
        for l, layer in enumerate(self.layers):
            lp = f"layers.{l}"
            sd[f"{lp}.input_layernorm.weight"] = layer.input_layernorm_weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.post_attention_layernorm.weight"] = layer.post_attention_layernorm_weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.self_attn.q_norm.weight"] = layer.q_norm_weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.self_attn.k_norm.weight"] = layer.k_norm_weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.self_attn.q_proj.weight"] = layer.q_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.self_attn.k_proj.weight"] = layer.k_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.self_attn.v_proj.weight"] = layer.v_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.self_attn.o_proj.weight"] = layer.o_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.mlp.gate_proj.weight"] = layer.gate_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.mlp.up_proj.weight"] = layer.up_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.mlp.down_proj.weight"] = layer.down_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.attention_conv.base_kernel"] = layer.aconv_base.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.attention_conv.kernel_projection.weight"] = layer.aconv_proj.weight.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.mlp_conv.base_kernel"] = layer.mconv_base.detach().cpu().to(torch.bfloat16)
            sd[f"{lp}.mlp_conv.kernel_projection.weight"] = layer.mconv_proj.weight.detach().cpu().to(torch.bfloat16)
        save_file(sd, st_path)

    def forward_blocks(
        self,
        taps: torch.Tensor,       # [L, 10240] BF16
        anchor_ids: torch.Tensor, # [K] long
        anchors: torch.Tensor,    # [K] long
        embed_w: torch.Tensor,    # [V, 2048] BF16
    ) -> torch.Tensor:
        L = taps.shape[0]
        K = anchors.shape[0]
        device = taps.device
        ctx_h = rms_norm(self.fc(taps), self.hidden_norm_weight)
        ctx_pos = torch.arange(L, device=device)

        blk_ids = torch.full((K, 8), DF_MASK_TOKEN_ID, device=device, dtype=torch.long)
        blk_ids[:, 0] = anchor_ids
        x = F.embedding(blk_ids, embed_w)  # [K, 8, 2048]

        for layer in self.layers:
            x = layer.forward_blocks(x, ctx_h, ctx_pos, anchors)
        return rms_norm(x, self.norm_weight)  # [K, 8, 2048]


def load_taps_dataset(path: str):
    seqs = []
    with open(path, "rb") as f:
        magic, nseq = struct.unpack("<II", f.read(8))
        assert magic == TAPS_MAGIC, f"Bad taps magic: {hex(magic)}"
        for _ in range(nseq):
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            plen, tlen = struct.unpack("<ii", hdr)
            ids = np.frombuffer(f.read(tlen * 4), dtype=np.int32).copy()
            taps_u16 = np.frombuffer(f.read(tlen * 10240 * 2), dtype=np.uint16).copy()
            if tlen >= plen + 12:
                seqs.append((plen, ids, taps_u16.reshape(tlen, 10240)))
    return seqs


@torch.no_grad()
def evaluate_accept(model, val_seqs, embed_w, lm_w, pred_cb_cpu, succ_cb_cpu, device):
    model.eval()
    slot_hits = np.zeros(7, dtype=np.int64)
    total_blocks = 0
    total_accept = 0
    total_accept_sel = 0

    for plen, ids_np, taps_u16 in val_seqs:
        L = len(ids_np)
        # Stride 8 across generated region
        ancs = list(range(plen, L - 8, 8))
        if not ancs:
            continue
        taps = torch.from_numpy(taps_u16).view(torch.bfloat16).to(device)
        ids = torch.from_numpy(ids_np.astype(np.int64)).to(device)
        anchors = torch.tensor(ancs, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_blocks(taps, ids[anchors], anchors, embed_w)  # [K, 8, 2048]
            h_slots = h[:, 1:8, :]  # [K, 7, 2048]
            logits = torch.matmul(h_slots, lm_w.T)  # [K, 7, V]
            hproj_gpu = model.sel_hproj(h_slots)

        # Unary greedy + CandidateSelector top-16 greedy walk
        topv, topi = torch.topk(logits, 16, dim=-1)  # [K, 7, 16]
        hproj = hproj_gpu.float().cpu()  # [K, 7, 256]
        topv_c = topv.float().cpu()
        topi_c = topi.cpu()
        targets = torch.stack([ids[anchors + s] for s in range(1, 8)], dim=1).cpu()  # [K, 7]
        anc_ids_c = ids[anchors].cpu()

        for k in range(len(ancs)):
            # Unary accept
            acc_u = 1
            for s in range(7):
                pred_u = int(topi_c[k, s, 0])
                gt = int(targets[k, s])
                if pred_u == gt:
                    slot_hits[s] += 1
                    if acc_u == s + 1:
                        acc_u += 1
            total_accept += acc_u

            # Selector accept (exact match to k_dflash2_selector_greedy!)
            cur_pred = int(anc_ids_c[k])
            acc_s = 1
            for s in range(7):
                pvec = pred_cb_cpu[cur_pred].float() * hproj[k, s]  # [256]
                cids = topi_c[k, s]  # [16]
                svecs = succ_cb_cpu[cids].float()  # [16, 256]
                sc = topv_c[k, s] + (svecs @ pvec)
                chosen = int(cids[int(torch.argmax(sc))])
                cur_pred = chosen
                if chosen == int(targets[k, s]) and acc_s == s + 1:
                    acc_s += 1
            total_accept_sel += acc_s
            total_blocks += 1

    model.train()
    slot_acc = slot_hits / max(1, total_blocks)
    return total_accept / max(1, total_blocks), total_accept_sel / max(1, total_blocks), slot_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taps", required=True)
    ap.add_argument("--q4iq", required=True, help="plato_v4 .q4iq for embed_tokens + lm_head")
    ap.add_argument("--dflash-bf16", required=True, help="RadixArk/Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--blocks-per-seq", type=int, default=28)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--fc-lr-mult", type=float, default=3.0)
    ap.add_argument("--anchor-wd", type=float, default=2e-3)
    ap.add_argument("--sel-weight", type=float, default=0.0)
    ap.add_argument("--val-stride", type=int, default=6)
    ap.add_argument("--fc-only", action="store_true", help="Train only fc + hidden_norm + norm (zero backbone drift)")
    ap.add_argument("--lora-rank", type=int, default=0, help="If >0, freeze backbone and train fc+norms+LoRA adapters on layers")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(42)
    np.random.seed(42)

    print("Loading Plato-v4 embed_tokens + lm_head from", args.q4iq, flush=True)
    embed_w, lm_w = load_embed_and_lmhead_from_q4iq(args.q4iq)
    embed_w = embed_w.to(device)
    lm_w = lm_w.to(device)
    print(f"Loaded embed_w {tuple(embed_w.shape)} & lm_w {tuple(lm_w.shape)} on GPU", flush=True)

    print("Loading taps dataset:", args.taps, flush=True)
    seqs = load_taps_dataset(args.taps)
    print(f"Loaded {len(seqs)} sequences (total tokens={sum(len(s[1]) for s in seqs):,})", flush=True)
    # Stratified split across all domains (coding, embedded, systems, JSON, math, refactor, prose)
    val_seqs = [s for i, s in enumerate(seqs) if (i % args.val_stride) == 0]
    train_seqs = [s for i, s in enumerate(seqs) if (i % args.val_stride) != 0]
    print(f"Stratified split: train={len(train_seqs)} seqs, val={len(val_seqs)} seqs", flush=True)

    model = DFlash2DraftModel().to(device)
    pred_cb_cpu, succ_cb_cpu = model.load_safetensors(os.path.join(args.dflash_bf16, "model.safetensors"))
    print(f"Loaded BF16 DFlash2 ({sum(p.numel() for p in model.parameters())/1e6:.1f}M trainable params)", flush=True)

    # Keep FP32 master weights & snapshot pretrained W_init for anchor regularization
    model.float()
    init_params = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Baseline eval (Epoch 0)
    u0, s0, sa0 = evaluate_accept(model, val_seqs, embed_w, lm_w, pred_cb_cpu, succ_cb_cpu, device)
    print(f"[Epoch 0 BASELINE] val_unary_accept={u0:.3f} | val_selector_accept={s0:.3f} | slots={[round(float(x),3) for x in sa0]}", flush=True)

    # Position weights prioritizing earlier slots in block-8
    slot_w = torch.tensor([1.0, 0.85, 0.72, 0.60, 0.50, 0.42, 0.35], device=device, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()

    fast_params, slow_params = [], []
    if args.fc_only:
        for n, p in model.named_parameters():
            if n.startswith(("fc.", "hidden_norm", "norm")):
                p.requires_grad_(True)
                fast_params.append(p)
            else:
                p.requires_grad_(False)
        print(f"fc-only mode: {sum(p.numel() for p in fast_params)/1e6:.2f}M trainable params", flush=True)
        optimizer = torch.optim.AdamW(fast_params, lr=args.lr * args.fc_lr_mult, betas=(0.9, 0.95), weight_decay=0.0)
    else:
        for n, p in model.named_parameters():
            if n.startswith("sel_hproj.") and args.sel_weight == 0.0:
                p.requires_grad_(False)
            elif n.startswith(("fc.", "hidden_norm", "norm", "sel_hproj.")):
                fast_params.append(p)
            else:
                slow_params.append(p)
        optimizer = torch.optim.AdamW(
            [
                {"params": fast_params, "lr": args.lr * args.fc_lr_mult},
                {"params": slow_params, "lr": args.lr},
            ],
            betas=(0.9, 0.95),
            weight_decay=0.0,
        )
    steps_per_ep = max(1, math.ceil(len(train_seqs) / args.grad_accum))
    total_steps = args.epochs * steps_per_ep
    warmup = max(4, total_steps // 10)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_sel = s0
    best_st = os.path.join(args.out_dir, "model.safetensors")
    model.save_safetensors(best_st, pred_cb_cpu, succ_cb_cpu)

    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        perm = np.random.permutation(len(train_seqs))
        ep_loss = 0.0
        ep_cnt = 0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0
        for ii, idx in enumerate(perm):
            plen, ids_np, taps_u16 = train_seqs[idx]
            L = len(ids_np)
            lo = max(4, plen - 2)
            hi = L - 8
            if hi <= lo:
                continue
            K = min(args.blocks_per_seq, hi - lo)
            ancs = np.sort(np.random.choice(np.arange(lo, hi), size=K, replace=False))

            taps = torch.from_numpy(taps_u16).view(torch.bfloat16).to(device)
            ids = torch.from_numpy(ids_np.astype(np.int64)).to(device)
            anchors = torch.from_numpy(ancs.astype(np.int64)).to(device)
            targets = torch.stack([ids[anchors + s] for s in range(1, 8)], dim=1)  # [K, 7]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_blocks(taps, ids[anchors], anchors, embed_w)  # [K, 8, 2048]
                h_slots = h[:, 1:8, :]  # [K, 7, 2048]
                logits = torch.matmul(h_slots, lm_w.T)  # [K, 7, V]

            ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            ce = ce.view(K, 7)
            loss_unary = (ce * slot_w.view(1, 7)).sum(dim=1).mean()

            loss_sel = torch.tensor(0.0, device=device)
            if args.sel_weight > 0.0:
                with torch.no_grad():
                    topv, topi = torch.topk(logits.detach(), 15, dim=-1)
                    gt_v = logits.detach().gather(-1, targets.unsqueeze(-1))
                    cids = torch.cat([targets.unsqueeze(-1), topi], dim=-1)
                    cv = torch.cat([gt_v, topv], dim=-1).float()
                    pred_ids = torch.stack([ids[anchors + s] for s in range(0, 7)], dim=1)
                    p_cb = pred_cb_cpu[pred_ids.cpu()].to(device, dtype=torch.float32)
                    s_cb = succ_cb_cpu[cids.cpu()].to(device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hp = model.sel_hproj(h_slots).float()
                ph = p_cb * hp
                pair = torch.einsum("ksd,kscd->ksc", ph, s_cb)
                sel_logits = cv + pair
                sel_ce = F.cross_entropy(sel_logits.reshape(-1, 16), torch.zeros(K * 7, device=device, dtype=torch.long), reduction="none").view(K, 7)
                loss_sel = (sel_ce * slot_w.view(1, 7)).sum(dim=1).mean()

            loss = (loss_unary + args.sel_weight * loss_sel) / float(args.grad_accum)
            loss.backward()
            ep_loss += float((loss_unary + args.sel_weight * loss_sel).item())
            ep_cnt += 1
            accum_cnt += 1

            if accum_cnt >= args.grad_accum or (ii + 1) == len(perm):
                if args.anchor_wd > 0.0:
                    # Anchor L2 pull toward pretrained W_init (prevents forgetting!)
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if p.grad is not None:
                                p.grad.add_(p.data - init_params[n], alpha=args.anchor_wd)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0

        # Eval under BF16 autocast (keeps FP32 master weights intact!)
        u_acc, s_acc, sa = evaluate_accept(model, val_seqs, embed_w, lm_w, pred_cb_cpu, succ_cb_cpu, device)
        dt = time.perf_counter() - t_start
        print(
            f"[Epoch {ep}/{args.epochs} | {dt:.0f}s] loss={ep_loss/max(1,ep_cnt):.4f} "
            f"| val_unary_accept={u_acc:.3f} | val_selector_accept={s_acc:.3f} "
            f"| slots={[round(float(x),3) for x in sa]}",
            flush=True,
        )
        if s_acc > best_sel:
            best_sel = s_acc
            model.save_safetensors(best_st, pred_cb_cpu, succ_cb_cpu)
            print(f"  -> Saved new best checkpoint (val_selector_accept={best_sel:.3f})", flush=True)

    # Pack best checkpoint to Q4_0 and Q8_0 .q4iq!
    q4_out = os.path.join(args.out_dir, "dflash2_plato_v4_q4.q4iq")
    q8_out = os.path.join(args.out_dir, "dflash2_plato_v4_q8.q4iq")
    print(f"Packing best checkpoint ({best_sel:.3f} val accept) -> Q4_0 & Q8_0 .q4iq...", flush=True)
    pack_dflash2_iq(args.out_dir, q4_out, use_q8=False)
    pack_dflash2_iq(args.out_dir, q8_out, use_q8=True)
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
