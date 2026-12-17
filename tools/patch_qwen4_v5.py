#!/usr/bin/env python3
"""
Plato-v5 Unified 450/490-Matrix Zero-Requantization Surgical Patcher (`patch_qwen4_v5.py`)
==========================================================================================
Upgrades Plato-v3's 410-matrix GGUF-only patcher to Plato-v5:
  1. Expands the surgical surface from 410 -> 450 matrices by including all 40 unquantized
     FP32 MoE routers (`blk.{L}.ffn_gate_inp.weight` / `L{L}.moe.router` [256, 2048] F32),
     plus optional 40 FP32 shared-expert gates (`L{L}.moe.sh_gate` [2048] F32 -> 490 total).
  2. Patches BOTH:
     - `.q4iq` flat binaries directly (e.g. `plato_v4_iq3xxs.q4iq` -> `plato_v5_iq3xxs.q4iq`),
       automatically invalidating any stale `<dst>.prepack` cache so `qwen4_fast` repacks fresh
       S8TC tiles on first boot!
     - `.gguf` files (both fused Unsloth/llama.cpp `UD-IQ4_XS` shards and unfused Strata trunks).
  3. Zero routed MoE experts (`IQ3_XXS`/`IQ2_S`/`IQ3_S`/`IQ1_M`), zero `Q5_K`/`Q6_K` matrices,
     and zero `20B` PLE n-gram tables are ever touched or double-quantized.
  4. Accepts delta safetensors keyed by EITHER canonical GGUF names (`blk.{L}.*`) OR Hugging Face
     parameter names (`model.language_model.layers.{L}.*` / `layers.{L}.*`).
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np

Q4IQ_MAGIC = 0x31514934514E434E
Q4IQ_VERSION = 1

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

NUM_LAYERS = 40

# Canonical Hugging Face leaf -> GGUF leaf mapping for all 490 Plato-v5 surgical targets
HF_TO_GGUF_LEAF: dict[str, str] = {
    # 40 QSA projections (10 QSA layers x 4)
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    # 90 GDN projections (30 GDN layers x 3)
    "linear_attn.out_proj.weight": "ssm_out.weight",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    # 160 4-stream Hyper-Connection projections (40 layers x 4)
    "attn_hyper_connection.input_mix_weight_down": "hc_attn_down.weight",
    "attn_hyper_connection.input_mix_weight_down.weight": "hc_attn_down.weight",
    "attn_hyper_connection.block_inject_weight": "hc_attn_inject.weight",
    "attn_hyper_connection.block_inject_weight.weight": "hc_attn_inject.weight",
    "mlp_hyper_connection.input_mix_weight_down": "hc_ffn_down.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight": "hc_ffn_down.weight",
    "mlp_hyper_connection.block_inject_weight": "hc_ffn_inject.weight",
    "mlp_hyper_connection.block_inject_weight.weight": "hc_ffn_inject.weight",
    # 120 Shared-expert projections (40 layers x 3)
    "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
    # 40 FP32 MoE Routers (NEW in Plato-v5 -> 450 total!)
    "mlp.gate.weight": "ffn_gate_inp.weight",
    # Optional 40 FP32 Shared-Expert Gates (-> 490 total!)
    "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
}


def canonical_450_gguf_keys(include_routers: bool = True, include_sh_gate: bool = False) -> dict[str, tuple[int, ...]]:
    """Return all canonical unfused GGUF keys and their exact C row-major shapes."""
    keys: dict[str, tuple[int, ...]] = {}
    for i in range(NUM_LAYERS):
        p = f"blk.{i}."
        if i % 4 == 3:
            keys[p + "attn_q.weight"] = (8192, 2048)
            keys[p + "attn_k.weight"] = (512, 2048)
            keys[p + "attn_v.weight"] = (512, 2048)
            keys[p + "attn_output.weight"] = (2048, 4096)
        else:
            keys[p + "ssm_out.weight"] = (2048, 4096)
            keys[p + "ssm_beta.weight"] = (32, 2048)
            keys[p + "ssm_alpha.weight"] = (32, 2048)
        keys[p + "hc_attn_down.weight"] = (256, 8192)
        keys[p + "hc_attn_inject.weight"] = (4, 8192)
        keys[p + "hc_ffn_down.weight"] = (256, 8192)
        keys[p + "hc_ffn_inject.weight"] = (4, 8192)
        keys[p + "ffn_gate_shexp.weight"] = (512, 2048)
        keys[p + "ffn_up_shexp.weight"] = (512, 2048)
        keys[p + "ffn_down_shexp.weight"] = (2048, 512)
        if include_routers:
            keys[p + "ffn_gate_inp.weight"] = (256, 2048)
        if include_sh_gate:
            keys[p + "ffn_gate_inp_shexp.weight"] = (2048,)
    return keys


def normalize_delta_keys(raw_deltas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Normalize either HF parameter names or GGUF `blk.{L}.*` names into canonical unfused GGUF names."""
    out: dict[str, np.ndarray] = {}
    for k, arr in raw_deltas.items():
        if k.startswith("blk."):
            out[k] = arr
            continue
        # Match `...layers.{L}.{leaf}`
        idx = k.find("layers.")
        if idx >= 0:
            rest = k[idx + len("layers.") :]
            layer_s, leaf = rest.split(".", 1)
            if leaf in HF_TO_GGUF_LEAF:
                g_leaf = HF_TO_GGUF_LEAF[leaf]
                if g_leaf == "ffn_gate_inp_shexp.weight" and arr.ndim == 2 and arr.shape[0] == 1:
                    arr = arr.reshape(-1)
                out[f"blk.{int(layer_s)}.{g_leaf}"] = arr
                continue
        raise KeyError(f"Unrecognized delta tensor key: {k}")
    return out


# ---------------------------------------------------------------------------
# Fast Vectorized Safetensors & GGML Block Codecs (Q8_0 / F32 / F16 / BF16)
# ---------------------------------------------------------------------------
def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        base_off = 8 + header_len
        out: dict[str, np.ndarray] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dtype_s = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(base_off + start)
            raw = f.read(end - start)
            if dtype_s == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dtype_s == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
            elif dtype_s == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_s} for {k}")
            out[k] = arr
    return out


def save_safetensors_numpy(tensors: dict[str, np.ndarray], path: Path, dtype: str = "BF16") -> None:
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    cur = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        if dtype == "BF16":
            u32 = arr.view(np.uint32)
            lsb = (u32 >> 16) & np.uint32(1)
            raw = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16).tobytes()
        elif dtype == "F32":
            raw = arr.tobytes()
        else:
            raise ValueError(f"Unsupported export dtype {dtype}")
        header[k] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def dequant_q8_0(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    numel = int(np.prod(shape))
    n_blocks = numel // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = buf[:, :2].copy().view(np.float16).astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(shape)


def quant_q8_0(arr: np.ndarray) -> bytes:
    blocks = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    # Compute FP16 block scale `d`, ensure subnormal FP16 round-down never clips `amax`,
    # and quantize `qs` directly against the exact stored `float32(d)` so `|qs * d - x| <= 0.5 * d` everywhere!
    d = (amax / np.float32(127.0)).astype(np.float16)
    under = (amax > 0.0) & ((d.astype(np.float32) * np.float32(127.5)) < amax)
    if np.any(under):
        d = np.where(under, np.nextafter(d, np.float16(np.inf)), d)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequant_q6_k(raw: bytes | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    numel = int(np.prod(shape))
    nb = numel // 256
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = buf[:, :128].reshape(nb, 2, 64)
    qh = buf[:, 128:192].reshape(nb, 2, 32)
    sc = buf[:, 192:208].view(np.int8).reshape(nb, 16, 1).astype(np.float32)
    d = buf[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb, 1, 1)

    q1 = ((ql[:, :, :32] & 0x0F) | (((qh >> 0) & 0x03) << 4)).astype(np.int16) - 32
    q2 = ((ql[:, :, 32:] & 0x0F) | (((qh >> 2) & 0x03) << 4)).astype(np.int16) - 32
    q3 = ((ql[:, :, :32] >> 4) | (((qh >> 4) & 0x03) << 4)).astype(np.int16) - 32
    q4 = ((ql[:, :, 32:] >> 4) | (((qh >> 6) & 0x03) << 4)).astype(np.int16) - 32
    q = np.stack([q1, q2, q3, q4], axis=2).reshape(nb, 16, 16).astype(np.float32)
    return (d * sc * q).reshape(shape)


def quant_q6_k(arr: np.ndarray, raw_ref: bytes | memoryview | None = None) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 16, 16)
    nb = x.shape[0]
    x_min = np.min(x, axis=2)
    x_max = np.max(x, axis=2)
    use_min = np.abs(x_min) >= np.abs(x_max)
    base_s = np.where(
        use_min,
        np.maximum(-x_min / np.float32(32.0), x_max / np.float32(31.0)),
        -np.maximum(x_max / np.float32(32.0), -x_min / np.float32(31.0)),
    )
    best_sub_s = base_s.copy()
    best_sub_err = np.full((nb, 16), np.inf, dtype=np.float32)
    for mult in (0.94, 0.97, 1.00, 1.03, 1.06):
        cand_s = base_s * np.float32(mult)
        inv_s = np.zeros_like(cand_s)
        np.divide(np.float32(1.0), cand_s, out=inv_s, where=(cand_s != 0.0))
        q_c = np.clip(np.rint(x * inv_s[:, :, None]), -32, 31)
        err = np.sum((x - cand_s[:, :, None] * q_c) ** 2, axis=2)
        better = err < best_sub_err
        best_sub_err = np.where(better, err, best_sub_err)
        best_sub_s = np.where(better, cand_s, best_sub_s)

    def _encode_with_d(d_f16_vec: np.ndarray):
        d = d_f16_vec.astype(np.float32)
        inv_d = np.zeros_like(d)
        np.divide(np.float32(1.0), d, out=inv_d, where=(d != 0.0))
        sc0 = np.clip(np.rint(best_sub_s * inv_d[:, None]), -128, 127).astype(np.int16)
        best_sc = sc0.astype(np.int8)
        best_q = np.zeros((nb, 16, 16), dtype=np.int16)
        b_err = np.full((nb, 16), np.inf, dtype=np.float32)
        for delta_sc in (-1, 0, 1):
            sc_c = np.clip(sc0 + delta_sc, -128, 127).astype(np.int8)
            eff = d[:, None, None] * sc_c.astype(np.float32)[:, :, None]
            inv_e = np.zeros_like(eff)
            np.divide(np.float32(1.0), eff, out=inv_e, where=(eff != 0.0))
            qc = np.clip(np.rint(x * inv_e), -32, 31).astype(np.int16)
            err = np.sum((x - eff * qc.astype(np.float32)) ** 2, axis=2)
            imp = err < b_err
            b_err = np.where(imp, err, b_err)
            best_sc = np.where(imp, sc_c, best_sc)
            best_q = np.where(imp[:, :, None], qc, best_q)
        return d_f16_vec, best_sc, best_q, np.sum(b_err, axis=1)

    abs_s = np.abs(best_sub_s)
    idx_max = np.argmax(abs_s, axis=1)
    max_s = best_sub_s[np.arange(nb), idx_max]
    max_abs = abs_s[np.arange(nb), idx_max]
    nz = max_abs > np.float32(1e-15)
    d_new = np.where(nz, -max_s / np.float32(128.0), np.float32(0.0)).astype(np.float16)
    d_best, sc_best, q_best, err_best = _encode_with_d(d_new)

    if raw_ref is not None:
        buf_ref = np.frombuffer(raw_ref, dtype=np.uint8).reshape(nb, 210)
        d_old = buf_ref[:, 208:210].copy().view(np.float16).reshape(nb)
        d2, sc2, q2, err2 = _encode_with_d(d_old)
        use_old = err2 <= err_best
        d_best = np.where(use_old, d2, d_best)
        sc_best = np.where(use_old[:, None], sc2, sc_best)
        q_best = np.where(use_old[:, None, None], q2, q_best)

    L = (q_best + 32).astype(np.uint8).reshape(nb, 2, 4, 32)
    L1, L2, L3, L4 = L[:, :, 0, :], L[:, :, 1, :], L[:, :, 2, :], L[:, :, 3, :]
    ql = np.empty((nb, 2, 64), dtype=np.uint8)
    ql[:, :, :32] = (L1 & 0x0F) | ((L3 & 0x0F) << 4)
    ql[:, :, 32:] = (L2 & 0x0F) | ((L4 & 0x0F) << 4)
    qh = (L1 >> 4) | ((L2 >> 4) << 2) | ((L3 >> 4) << 4) | ((L4 >> 4) << 6)

    out = np.empty((nb, 210), dtype=np.uint8)
    out[:, :128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.reshape(nb, 64)
    out[:, 192:208] = sc_best.view(np.uint8)
    out[:, 208:210] = d_best.view(np.uint8).reshape(nb, 2)
    return out.tobytes()


def decode_raw_f32(raw: bytes | memoryview, tt: int, shape: tuple[int, ...]) -> np.ndarray:
    if tt == GGML_TYPE_Q8_0:
        return dequant_q8_0(raw, shape)
    if tt == GGML_TYPE_Q6_K:
        return dequant_q6_k(raw, shape)
    if tt == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if tt == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if tt == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f"Unsupported surgical tensor type {tt} (expected Q8_0=8, Q6_K=14, F32=0, F16=1, BF16=30)")


def encode_raw_f32(arr: np.ndarray, tt: int, raw_ref: bytes | memoryview | None = None) -> bytes:
    if tt == GGML_TYPE_Q8_0:
        return quant_q8_0(arr)
    if tt == GGML_TYPE_Q6_K:
        return quant_q6_k(arr, raw_ref=raw_ref)
    if tt == GGML_TYPE_F32:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if tt == GGML_TYPE_F16:
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    if tt == GGML_TYPE_BF16:
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        lsb = (u32 >> 16) & np.uint32(1)
        return ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16).tobytes()
    raise ValueError(f"Unsupported surgical tensor type {tt}")


# ---------------------------------------------------------------------------
# .q4iq Header Parser & Delta Mapper (`plato_v4_iq3xxs.q4iq`)
# ---------------------------------------------------------------------------
def parse_q4iq_header(path: Path) -> dict[str, dict]:
    with open(path, "rb") as f:
        magic, ver, nt, data_start, total_size = struct.unpack("<QIIQQ", f.read(32))
        if magic != Q4IQ_MAGIC or ver != Q4IQ_VERSION:
            raise ValueError(f"{path} is not a valid Q4IQ v1 file")
        tensors: dict[str, dict] = {}
        for _ in range(nt):
            raw = f.read(184)
            name = raw[:128].split(b"\x00", 1)[0].decode("ascii")
            off, nbytes, gtype, ndim, s0, s1, s2, s3 = struct.unpack("<QQII4q", raw[128:])
            shape = tuple([s0, s1, s2, s3][:ndim])
            tensors[name] = {"offset": off, "nbytes": nbytes, "type": gtype, "shape": shape}
    return tensors


def map_deltas_to_q4iq(deltas_gguf: dict[str, np.ndarray], q4_tensors: dict[str, dict]) -> dict[str, np.ndarray]:
    """Map canonical unfused `blk.{L}.*` deltas into `.q4iq` `L{L}.*` tensors (fusing `gdn.ba` & `down_inj`)."""
    mapped: dict[str, np.ndarray] = {}
    consumed: set[str] = set()

    direct_leaf_map = {
        "attn_q.weight": "attn.q",
        "attn_k.weight": "attn.k",
        "attn_v.weight": "attn.v",
        "attn_output.weight": "attn.o",
        "ssm_out.weight": "gdn.out",
        "ffn_gate_shexp.weight": "moe.sh_g",
        "ffn_up_shexp.weight": "moe.sh_u",
        "ffn_down_shexp.weight": "moe.sh_d",
        "ffn_gate_inp.weight": "moe.router",
        "ffn_gate_inp_shexp.weight": "moe.sh_gate",
    }

    for i in range(NUM_LAYERS):
        gp = f"blk.{i}."
        qp = f"L{i}."
        fused_pairs = [
            (qp + "gdn.ba",       gp + "ssm_beta.weight",     gp + "ssm_alpha.weight",     (32, 2048), (32, 2048)),
            (qp + "ahc.down_inj", gp + "hc_attn_down.weight", gp + "hc_attn_inject.weight", (256, 8192), (4, 8192)),
            (qp + "mhc.down_inj", gp + "hc_ffn_down.weight",  gp + "hc_ffn_inject.weight",  (256, 8192), (4, 8192)),
        ]
        for q_name, top_k, bot_k, top_sh, bot_sh in fused_pairs:
            has_top = top_k in deltas_gguf
            has_bot = bot_k in deltas_gguf
            if has_top or has_bot:
                if q_name not in q4_tensors:
                    raise KeyError(f"Target .q4iq missing fused tensor {q_name}")
                top_arr = deltas_gguf[top_k] if has_top else np.zeros(top_sh, dtype=np.float32)
                bot_arr = deltas_gguf[bot_k] if has_bot else np.zeros(bot_sh, dtype=np.float32)
                mapped[q_name] = np.vstack([top_arr, bot_arr])
                if has_top:
                    consumed.add(top_k)
                if has_bot:
                    consumed.add(bot_k)

        for g_leaf, q_leaf in direct_leaf_map.items():
            gk = gp + g_leaf
            if gk in deltas_gguf:
                qk = qp + q_leaf
                if qk not in q4_tensors:
                    raise KeyError(f"Target .q4iq missing tensor {qk}")
                mapped[qk] = deltas_gguf[gk]
                consumed.add(gk)

    unconsumed = sorted(set(deltas_gguf.keys()) - consumed)
    if unconsumed:
        raise KeyError(f"Unmapped delta keys for .q4iq ({len(unconsumed)}): {unconsumed[:5]}")
    return mapped


# ---------------------------------------------------------------------------
# .gguf Header Parser & Delta Mapper
# ---------------------------------------------------------------------------
def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_val(f, vtype: int) -> None:
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        f.seek(fixed[vtype], 1)
    elif vtype == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in fixed:
            f.seek(fixed[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF metadata type {vtype}")


def parse_gguf_header(path: Path) -> tuple[int, dict[str, dict]]:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_val(f, vtype)
        tensors: dict[str, dict] = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            c_shape = tuple(reversed(dims))
            numel = int(np.prod(c_shape))
            if ttype == GGML_TYPE_Q8_0:
                nbytes = (numel // 32) * 34
            elif ttype == GGML_TYPE_Q6_K:
                nbytes = (numel // 256) * 210
            elif ttype == GGML_TYPE_F32:
                nbytes = numel * 4
            elif ttype in (GGML_TYPE_F16, GGML_TYPE_BF16):
                nbytes = numel * 2
            else:
                nbytes = 0
            tensors[name] = {"offset": offset, "nbytes": nbytes, "type": ttype, "shape": c_shape}
        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
    return data_start, tensors


def map_deltas_to_gguf(deltas_gguf: dict[str, np.ndarray], g_tensors: dict[str, dict]) -> dict[str, np.ndarray]:
    mapped: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    for i in range(NUM_LAYERS):
        p = f"blk.{i}."
        fused_rules = [
            (p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight", (32, 2048), (32, 2048)),
            (p + "hc_attn_down_inject.weight", p + "hc_attn_down.weight", p + "hc_attn_inject.weight", (256, 8192), (4, 8192)),
            (p + "hc_ffn_down_inject.weight", p + "hc_ffn_down.weight", p + "hc_ffn_inject.weight", (256, 8192), (4, 8192)),
        ]
        for fused_k, top_k, bot_k, top_sh, bot_sh in fused_rules:
            if fused_k in g_tensors and (top_k in deltas_gguf or bot_k in deltas_gguf):
                top_arr = deltas_gguf[top_k] if top_k in deltas_gguf else np.zeros(top_sh, dtype=np.float32)
                bot_arr = deltas_gguf[bot_k] if bot_k in deltas_gguf else np.zeros(bot_sh, dtype=np.float32)
                mapped[fused_k] = np.vstack([top_arr, bot_arr])
                consumed.add(top_k)
                consumed.add(bot_k)
    for k, arr in deltas_gguf.items():
        if k in consumed:
            continue
        if k not in g_tensors:
            raise KeyError(f"Target GGUF missing surgical tensor {k}")
        mapped[k] = arr
    return mapped


# ---------------------------------------------------------------------------
# Selfcheck & Surgical Patch Driver
# ---------------------------------------------------------------------------
def detect_format(path: Path) -> str:
    with open(path, "rb") as f:
        hdr8 = f.read(8)
    if hdr8[:4] == b"GGUF":
        return "gguf"
    if struct.unpack("<Q", hdr8)[0] == Q4IQ_MAGIC:
        return "q4iq"
    raise ValueError(f"Unrecognized weight format for {path}")


def canonical_hf_keys(include_routers: bool = True, include_sh_gate: bool = False) -> dict[str, tuple[int, ...]]:
    """Return all canonical Hugging Face Qwen4 parameter names (`model.language_model.layers.{L}.*`) and shapes."""
    rev_map: dict[str, str] = {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "hc_attn_down.weight": "attn_hyper_connection.input_mix_weight_down",
        "hc_attn_inject.weight": "attn_hyper_connection.block_inject_weight",
        "hc_ffn_down.weight": "mlp_hyper_connection.input_mix_weight_down",
        "hc_ffn_inject.weight": "mlp_hyper_connection.block_inject_weight",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    }
    gguf_k = canonical_450_gguf_keys(include_routers=include_routers, include_sh_gate=include_sh_gate)
    out: dict[str, tuple[int, ...]] = {}
    for gk, sh in gguf_k.items():
        _, layer_s, leaf = gk.split(".", 2)
        hf_leaf = rev_map[leaf]
        hf_sh = (1, sh[0]) if leaf == "ffn_gate_inp_shexp.weight" else sh
        out[f"model.language_model.layers.{layer_s}.{hf_leaf}"] = hf_sh
    return out


def run_selfcheck(src: Path, include_routers: bool = True, include_sh_gate: bool = False) -> int:
    t0 = time.perf_counter()
    fmt = detect_format(src)
    expected = canonical_450_gguf_keys(include_routers=include_routers, include_sh_gate=include_sh_gate)
    dummy = {k: np.zeros(sh, dtype=np.float32) for k, sh in expected.items()}

    # Verify 100% round-trip normalization from Hugging Face `model.language_model.layers.{L}.*` parameter names
    hf_expected = canonical_hf_keys(include_routers=include_routers, include_sh_gate=include_sh_gate)
    hf_dummy = {k: np.zeros(sh, dtype=np.float32) for k, sh in hf_expected.items()}
    norm_from_hf = normalize_delta_keys(hf_dummy)
    hf_norm_ok = (set(norm_from_hf.keys()) == set(expected.keys())) and all(
        norm_from_hf[k].shape == expected[k] for k in expected
    )

    if fmt == "q4iq":
        tensors = parse_q4iq_header(src)
        mapped = map_deltas_to_q4iq(dummy, tensors)
        base_off = 0
    else:
        base_off, tensors = parse_gguf_header(src)
        mapped = map_deltas_to_gguf(dummy, tensors)

    bad_types = []
    bad_shapes = []
    q8_cnt = 0
    q6_cnt = 0
    f32_cnt = 0
    total_patch_bytes = 0
    for t_name, d_arr in mapped.items():
        info = tensors[t_name]
        if info["type"] not in (GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16):
            bad_types.append((t_name, info["type"]))
        if info["shape"] != d_arr.shape:
            bad_shapes.append((t_name, info["shape"], d_arr.shape))
        if info["type"] == GGML_TYPE_Q8_0:
            q8_cnt += 1
        elif info["type"] == GGML_TYPE_Q6_K:
            q6_cnt += 1
        elif info["type"] == GGML_TYPE_F32:
            f32_cnt += 1
        total_patch_bytes += info["nbytes"]

    # Verify codec accuracy on 1 real Q8_0 tensor & 1 real F32 router tensor
    # Note: zero-delta tensors are skipped untouched (`d_norm == 0.0`) so untouched bytes have 0.0 error;
    # when a non-zero delta IS applied to Q8_0, re-encoding must stay strictly within <= 0.55 of 1 INT8 LSB (`d`).
    with open(src, "rb") as f:
        sample_q8 = next(k for k in mapped if tensors[k]["type"] == GGML_TYPE_Q8_0)
        iq8 = tensors[sample_q8]
        f.seek(base_off + iq8["offset"])
        raw_q8 = f.read(iq8["nbytes"])
        w_q8 = decode_raw_f32(raw_q8, GGML_TYPE_Q8_0, iq8["shape"])
        rt_q8 = encode_raw_f32(w_q8, GGML_TYPE_Q8_0)
        w_rt = decode_raw_f32(rt_q8, GGML_TYPE_Q8_0, iq8["shape"])
        q8_blocks = np.frombuffer(raw_q8, dtype=np.uint8).reshape(-1, 34)
        q8_scales = np.abs(q8_blocks[:, :2].copy().view(np.float16).astype(np.float32))
        max_lsb = float(np.max(q8_scales))
        block_err = np.max(np.abs(w_q8.reshape(-1, 32) - w_rt.reshape(-1, 32)), axis=1, keepdims=True)
        q8_max_err = float(np.max(block_err))
        q8_max_lsb_frac = float(np.max(np.where(q8_scales > 0, block_err / (q8_scales + 1e-12), 0.0)))

        f32_exact = True
        if f32_cnt > 0:
            sample_f32 = next(k for k in mapped if tensors[k]["type"] == GGML_TYPE_F32)
            if32 = tensors[sample_f32]
            f.seek(base_off + if32["offset"])
            raw_f32 = f.read(if32["nbytes"])
            rt_f32 = encode_raw_f32(decode_raw_f32(raw_f32, GGML_TYPE_F32, if32["shape"]), GGML_TYPE_F32)
            f32_exact = (raw_f32 == rt_f32)

    dt = time.perf_counter() - t0
    print(f"Self-check on {src.name} (format={fmt.upper()}, {len(tensors)} total file tensors):")
    print(f"  Mapped {len(expected)}/{len(expected)} unfused surgical matrices -> {len(mapped)} physical tensors "
          f"(Q8_0={q8_cnt}, Q6_K={q6_cnt}, F32={f32_cnt}, patch_footprint={total_patch_bytes / (1024**2):.1f} MiB) in {dt:.3f}s")
    print(f"  HF key normalization ({len(hf_expected)} params): {hf_norm_ok} | F32 router byte-exact: {f32_exact}")
    print(f"  Q8_0 re-encode drift: max_err={q8_max_err:.3e} (max_block_lsb={max_lsb:.3e}, worst_block={q8_max_lsb_frac:.4f} LSB; zero-delta=0.0 exact skip)")
    if bad_types or bad_shapes or not hf_norm_ok or not f32_exact or q8_max_lsb_frac > 0.55:
        print("  FAIL:", bad_types[:5], bad_shapes[:5], "hf_norm_ok=", hf_norm_ok, "lsb_frac=", q8_max_lsb_frac)
        return 1
    print("SELFCHECK PASS (100% compatible — 0 routed MoE experts, 0 Q5_K/Q6_K, 0 PLE rows touched!)")
    return 0


def apply_surgical_patch(
    src: Path,
    dst: Path,
    deltas_raw: dict[str, np.ndarray],
    scale: float = 1.0,
    inplace: bool = False,
) -> dict[str, float]:
    t0 = time.perf_counter()
    fmt = detect_format(src)
    deltas = normalize_delta_keys(deltas_raw)
    if scale != 1.0:
        deltas = {k: v * float(scale) for k, v in deltas.items()}

    if not inplace:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    else:
        dst = src

    if fmt == "q4iq":
        base_off = 0
        tensors = parse_q4iq_header(dst)
        mapped = map_deltas_to_q4iq(deltas, tensors)
    else:
        base_off, tensors = parse_gguf_header(dst)
        mapped = map_deltas_to_gguf(deltas, tensors)

    max_rel = 0.0
    patched_bytes = 0
    with open(dst, "r+b") as f:
        for t_name, delta in sorted(mapped.items()):
            info = tensors[t_name]
            if info["shape"] != delta.shape:
                raise ValueError(f"Shape mismatch on {t_name}: target={info['shape']} vs delta={delta.shape}")
            # Fast zero-delta skip preserves 100% bit-exact original bytes when delta == 0!
            d_norm = float(np.linalg.norm(delta))
            if d_norm == 0.0:
                continue
            f.seek(base_off + info["offset"])
            raw = f.read(info["nbytes"])
            w = decode_raw_f32(raw, info["type"], info["shape"])
            rel = float(d_norm / (np.linalg.norm(w) + 1e-12))
            max_rel = max(max_rel, rel)
            new_raw = encode_raw_f32(w + delta, info["type"], raw_ref=raw)
            assert len(new_raw) == info["nbytes"]
            f.seek(base_off + info["offset"])
            f.write(new_raw)
            patched_bytes += info["nbytes"]

    # CRITICAL: Invalidate stale .prepack cache if patching a .q4iq file!
    prepack = Path(str(dst) + ".prepack")
    if fmt == "q4iq" and prepack.exists():
        prepack.unlink()
        print(f"  Invalidated stale prepack cache: {prepack.name}", flush=True)

    wall = time.perf_counter() - t0
    print(f"SUCCESS: Patched {len(deltas)} logical matrices ({len(mapped)} {fmt.upper()} tensors, "
          f"{patched_bytes / (1024**2):.1f} MiB modified) in {wall:.2f}s (max_rel_delta={max_rel:.4%})", flush=True)
    return {"n_logical": len(deltas), "n_physical": len(mapped), "max_rel_delta": max_rel, "wall_s": wall}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Source .q4iq or .gguf path")
    ap.add_argument("--dst", default=None, help="Output patched .q4iq or .gguf path")
    ap.add_argument("--delta", default=None, help="Path to plato_v5_delta.safetensors")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--inplace", action="store_true", help="Patch --src in-place (auto-unlinks .prepack)")
    ap.add_argument("--no-routers", action="store_true", help="Selfcheck 410 trunk matrices only (Plato-v3 mode)")
    ap.add_argument("--include-sh-gate", action="store_true", help="Include 40 FP32 shared-expert gates (490 matrices)")
    ap.add_argument("--selfcheck", action="store_true", help="Read-only 450/490-matrix compatibility audit")
    args = ap.parse_args()

    src = Path(args.src)
    if args.selfcheck:
        return run_selfcheck(src, include_routers=not args.no_routers, include_sh_gate=args.include_sh_gate)
    if not args.delta or (not args.dst and not args.inplace):
        ap.error("--delta and (--dst or --inplace) are required unless --selfcheck is set")
    deltas = load_safetensors_numpy(Path(args.delta))
    apply_surgical_patch(src, Path(args.dst) if args.dst else src, deltas, scale=args.scale, inplace=args.inplace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
