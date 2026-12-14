#!/usr/bin/env python3
"""
Fast zero-PyTorch GGUF -> .q4iq weight packer for qwen4_fast_iq (RTX 3090 sm_86 / RTX 4070 sm_89 / RTX 5090 sm_120).

Converts ISTA-DASLab / Unsloth Qwen4-35B-A3B GGUF weights (e.g. GSQ-RCO-IQ3_XXS, IQ3_S, UD-IQ4_XS, UD-Q4_K_XL)
into a single 64-byte-aligned flat binary (.q4iq) with ZERO re-quantization loss:
  - Keeps EVERY quantized tensor (IQ1_M..IQ3_S, IQ4_XS, Q4_K..Q6_K, Q8_0, BF16, F32) byte-exact.
  - Strips blk.40.* (MTP layer) -> 14.01 GiB trunk for GSQ-RCO-IQ3_XXS.
  - Packs each layer's 256 experts into contiguous per-expert blobs [gate_e | up_e | down_e] so
    the engine can place 100% of experts in VRAM (3090 24GB / 4090 / 16GB / 5090) OR hot experts
    in VRAM + cold tail in zero-copy UVA pinned RAM (4070 12GB) using one unified pointer table.
  - Optionally packs RadixArk/Qwen4-35B-A3B-Dflash2 into compact Q4_0 (~165 MiB GPU) or Q8_0 (~300 MiB GPU).
  - Optionally packs refusal control vector (qwen4-35b-a3b-cvec-nht.gguf) into unit directions + scales.
"""
import argparse
import mmap
import os
import struct
import time
import numpy as np

Q4IQ_MAGIC   = 0x31514934514E434E
Q4IQ_VERSION = 1

GGML_F32     = 0
GGML_F16     = 1
GGML_Q4_0    = 2
GGML_Q8_0    = 8
GGML_Q4_K    = 12
GGML_Q5_K    = 13
GGML_Q6_K    = 14
GGML_IQ2_XXS = 16
GGML_IQ2_XS  = 17
GGML_IQ3_XXS = 18
GGML_IQ1_S   = 19
GGML_IQ4_NL  = 20
GGML_IQ3_S   = 21
GGML_IQ2_S   = 22
GGML_IQ4_XS  = 23
GGML_I64     = 27
GGML_IQ1_M   = 29
GGML_BF16    = 30

GGML_INFO = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    27: ("I64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
}


def align64(x: int) -> int:
    return (x + 63) & ~63


class GGUFReaderFast:
    """Minimal zero-dependency mmap GGUF v3 reader."""
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.kv = {}
        self.tensors = {}
        self._parse()

    def _read_str(self, off):
        l = struct.unpack_from("<Q", self.mm, off)[0]
        off += 8
        return self.mm[off:off + l].decode("utf-8", errors="replace"), off + l

    def _read_val(self, off, vt, store=True):
        if vt == 0:  return struct.unpack_from("<B", self.mm, off)[0], off + 1
        if vt == 1:  return struct.unpack_from("<b", self.mm, off)[0], off + 1
        if vt == 2:  return struct.unpack_from("<H", self.mm, off)[0], off + 2
        if vt == 3:  return struct.unpack_from("<h", self.mm, off)[0], off + 2
        if vt == 4:  return struct.unpack_from("<I", self.mm, off)[0], off + 4
        if vt == 5:  return struct.unpack_from("<i", self.mm, off)[0], off + 4
        if vt == 6:  return struct.unpack_from("<f", self.mm, off)[0], off + 4
        if vt == 7:  return bool(self.mm[off]), off + 1
        if vt == 8:  return self._read_str(off)
        if vt == 10: return struct.unpack_from("<Q", self.mm, off)[0], off + 8
        if vt == 11: return struct.unpack_from("<q", self.mm, off)[0], off + 8
        if vt == 12: return struct.unpack_from("<d", self.mm, off)[0], off + 8
        if vt == 9:
            et, n = struct.unpack_from("<IQ", self.mm, off)
            off += 12
            if not store and et in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
                sz = {0:1, 1:1, 7:1, 2:2, 3:2, 4:4, 5:4, 6:4, 10:8, 11:8, 12:8}[et]
                return None, off + sz * n
            if store and et in (4, 5, 6, 10, 11) and n <= 1024:
                fmt = {4:"I", 5:"i", 6:"f", 10:"Q", 11:"q"}[et]
                vals = list(struct.unpack_from(f"<{n}{fmt}", self.mm, off))
                return vals, off + struct.calcsize(f"<{n}{fmt}")
            vals = [] if store else None
            for _ in range(n):
                v, off = self._read_val(off, et, store=store)
                if store:
                    vals.append(v)
            return vals, off
        raise ValueError(f"Unknown GGUF value type {vt}")

    def _parse(self):
        assert self.mm[:4] == b"GGUF", f"Not a GGUF file: {self.path}"
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", self.mm, 4)
        off = 24
        for _ in range(n_kv):
            k, off = self._read_str(off)
            vt = struct.unpack_from("<I", self.mm, off)[0]
            off += 4
            keep = not k.startswith("tokenizer.")
            val, off = self._read_val(off, vt, store=keep)
            if keep:
                self.kv[k] = val
        align = int(self.kv.get("general.alignment", 32))
        t_infos = []
        for _ in range(n_tensors):
            name, off = self._read_str(off)
            nd = struct.unpack_from("<I", self.mm, off)[0]
            off += 4
            dims = struct.unpack_from(f"<{nd}Q", self.mm, off)
            off += 8 * nd
            tt, toff = struct.unpack_from("<IQ", self.mm, off)
            off += 12
            t_infos.append((name, dims, tt, toff))
        self.data_start = (off + align - 1) & ~(align - 1)
        for name, dims, tt, toff in t_infos:
            _, bs, nb = GGML_INFO[tt]
            numel = 1
            for d in dims:
                numel *= d
            nbytes = (numel // bs) * nb
            self.tensors[name] = (dims, tt, self.data_start + toff, nbytes)

    def get_view(self, name: str) -> memoryview:
        _, _, abs_off, nbytes = self.tensors[name]
        return memoryview(self.mm)[abs_off:abs_off + nbytes]

    def get_bytes(self, name: str) -> bytes:
        _, _, abs_off, nbytes = self.tensors[name]
        return self.mm[abs_off:abs_off + nbytes]

    def close(self):
        self.mm.close()
        self.f.close()


class Q4IQWriter:
    HEADER_RESERVE = 512 * 1024

    def __init__(self, out_path: str):
        self.out_path = out_path
        self.entries = []
        self.f_out = open(out_path, "wb")
        self.f_out.write(b"\x00" * self.HEADER_RESERVE)
        self.cur_off = 0

    def add_raw(self, name: str, raw_chunks, ggml_type: int, shape):
        if isinstance(raw_chunks, (bytes, bytearray, memoryview)):
            raw_chunks = [raw_chunks]
        off = align64(self.cur_off)
        if off > self.cur_off:
            self.f_out.write(b"\x00" * (off - self.cur_off))
        nbytes = 0
        for ch in raw_chunks:
            self.f_out.write(ch)
            nbytes += len(ch)
            if isinstance(ch, memoryview):
                ch.release()
        self.cur_off = off + nbytes
        self.entries.append((name, off, nbytes, ggml_type, list(shape)))

    def add_numpy(self, name: str, arr: np.ndarray, ggml_type: int):
        arr = np.ascontiguousarray(arr)
        self.add_raw(name, arr.view(np.uint8).tobytes(), ggml_type, list(arr.shape))

    def finalize(self):
        n = len(self.entries)
        hdr_size = 32 + n * 184
        assert hdr_size <= self.HEADER_RESERVE, f"Header overflow: {hdr_size}"
        data_start = self.HEADER_RESERVE
        total_size = data_start + self.cur_off
        self.f_out.seek(0)
        self.f_out.write(struct.pack("<QIIQQ", Q4IQ_MAGIC, Q4IQ_VERSION, n, data_start, total_size))
        for name, rel_off, nbytes, gtype, shape in self.entries:
            nb = name.encode("ascii")
            assert len(nb) < 128, f"Name too long: {name}"
            nb = nb + b"\x00" * (128 - len(nb))
            s4 = (shape + [0, 0, 0, 0])[:4]
            self.f_out.write(nb)
            self.f_out.write(struct.pack("<QQII4q", data_start + rel_off, nbytes, gtype, len(shape), *s4))
        self.f_out.close()
        print(f"Wrote {self.out_path}: {n} tensors, {total_size / 1e9:.3f} GB ({total_size / (1024**3):.3f} GiB)", flush=True)


def f32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    u = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    rounding = ((u >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u + rounding) >> 16).astype(np.uint16)
    return bf16.tobytes()


def dequant_q5_k_to_f32(raw_bytes: bytes, n_elems: int) -> np.ndarray:
    n_blk = n_elems // 256
    b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blk, 176)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blk, 1)
    dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(n_blk, 1)
    sc_bytes = b[:, 4:16]
    qh = b[:, 16:48]   # [n_blk, 32]
    qs = b[:, 48:176]  # [n_blk, 128]

    sc = np.empty((n_blk, 8), dtype=np.float32)
    mn = np.empty((n_blk, 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = (sc_bytes[:, j] & 63).astype(np.float32)
        mn[:, j] = (sc_bytes[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        sc[:, j] = ((sc_bytes[:, j + 4] & 0xF) | ((sc_bytes[:, j - 4] >> 6) << 4)).astype(np.float32)
        mn[:, j] = ((sc_bytes[:, j + 4] >> 4) | ((sc_bytes[:, j] >> 6) << 4)).astype(np.float32)

    out = np.empty((n_blk, 256), dtype=np.float32)
    for il in range(4):
        ql = qs[:, 32 * il : 32 * (il + 1)]  # [n_blk, 32]
        d1 = d * sc[:, 2 * il : 2 * il + 1]
        m1 = dmin * mn[:, 2 * il : 2 * il + 1]
        d2 = d * sc[:, 2 * il + 1 : 2 * il + 2]
        m2 = dmin * mn[:, 2 * il + 1 : 2 * il + 2]
        hb1 = ((qh >> (2 * il)) & 1).astype(np.float32) * 16.0
        hb2 = ((qh >> (2 * il + 1)) & 1).astype(np.float32) * 16.0
        out[:, 64 * il : 64 * il + 32] = d1 * ((ql & 0xF).astype(np.float32) + hb1) - m1
        out[:, 64 * il + 32 : 64 * il + 64] = d2 * ((ql >> 4).astype(np.float32) + hb2) - m2
    return out.reshape(n_elems)


def pack_target_gguf(gguf_path: str, out_path: str):
    t0 = time.perf_counter()
    r = GGUFReaderFast(gguf_path)
    w = Q4IQWriter(out_path)

    def copy_gguf(src_name: str, dst_name: str):
        dims, tt, _, _ = r.tensors[src_name]
        # Reverse GGUF (ne0, ne1, ...) -> C row-major [..., ne1, ne0]
        c_shape = list(reversed(dims))
        w.add_raw(dst_name, r.get_view(src_name), tt, c_shape)

    def copy_gguf_as_bf16(src_name: str, dst_name: str):
        dims, tt, _, _ = r.tensors[src_name]
        c_shape = list(reversed(dims))
        if tt == GGML_BF16:
            w.add_raw(dst_name, r.get_view(src_name), GGML_BF16, c_shape)
            return
        numel = 1
        for d in c_shape:
            numel *= d
        raw = r.get_bytes(src_name)
        if tt == GGML_F16:
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            w.add_raw(dst_name, f32_to_bf16_bytes(arr), GGML_BF16, c_shape)
        elif tt == GGML_F32:
            arr = np.frombuffer(raw, dtype=np.float32)
            w.add_raw(dst_name, f32_to_bf16_bytes(arr), GGML_BF16, c_shape)
        elif tt == GGML_Q5_K:
            # Chunked conversion so 248320x2048 stays low-RAM (~256 MB peak)
            rows, cols = c_shape[0], c_shape[1]
            row_bytes = (cols // 256) * 176
            chunks = []
            step = 8192
            for r0 in range(0, rows, step):
                r1 = min(rows, r0 + step)
                sub = raw[r0 * row_bytes : r1 * row_bytes]
                f32 = dequant_q5_k_to_f32(sub, (r1 - r0) * cols)
                chunks.append(f32_to_bf16_bytes(f32))
            w.add_raw(dst_name, chunks, GGML_BF16, c_shape)
        else:
            raise ValueError(f"Unsupported type {tt} for BF16 conversion of {src_name}")
        print(f"  Converted {src_name} ({GGML_INFO.get(tt, (tt,))[0]} -> BF16) as {dst_name} {c_shape}", flush=True)

    def copy_or_concat_gguf(fused_name: str, part_a: str, part_b: str, dst_name: str):
        if fused_name in r.tensors:
            copy_gguf(fused_name, dst_name)
            return
        dims_a, tt_a, _, _ = r.tensors[part_a]
        dims_b, tt_b, _, _ = r.tensors[part_b]
        assert tt_a == tt_b, f"Quant mismatch concatenating {part_a} ({tt_a}) + {part_b} ({tt_b})"
        ca, cb = list(reversed(dims_a)), list(reversed(dims_b))
        assert ca[1:] == cb[1:], f"Shape mismatch concatenating {part_a} ({ca}) + {part_b} ({cb})"
        c_shape = [ca[0] + cb[0]] + ca[1:]
        w.add_raw(dst_name, [r.get_view(part_a), r.get_view(part_b)], tt_a, c_shape)

    print("Packing global tensors (embed_tokens, lm_head, output_hc, PLE metadata)...", flush=True)
    copy_gguf_as_bf16("token_embd.weight", "embed_tokens")
    copy_gguf("output.weight",         "lm_head")
    copy_gguf("output_hc_norm.weight", "output_hc.norm")
    copy_gguf("output_hc_down.weight", "output_hc.down")
    copy_gguf("output_hc_up.weight",   "output_hc.up")

    # PLE metadata arrays from GGUF KV
    mult = np.array(r.kv["qwen4exp.ple.layer_multipliers"], dtype=np.int64)
    offs = np.array(r.kv["qwen4exp.ple.head_offsets"], dtype=np.int64)
    vsz  = np.array(r.kv["qwen4exp.ple.head_vocab_sizes"], dtype=np.int64)
    w.add_numpy("ple.multipliers", mult, GGML_I64)
    w.add_numpy("ple.offsets",     offs, GGML_I64)
    w.add_numpy("ple.vocab_sizes", vsz,  GGML_I64)

    copy_gguf("blk.1.ple_key.weight",        "ple.key_proj")
    copy_gguf("blk.1.ple_value.weight",      "ple.value_proj")
    copy_gguf("blk.1.ple_norm_key.weight",   "ple.norm_key")
    copy_gguf("blk.1.ple_norm_query.weight", "ple.norm_query")
    copy_gguf("blk.1.ple_norm_conv.weight",  "ple.norm_conv")
    copy_gguf_as_bf16("blk.1.ple_conv1d.weight", "ple.conv1d")

    for l in range(40):
        b = f"blk.{l}."
        # Hyper-connections (down_inject may be pre-fused [260, 8192] or split [256] + [4])
        copy_gguf(b + "hc_attn_norm.weight",        f"L{l}.ahc.norm")
        copy_or_concat_gguf(b + "hc_attn_down_inject.weight", b + "hc_attn_down.weight", b + "hc_attn_inject.weight", f"L{l}.ahc.down_inj")
        copy_gguf(b + "hc_attn_up.weight",          f"L{l}.ahc.up")
        copy_gguf(b + "hc_ffn_norm.weight",         f"L{l}.mhc.norm")
        copy_or_concat_gguf(b + "hc_ffn_down_inject.weight", b + "hc_ffn_down.weight", b + "hc_ffn_inject.weight", f"L{l}.mhc.down_inj")
        copy_gguf(b + "hc_ffn_up.weight",           f"L{l}.mhc.up")

        if l % 4 != 3:
            # GDN layer (qkvz & ba may be pre-fused or split)
            copy_or_concat_gguf(b + "attn_qkv_gate.weight", b + "attn_qkv.weight", b + "attn_gate.weight", f"L{l}.gdn.qkvz")
            copy_or_concat_gguf(b + "ssm_beta_alpha.weight", b + "ssm_beta.weight", b + "ssm_alpha.weight", f"L{l}.gdn.ba")
            copy_gguf(b + "ssm_conv1d.weight",     f"L{l}.gdn.conv")
            copy_gguf(b + "ssm_a",                 f"L{l}.gdn.neg_A")
            copy_gguf(b + "ssm_dt.bias",           f"L{l}.gdn.dt_bias")
            copy_gguf(b + "ssm_norm.weight",       f"L{l}.gdn.norm")
            copy_gguf(b + "ssm_out.weight",        f"L{l}.gdn.out")
        else:
            # QSA layer
            copy_gguf(b + "attn_q.weight",        f"L{l}.attn.q")
            copy_gguf(b + "attn_k.weight",        f"L{l}.attn.k")
            copy_gguf(b + "attn_v.weight",        f"L{l}.attn.v")
            copy_gguf(b + "attn_q_norm.weight",   f"L{l}.attn.q_norm")
            copy_gguf(b + "attn_k_norm.weight",   f"L{l}.attn.k_norm")
            copy_gguf(b + "attn_output.weight",   f"L{l}.attn.o")
            # Concatenate indexer.q_proj [512, 2048] + k_proj [128, 2048] -> [640, 2048] BF16
            _, qt, _, _ = r.tensors[b + "indexer.q_proj.weight"]
            _, kt, _, _ = r.tensors[b + "indexer.k_proj.weight"]
            assert qt == kt == GGML_BF16
            w.add_raw(f"L{l}.attn.idx_qk",
                      [r.get_view(b + "indexer.q_proj.weight"), r.get_view(b + "indexer.k_proj.weight")],
                      GGML_BF16, [640, 2048])
            copy_gguf(b + "indexer.q_norm.weight", f"L{l}.attn.idx_qn")
            copy_gguf(b + "indexer.k_norm.weight", f"L{l}.attn.idx_kn")

        # Router + Shared Expert
        copy_gguf(b + "ffn_gate_inp.weight",       f"L{l}.moe.router")
        copy_gguf(b + "ffn_gate_inp_shexp.weight", f"L{l}.moe.sh_gate")
        copy_gguf(b + "ffn_gate_shexp.weight",     f"L{l}.moe.sh_g")
        copy_gguf(b + "ffn_up_shexp.weight",       f"L{l}.moe.sh_u")
        copy_gguf(b + "ffn_down_shexp.weight",     f"L{l}.moe.sh_d")

        # Per-expert contiguous blobs: for each e in 0..255, [gate_e | up_e | dn_e] aligned to 64B!
        _, g_t, _, g_nb = r.tensors[b + "ffn_gate_exps.weight"]
        _, u_t, _, u_nb = r.tensors[b + "ffn_up_exps.weight"]
        _, d_t, _, d_nb = r.tensors[b + "ffn_down_exps.weight"]
        assert g_t == u_t, f"Layer {l} gate/up type mismatch: {g_t} vs {u_t}"
        ge_sz = g_nb // 256
        ue_sz = u_nb // 256
        de_sz = d_nb // 256
        up_off = align64(ge_sz)
        dn_off = align64(up_off + ue_sz)
        blob_sz = align64(dn_off + de_sz)

        g_mv = r.get_view(b + "ffn_gate_exps.weight")
        u_mv = r.get_view(b + "ffn_up_exps.weight")
        d_mv = r.get_view(b + "ffn_down_exps.weight")
        pad1 = b"\x00" * (up_off - ge_sz)
        pad2 = b"\x00" * (dn_off - (up_off + ue_sz))
        pad3 = b"\x00" * (blob_sz - (dn_off + de_sz))

        chunks = []
        for e in range(256):
            chunks.append(g_mv[e * ge_sz:(e + 1) * ge_sz])
            if pad1: chunks.append(pad1)
            chunks.append(u_mv[e * ue_sz:(e + 1) * ue_sz])
            if pad2: chunks.append(pad2)
            chunks.append(d_mv[e * de_sz:(e + 1) * de_sz])
            if pad3: chunks.append(pad3)

        meta = np.array([g_t, d_t, ge_sz // 512, de_sz // 2048, up_off, dn_off, blob_sz], dtype=np.int64)
        w.add_numpy(f"L{l}.moe.meta", meta, GGML_I64)
        w.add_raw(f"L{l}.moe.blobs", chunks, g_t, [256, blob_sz])
        g_mv.release(); u_mv.release(); d_mv.release()

        if (l + 1) % 8 == 0:
            print(f"  Packed layers 0..{l} ({time.perf_counter() - t0:.1f}s)", flush=True)

    w.finalize()
    r.close()
    print(f"Target GGUF packing done in {time.perf_counter() - t0:.1f}s", flush=True)


def quantize_q4_0_np(mat_f32: np.ndarray) -> bytes:
    """Fast vectorized NumPy BF16/F32 [N, K] -> GGML block_q4_0 (18 B per 32 elems)."""
    N, K = mat_f32.shape
    assert K % 32 == 0
    x = mat_f32.reshape(N, K // 32, 32)
    # Match llama.cpp quantize_row_q4_0: scale by signed max-abs element!
    idx_max = np.abs(x).argmax(axis=-1, keepdims=True)
    max_val = np.take_along_axis(x, idx_max, axis=-1).squeeze(-1)  # [N, K/32]
    d = max_val / -8.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
    q = np.clip(np.trunc(x * inv_d + 8.5), 0, 15).astype(np.uint8)  # [N, K/32, 32]
    # Pack low nibble = q[..., 0:16], high nibble = q[..., 16:32]
    qs = q[..., :16] | (q[..., 16:] << 4)  # [N, K/32, 16] uint8
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(N, K // 32, 2)
    packed = np.concatenate([d_f16, qs], axis=-1)  # [N, K/32, 18]
    return np.ascontiguousarray(packed).tobytes()


def quantize_q8_0_np(mat_f32: np.ndarray) -> bytes:
    """Fast vectorized NumPy F32 [N, K] -> GGML block_q8_0 (34 B per 32 elems)."""
    N, K = mat_f32.shape
    assert K % 32 == 0
    x = mat_f32.reshape(N, K // 32, 32)
    amax = np.abs(x).max(axis=-1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8).view(np.uint8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(N, K // 32, 2)
    packed = np.concatenate([d_f16, q], axis=-1)  # [N, K/32, 34]
    return np.ascontiguousarray(packed).tobytes()


def pack_dflash2_iq(dflash_dir: str, out_path: str, use_q8: bool = False):
    """Pack RadixArk/Qwen4-35B-A3B-Dflash2 into compact Q4_0 (~165 MiB GPU) or Q8_0 (~300 MiB GPU)."""
    import torch
    from safetensors import safe_open
    t0 = time.perf_counter()
    f = safe_open(f"{dflash_dir}/model.safetensors", framework="pt", device="cpu")
    w = Q4IQWriter(out_path)
    qtype = GGML_Q8_0 if use_q8 else GGML_Q4_0
    qfn   = quantize_q8_0_np if use_q8 else quantize_q4_0_np

    def add_bf16(dst: str, t: torch.Tensor):
        t = t.contiguous().to(torch.bfloat16)
        w.add_raw(dst, t.view(torch.uint8).numpy().tobytes(), GGML_BF16, list(t.shape))

    def add_quant(dst: str, t: torch.Tensor):
        arr = t.contiguous().float().numpy()
        w.add_raw(dst, qfn(arr), qtype, list(t.shape))

    add_quant("fc", f.get_tensor("fc.weight"))
    add_bf16("hidden_norm", f.get_tensor("hidden_norm.weight"))
    add_bf16("norm",        f.get_tensor("norm.weight"))
    add_bf16("sel.hproj",   f.get_tensor("candidate_selector.hidden_projection.weight"))
    add_bf16("sel.pred_cb", f.get_tensor("candidate_selector.predecessor_codebook"))
    add_bf16("sel.succ_cb", f.get_tensor("candidate_selector.successor_codebook"))

    for l in range(5):
        lp = f"layers.{l}"
        add_bf16(f"D{l}.in_norm",   f.get_tensor(f"{lp}.input_layernorm.weight"))
        add_bf16(f"D{l}.post_norm", f.get_tensor(f"{lp}.post_attention_layernorm.weight"))
        add_bf16(f"D{l}.q_norm",    f.get_tensor(f"{lp}.self_attn.q_norm.weight"))
        add_bf16(f"D{l}.k_norm",    f.get_tensor(f"{lp}.self_attn.k_norm.weight"))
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
        add_quant(f"D{l}.qkv", qkv)
        add_quant(f"D{l}.o",   o_w)
        add_quant(f"D{l}.gu",  gu)
        add_quant(f"D{l}.dn",  dn)
        add_bf16(f"D{l}.aconv.base", f.get_tensor(f"{lp}.attention_conv.base_kernel"))
        add_bf16(f"D{l}.aconv.proj", f.get_tensor(f"{lp}.attention_conv.kernel_projection.weight"))
        add_bf16(f"D{l}.mconv.base", f.get_tensor(f"{lp}.mlp_conv.base_kernel"))
        add_bf16(f"D{l}.mconv.proj", f.get_tensor(f"{lp}.mlp_conv.kernel_projection.weight"))

    w.finalize()
    print(f"DFlash2 ({'Q8_0' if use_q8 else 'Q4_0'}) packed in {time.perf_counter() - t0:.1f}s", flush=True)


def pack_cvec_gguf(cvec_gguf: str, out_path: str):
    """Convert refusal control vector GGUF (direction.1..39) -> unit dirs [40, 2048] + scales [40]."""
    r = GGUFReaderFast(cvec_gguf)
    dirs = np.zeros((40, 2048), dtype=np.float32)
    scales = np.zeros((40,), dtype=np.float32)
    for l in range(1, 40):
        k = f"direction.{l}"
        if k in r.tensors:
            v = np.frombuffer(r.get_bytes(k), dtype=np.float32).copy()
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                dirs[l] = v / nrm
                scales[l] = nrm
    r.close()
    w = Q4IQWriter(out_path)
    w.add_numpy("cvec.dirs",   dirs,   GGML_F32)
    w.add_numpy("cvec.scales", scales, GGML_F32)
    w.finalize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf",       help="Path to Qwen4-35B-A3B-GSQ-RCO-*.gguf (shard 1)")
    ap.add_argument("--out",        default="/root/models/qwen4_iq.q4iq")
    ap.add_argument("--dflash-dir", help="Path to RadixArk/Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--dflash-out", default="/root/models/dflash2_q4.q4iq")
    ap.add_argument("--df-q8",      action="store_true", help="Pack DFlash2 as Q8_0 instead of Q4_0")
    ap.add_argument("--cvec-gguf",  help="Optional path to qwen4-35b-a3b-cvec-nht.gguf")
    ap.add_argument("--cvec-out",   default="/root/models/cvec.q4iq")
    args = ap.parse_args()

    if args.gguf:
        pack_target_gguf(args.gguf, args.out)
    if args.dflash_dir:
        pack_dflash2_iq(args.dflash_dir, args.dflash_out, use_q8=args.df_q8)
    if args.cvec_gguf:
        pack_cvec_gguf(args.cvec_gguf, args.cvec_out)


if __name__ == "__main__":
    main()
