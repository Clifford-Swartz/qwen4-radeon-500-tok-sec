#!/usr/bin/env python3
"""
Lossless Surgical Graft: Combine 100% of Plato-v4's exact dense/surgical tensors
(embed, lm_head, PLE, HC, GDN, QSA, router, shared experts) from plato_v4_iq4xs.q4iq
with BF16-calibrated GSQ-RCO-IQ3_XXS routed MoE experts from qwen4_iq.q4iq.

Safe because byte-level diff verified 120/120 routed expert tensors in Plato-v4
are 100.0% identical to stock Qwen4-35B-A3B (zero double-quantization!).
"""
import struct
import sys
import time

Q4IQ_MAGIC = 0x31514934514E434E  # "NCNQ4IQ1"
Q4IQ_VERSION = 1
HEADER_RESERVE = 512 * 1024


def align64(n: int) -> int:
    return (n + 63) & ~63


class Q4IQReader:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        hdr = self.f.read(32)
        magic, ver, nt, ds, ts = struct.unpack("<QIIQQ", hdr)
        assert magic == Q4IQ_MAGIC and ver == Q4IQ_VERSION, f"Bad q4iq: {path}"
        self.entries = {}
        self.order = []
        for _ in range(nt):
            raw = self.f.read(184)
            name = raw[:128].split(b"\x00", 1)[0].decode("ascii")
            off, nbytes, gtype, ndim, s0, s1, s2, s3 = struct.unpack("<QQII4q", raw[128:])
            self.entries[name] = (off, nbytes, gtype, ndim, [s0, s1, s2, s3][:ndim])
            self.order.append(name)

    def copy_to(self, name: str, out_f, chunk_mb: int = 32) -> int:
        off, nbytes, _, _, _ = self.entries[name]
        self.f.seek(off)
        rem = nbytes
        chunk = chunk_mb * 1024 * 1024
        while rem > 0:
            buf = self.f.read(min(rem, chunk))
            if not buf:
                raise RuntimeError(f"Short read on {name}")
            out_f.write(buf)
            rem -= len(buf)
        return nbytes

    def close(self):
        self.f.close()


def graft(plato_path: str, iq3_path: str, out_path: str):
    t0 = time.perf_counter()
    rp = Q4IQReader(plato_path)
    r3 = Q4IQReader(iq3_path)

    out_entries = []
    cur_off = 0
    dense_bytes = 0
    exp_bytes = 0

    with open(out_path, "wb") as fout:
        fout.write(b"\x00" * HEADER_RESERVE)
        for name in rp.order:
            use_iq3 = (".moe.blobs" in name) or (".moe.meta" in name)
            src = r3 if use_iq3 else rp
            _, nbytes, gtype, ndim, shape = src.entries[name]
            off = align64(cur_off)
            if off > cur_off:
                fout.write(b"\x00" * (off - cur_off))
            written = src.copy_to(name, fout)
            assert written == nbytes
            cur_off = off + nbytes
            out_entries.append((name, off, nbytes, gtype, ndim, shape))
            if use_iq3:
                exp_bytes += nbytes
            else:
                dense_bytes += nbytes

        n = len(out_entries)
        assert 32 + n * 184 <= HEADER_RESERVE
        total_size = HEADER_RESERVE + cur_off
        fout.seek(0)
        fout.write(struct.pack("<QIIQQ", Q4IQ_MAGIC, Q4IQ_VERSION, n, HEADER_RESERVE, total_size))
        for name, rel_off, nbytes, gtype, ndim, shape in out_entries:
            nb = name.encode("ascii")
            nb = nb + b"\x00" * (128 - len(nb))
            s4 = (shape + [0, 0, 0, 0])[:4]
            fout.write(nb)
            fout.write(struct.pack("<QQII4q", HEADER_RESERVE + rel_off, nbytes, gtype, ndim, *s4))

    rp.close()
    r3.close()
    print(
        f"Grafted {out_path}: {n} tensors, {total_size / (1024**3):.3f} GiB "
        f"(Plato-v4 dense={dense_bytes / (1024**3):.3f} GiB + GSQ-RCO-IQ3_XXS experts={exp_bytes / (1024**3):.3f} GiB) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    graft(sys.argv[1], sys.argv[2], sys.argv[3])
