#!/usr/bin/env python3
"""
Wave 19 Long-Context Benchmark & Needle-in-a-Haystack Harness for qwen4_fast.
Measures exact Prefill tok/s, TTFT, No-Spec Decode tok/s, DFlash2 Decode tok/s,
avg_accept, 0-diff parity, and 50%-depth Needle-in-a-Haystack passkey retrieval
across 4K / 8K / 32K / 128K / 256K / 1M contexts on a single RTX 5090!
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

HAYSTACK_PARAGRAPHS = [
    "In distributed storage engines, write-ahead logging ensures crash consistency by persisting sequential mutation records before updating in-place B-tree pages. Group commit amortizes fsync latency across concurrent transactions while maintaining strict serializability.",
    "Modern GPU memory hierarchies balance high-bandwidth GDDR7 or HBM channels against multi-megabyte on-chip L2 caches and per-SM shared memory. Achieving peak roofline utilization requires coalesced 128-byte transactions and hiding global memory latency behind tensor core MMA pipelines.",
    "Hybrid recurrent-attention architectures combine linear-time state-space layers with periodic full quadratic attention layers. The state-space layers compress local and mid-range dependencies into fixed-size matrix states, while full attention provides sharp associative recall over arbitrarily distant tokens.",
    "Floating-point micro-scaling formats such as NVFP4 and MXFP8 partition vectors into tiny blocks of 16 or 32 elements that share a low-precision exponent scale. This preserves dynamic range across outlier channels while shrinking memory traffic by 2x to 4x compared to BF16.",
    "Compiler register allocation graphs color live ranges to minimize spills to local memory. When warp occupancy drops below hardware scheduling thresholds, instruction-level parallelism and asynchronous memory copies become critical to hide stall cycles.",
    "Speculative decoding accelerates autoregressive generation without altering the exact output distribution of the target model. A lightweight draft network proposes candidate continuations that the target verifies in a single batched forward pass, accepting all matching prefix tokens losslessly.",
    "Networking stacks achieve line-rate packet processing by bypassing the kernel via user-space ring buffers, zero-copy DMA descriptors, and poll-mode drivers. Lock-free single-producer single-consumer queues avoid cache-line bouncing across NUMA sockets.",
    "Numerical linear algebra routines rely on blocked Householder reflections and panel factorizations to recast memory-bound Level-2 BLAS updates into compute-bound Level-3 matrix multiplications that run near peak hardware FLOP/s.",
]

def load_tokenizer(path="/root/models/qwen4_nvfp4"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(f"{path}/tokenizer.json")
        class _Wrap:
            def encode(self, s, add_special_tokens=False): return t.encode(s).ids
            def decode(self, ids): return t.decode(ids)
        return _Wrap()

def build_niah_prompt_ids(tok, target_len, passkey, depth=0.5, task="code"):
    header = (
        "You are reading a long technical archive. Somewhere inside this archive is a unique "
        "verification passkey. Read carefully and follow the final instruction at the end.\n\n"
    )
    needle = (
        f"\n[CRITICAL ARCHIVE RECORD] The secret verification passkey for this session is {passkey}. "
        f"Remember this exact 7-digit number: {passkey}.\n"
    )
    if task == "code":
        question = (
            "\n\nEND OF ARCHIVE.\n"
            "Task:\n"
            "1. First line: write `PASSKEY: <the exact 7-digit secret verification passkey from the archive>`.\n"
            "2. Immediately after, write a clean, complete Python implementation of an LRU Cache "
            "(using a doubly linked list and hash map, O(1) get/put) with docstrings and example usage.\n\n"
            "Response:\nPASSKEY:"
        )
    else:
        question = (
            "\n\nEND OF ARCHIVE.\n"
            "Task:\n"
            "1. First line: write `PASSKEY: <the exact 7-digit secret verification passkey from the archive>`.\n"
            "2. Immediately after, write a clear 3-paragraph technical explanation of how hybrid Gated DeltaNet "
            "and periodic full attention layers scale to 1 million tokens on a single GPU.\n\n"
            "Response:\nPASSKEY:"
        )

    h_ids = tok.encode(header, add_special_tokens=False)
    n_ids = tok.encode(needle, add_special_tokens=False)
    q_ids = tok.encode(question, add_special_tokens=False)

    # Pre-encode diverse haystack blocks with section numbers so every chunk is distinct
    filler_budget = max(64, target_len - len(h_ids) - len(n_ids) - len(q_ids))
    before_budget = int(filler_budget * depth)
    after_budget = filler_budget - before_budget

    # Fast block construction: encode 8 distinct base paragraphs once, then stamp section headers
    base_blocks = [tok.encode(f" {p}\n", add_special_tokens=False) for p in HAYSTACK_PARAGRAPHS]
    sec_prefix = tok.encode("Section ", add_special_tokens=False)
    sec_colon = tok.encode(":", add_special_tokens=False)
    digit_toks = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]

    def make_filler(n_toks, start_sec):
        out = []
        sec = start_sec
        while len(out) < n_toks:
            out.extend(sec_prefix)
            for ch in str(sec):
                out.extend(digit_toks[int(ch)])
            out.extend(sec_colon)
            out.extend(base_blocks[sec % len(base_blocks)])
            sec += 1
        return out[:n_toks], sec

    before_ids, next_sec = make_filler(before_budget, 1001)
    after_ids, _ = make_filler(after_budget, next_sec)
    full_ids = h_ids + before_ids + n_ids + after_ids + q_ids
    return full_ids

def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--lengths", default="4096,8192,32768,131072,261632",
                    help="Comma-separated target prompt lengths in tokens")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--kv", default="auto", choices=["auto", "bf16", "fp8", "int4"])
    ap.add_argument("--mode", default="both", choices=["nospec", "dflash2", "both", "all"])
    ap.add_argument("--task", default="code", choices=["code", "prose"])
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--bin", default="/root/qwen4_engine/qwen4_fast")
    ap.add_argument("--model-dir", default="/root/models/qwen4_nvfp4")
    args, extra = ap.parse_known_args()

    tok = load_tokenizer(args.model_dir)
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    passkeys = [f"{7319402 + i * 114271}" for i in range(len(lengths))]

    print(f"Building {len(lengths)} Needle-in-a-Haystack prompts (depth={args.depth:.0%}, task={args.task})...", flush=True)
    prompts = []
    for L, pk in zip(lengths, passkeys):
        ids = build_niah_prompt_ids(tok, L, pk, depth=args.depth, task=args.task)
        prompts.append((L, pk, ids))
        print(f"  Prompt target={L:,} -> actual={len(ids):,} tokens | needle={pk}", flush=True)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        pfile = tf.name
        for _, _, ids in prompts:
            tf.write(",".join(str(x) for x in ids) + "\n")

    cmd = [
        args.bin,
        "--mode", args.mode,
        "--prompts-file", pfile,
        "--max-new", str(args.max_new),
        "--max-seq", str(args.max_seq),
        "--kv", args.kv,
        "--quiet",
    ] + extra

    print(f"\nRunning: {' '.join(cmd)}\n", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    cur_idx = 0
    results = {i: {} for i in range(len(prompts))}
    ids_out = {i: {} for i in range(len(prompts))}
    vram_line = ""

    for raw in proc.stdout:
        line = raw.rstrip("\n")
        if line.startswith("Engine initialized"):
            vram_line = line
            print(line, flush=True)
        elif line.startswith("=== PROMPT_IDX "):
            cur_idx = int(line.split()[2])
            L, pk, ids = prompts[cur_idx]
            print(f"\n--- [{cur_idx+1}/{len(prompts)}] Context = {len(ids):,} tokens (needle={pk}) ---", flush=True)
        elif line.startswith("[NOSPEC]") or line.startswith("[DFLASH2]") or line.startswith("[HYBRID]"):
            tag = line.split("]")[0].lstrip("[").strip().lower()
            m_dec = re.search(r"\|\s+([\d.]+)\s+tok/s", line)
            m_acc = re.search(r"avg_accept=([\d.]+)", line)
            m_pf  = re.search(r"prefill=([\d.]+)\s+tok/s\s+\(ttft=([\d.]+)s\)", line)
            results[cur_idx][tag] = {
                "dec_tps": float(m_dec.group(1)) if m_dec else 0.0,
                "avg_acc": float(m_acc.group(1)) if m_acc else 0.0,
                "pf_tps":  float(m_pf.group(1)) if m_pf else 0.0,
                "ttft_s":  float(m_pf.group(2)) if m_pf else 0.0,
            }
            print(" ", line, flush=True)
        elif line.startswith("ALL_NOSPEC_IDS:"):
            ids_out[cur_idx]["nospec"] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        elif line.startswith("ALL_DFLASH2_IDS:"):
            ids_out[cur_idx]["dflash2"] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        elif line.startswith("ALL_HYBRID_IDS:"):
            ids_out[cur_idx]["hybrid"] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        else:
            print(line, flush=True)

    ret = proc.wait()
    os.unlink(pfile)
    if ret != 0:
        sys.exit(ret)

    print("\n" + "=" * 108)
    print(f"LONG-CONTEXT SUMMARY ({vram_line})")
    print("=" * 108)
    print(f"{'Ctx':>9} | {'Prefill':>12} | {'TTFT':>7} | {'NoSpec Dec':>11} | {'DFlash2 Dec':>12} | {'Accept':>6} | {'Parity':>8} | {'Needle':>6}")
    print("-" * 108)
    for idx, (L, pk, ids) in enumerate(prompts):
        r = results[idx]
        o = ids_out[idx]
        ns = r.get("nospec", {})
        df = r.get("dflash2", {})
        pf_tps = df.get("pf_tps") or ns.get("pf_tps", 0.0)
        ttft_s = df.get("ttft_s") or ns.get("ttft_s", 0.0)
        ns_tps = ns.get("dec_tps", 0.0)
        df_tps = df.get("dec_tps", 0.0)
        acc    = df.get("avg_acc", 0.0)
        parity = "N/A"
        if "nospec" in o and "dflash2" in o:
            n = min(len(o["nospec"]), len(o["dflash2"]))
            diffs = sum(1 for a, b in zip(o["nospec"][:n], o["dflash2"][:n]) if a != b)
            parity = f"{n - diffs}/{n}"
        ref_ids = o.get("dflash2") or o.get("nospec") or []
        text = tok.decode(ref_ids)
        hit = pk in text[:120]
        print(f"{len(ids):>9,} | {pf_tps:>8.1f} t/s | {ttft_s:>6.3f}s | {ns_tps:>7.1f} t/s | {df_tps:>8.1f} t/s | {acc:>6.2f} | {parity:>8} | {'PASS' if hit else 'FAIL':>6}")
        if not hit:
            print(f"    [NEEDLE MISS] expected {pk}, got head: {text[:160]!r}")
    print("=" * 108)
    print(f"Total benchmark wall time: {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
