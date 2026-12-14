#!/usr/bin/env python3
"""
End-to-end exactness & speed verification harness for qwen4_fast (zero-Python C++/CUDA).
Encodes canonical prompts with Qwen4's official tokenizer, runs qwen4_fast in both
nospec and dflash2 modes, checks 100% token-for-token lossless parity, and decodes output.
"""
import os
import subprocess
import sys

def load_tokenizer(path="/root/models/qwen4_nvfp4"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(f"{path}/tokenizer.json")
        class _Wrap:
            def encode(self, s): return t.encode(s).ids
            def decode(self, ids): return t.decode(ids)
        return _Wrap()

PROMPTS = [
    ("code", "Write a fast, complete Python implementation of a Fenwick tree (Binary Indexed Tree) with range sum queries, point updates, and binary lifting search. Include docstrings and examples:\n\n```python\n"),
    ("math", "Solve step by step: A train leaves Station A at 9:00 AM traveling at 72 km/h. Another train leaves Station B (396 km away) at 9:30 AM traveling toward Station A at 90 km/h. At what exact time do they meet, and how far from Station A? Show every step clearly."),
    ("reason", "Explain in detail how NVIDIA Blackwell NVFP4 micro-scaling (E2M1 with block-16 FP8 E4M3 scales) differs from MXFP8 (block-32 UE8M0 scales) and why MoE speculative decoding becomes memory-bandwidth bound due to expert-union blowup."),
    ("edit", "Refactor the following Python class to add full type annotations and a `range_sum(left, right)` method while keeping every existing method, docstring, and comment intact:\n\n```python\nclass FenwickTree:\n    \"\"\"Fenwick tree (Binary Indexed Tree) for prefix sums.\"\"\"\n\n    def __init__(self, n):\n        self.n = n\n        self.tree = [0] * (n + 1)\n\n    def add(self, index, delta):\n        \"\"\"Add delta to element at 1-based index.\"\"\"\n        i = index\n        while i <= self.n:\n            self.tree[i] += delta\n            i += i & -i\n\n    def prefix_sum(self, index):\n        \"\"\"Return sum of elements [1..index].\"\"\"\n        s = 0\n        i = index\n        while i > 0:\n            s += self.tree[i]\n            i -= i & -i\n        return s\n```\n\nRefactored code:\n```python\n"),
    ("json", "Extract a strict JSON product listing and trust-and-safety review matching this exact schema:\n{\"title\": string, \"brand\": string, \"category\": string, \"condition\": string, \"price_usd\": number, \"currency\": \"USD\", \"attributes\": {\"color\": string, \"storage_gb\": number, \"battery_health_pct\": number, \"includes_box\": boolean, \"includes_charger\": boolean}, \"safeguard\": {\"status\": \"approved\"|\"review\"|\"rejected\", \"risk_score\": number, \"policy_flags\": [string], \"summary\": string}}\n\nSeller input:\nTitle: Apple iPhone 15 Pro 256GB Natural Titanium Unlocked Mint w/ Box & USB-C Cable\nPrice: $749\nNotes: Bought Nov 2024, battery health 96%, zero scratches on screen or frame, original box and braided USB-C cable included, no wall adapter, IMEI clean, carrier unlocked.\n\nStrict JSON output:\n```json\n"),
]

def main():
    max_new = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 256
    extra = sys.argv[2:] if (len(sys.argv) > 1 and sys.argv[1].isdigit()) else sys.argv[1:]

    tok_path = "/root/models/qwen4_nvfp4"
    bin_path = "./qwen4_fast" if os.path.exists("./qwen4_fast") else "/root/qwen4_engine/qwen4_fast"
    passthrough_kv = []
    i = 0
    while i < len(extra):
        if extra[i] == "--tokenizer" and i + 1 < len(extra):
            tok_path = extra[i + 1]; i += 2; continue
        if extra[i] == "--bin" and i + 1 < len(extra):
            bin_path = extra[i + 1]; i += 2; continue
        if extra[i] in ("--model", "--dflash", "--ple-dir") and i + 1 < len(extra):
            passthrough_kv.extend([extra[i], extra[i + 1]]); i += 2; continue
        i += 1

    tok = load_tokenizer(tok_path)
    sel = PROMPTS[:1] if "--quick" in extra else PROMPTS
    encoded = [(name, tok.encode(prompt)) for name, prompt in sel]
    ids_list_arg = ";".join(",".join(str(x) for x in ids) for _, ids in encoded)

    mode = "all" if "--all" in extra else "both"
    cmd = [bin_path, "--mode", mode, "--ids-list", ids_list_arg, "--max-new", str(max_new)] + passthrough_kv
    i = 0
    while i < len(extra):
        f = extra[i]
        if f in ("--df-bf16", "--df-fp8-lm", "--no-df-nvfp4-mlp", "--df-nvfp4-attn",
                 "--fp8-lmhead", "--nvfp4-lmhead", "--jmeans-lmhead", "--jmeans-fp8",
                 "--fp6", "--fp4", "--dense-bf16", "--hc-bf16",
                 "--shared-bf16", "--shared-fp8", "--shared-mxfp8",
                 "--attn-mxfp8", "--attn-mxfp6", "--attn-nvfp4",
                 "--moe-w4a4", "--no-moe-w4a4", "--no-hc-16split", "--no-hc-up-nosplit",
                 "--no-pdl", "--no-l2pin", "--l2pin", "--quiet", "--no-chunked-prefill",
                 "--no-qsa-sparse", "--qsa-sparse"):
            cmd.append(f)
        elif f in ("--df-vocab", "--stop-ids", "--max-seq", "--kv") and i + 1 < len(extra):
            cmd.extend([f, extra[i + 1]])
            i += 1
        i += 1
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("STDOUT:", p.stdout)
        print("STDERR:", p.stderr)
        sys.exit(p.returncode)

    cur_idx = -1
    results = {}
    for line in p.stdout.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            cur_idx = int(line.split()[2])
            name, ids = encoded[cur_idx]
            print(f"\n================ PROMPT [{name}] ({len(ids)} tokens) ================", flush=True)
            results[cur_idx] = [None, None, None]
        elif line.startswith("ALL_NOSPEC_IDS:"):
            if cur_idx < 0: cur_idx = 0; results[0] = [None, None, None]
            results[cur_idx][0] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        elif line.startswith("ALL_DFLASH2_IDS:"):
            if cur_idx < 0: cur_idx = 0; results[0] = [None, None, None]
            results[cur_idx][1] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        elif line.startswith("ALL_HYBRID_IDS:"):
            if cur_idx < 0: cur_idx = 0; results[0] = [None, None, None]
            results[cur_idx][2] = [int(x) for x in line.split(":", 1)[1].split(",") if x]
        else:
            print(" ", line)

    for idx, (name, _) in enumerate(encoded):
        nospec_ids, dflash_ids, hybrid_ids = results.get(idx, [None, None, None])
        if nospec_ids and dflash_ids:
            n = min(len(nospec_ids), len(dflash_ids))
            mismatches = [i for i in range(n) if nospec_ids[i] != dflash_ids[i]]
            print(f"\n[{name}] PARITY (nospec vs dflash2): {n - len(mismatches)}/{n} identical"
                  + (f" (first diff idx {mismatches[0]}: {nospec_ids[mismatches[0]]} vs {dflash_ids[mismatches[0]]})" if mismatches else "  [100.000% BIT-EXACT!]"))
        if dflash_ids and hybrid_ids:
            n = min(len(dflash_ids), len(hybrid_ids))
            mismatches = [i for i in range(n) if dflash_ids[i] != hybrid_ids[i]]
            print(f"[{name}] PARITY (dflash2 vs hybrid): {n - len(mismatches)}/{n} identical"
                  + (f" (first diff idx {mismatches[0]})" if mismatches else "  [100.000% BIT-EXACT!]"))
        if dflash_ids:
            print(f"  [{name}] Output preview: {tok.decode(dflash_ids[:70])[:240]!r}")

if __name__ == "__main__":
    main()
