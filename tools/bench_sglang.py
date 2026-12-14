import json, time
import sglang as sgl

PROMPTS = [
    ("code", "Write a fast, complete Python implementation of a Fenwick tree (Binary Indexed Tree) with range sum queries, point updates, and binary lifting search. Include docstrings and examples:\n\n```python\n"),
    ("math", "Solve step by step: A train leaves Station A at 9:00 AM traveling at 72 km/h. Another train leaves Station B (396 km away) at 9:30 AM traveling toward Station A at 90 km/h. At what exact time do they meet, and how far from Station A? Show every step clearly."),
    ("reason", "Explain in detail how NVIDIA Blackwell NVFP4 micro-scaling (E2M1 with block-16 FP8 E4M3 scales) differs from MXFP8 (block-32 UE8M0 scales) and why MoE speculative decoding becomes memory-bandwidth bound due to expert-union blowup."),
]

def run_mode(name, spec_kwargs):
    print(f"\n================ SGLang 1.0.0 [{name}] ================", flush=True)
    t_load0 = time.perf_counter()
    eng = sgl.Engine(
        model_path="/root/models/qwen4_nvfp4",
        trust_remote_code=True,
        json_model_override_args='{"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}}',
        quantization="modelopt_mixed",
        ple_offload_embedding=True,
        ple_offload_backend="pinned",
        tp_size=1,
        mem_fraction_static=0.55,
        disable_radix_cache=True,
        max_running_requests=16,
        context_length=8192,
        random_seed=42,
        **spec_kwargs,
    )
    print(f"Engine loaded in {time.perf_counter()-t_load0:.1f}s", flush=True)
    _ = eng.generate(["Hello world"], {"temperature": 0.0, "max_new_tokens": 32})
    results = {}
    for pname, prompt in PROMPTS:
        t0 = time.perf_counter()
        out = eng.generate([prompt], {"temperature": 0.0, "max_new_tokens": 256})
        dt = time.perf_counter() - t0
        meta = out[0]["meta_info"]
        ntok = meta["completion_tokens"]
        tps = ntok / dt
        keep = {k: meta.get(k) for k in ["prompt_tokens", "completion_tokens", "spec_verify_ct", "spec_accept_length", "e2e_latency"]}
        print(f"  [{pname:6s}] {ntok:3d} toks in {dt*1000:7.1f} ms -> {tps:6.1f} tok/s | {keep}", flush=True)
        results[pname] = {
            "prompt": prompt,
            "text": out[0]["text"],
            "completion_tokens": ntok,
            "wall_s": dt,
            "tok_per_s": tps,
            "meta": keep,
        }
    eng.shutdown()
    return results

if __name__ == "__main__":
    all_res = {}
    all_res["sglang_nospec"] = run_mode("no-spec", {})
    try:
        all_res["sglang_dflash2"] = run_mode("DFlash2", {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": "/root/models/dflash2",
            "speculative_dflash_block_size": 8,
            "speculative_draft_kv_cache_dtype": "bf16",
            "speculative_use_block_verification": True,
        })
    except Exception as e:
        print("DFlash2 SGLang error:", e, flush=True)
        all_res["sglang_dflash2_err"] = str(e)
    with open("/root/qwen4_engine/sglang_baseline.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved /root/qwen4_engine/sglang_baseline.json!", flush=True)
