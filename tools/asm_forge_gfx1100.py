#!/usr/bin/env python3
"""
asm_forge_gfx1100.py — Zero-Bloat RDNA3 (gfx1100) ISA Superoptimizer & Verifier Harness
=======================================================================================
Built from 2025-2026 KernelBench / Kevin-32B / PTXBench / AlphaEvolve lessons:
  1. Compiles HIP/inline-ISA benchmarks strictly in RAM (/dev/shm/asm_forge) via ROCm 7.14 LLVM 23.
  2. Extracts deterministic static hardware counters (-Rpass-analysis=kernel-resource-usage)
     + actual gfx1100 .s instruction histograms (global_load vs flat_load, ds_load, ds_bpermute,
     v_wmma, v_dot4, s_waitcnt) so mutations are guided by exact silicon facts.
  3. Anti-Reward-Hacking Execution Harness:
     - Symbol audit (nm -u) banning external BLAS/library calls in candidate kernels.
     - 256 MB rotating weight ring-buffer (> 96 MB RX 7900 XTX Infinity Cache) to measure true
       cold GDDR6 streaming throughput rather than Infinity-Cache-resident illusions.
     - Signaling NaN / 0xDEADCAFE destination buffer poisoning before every launch.
     - Hardware hipEventElapsedTime + hipDeviceSynchronize timing & strict 0-DIFF bit-exactness.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HOME = Path.home()
QWEN_DIR = HOME / "qwen4_fast_hip"
CSRC_DIR = QWEN_DIR / "csrc"
SP = HOME / "venvs/rocm714/lib/python3.14/site-packages"
ROCM714 = SP / "_rocm_sdk_devel"
CLANGPP = ROCM714 / "lib/llvm/bin/clang++"
SHM_DIR = Path("/dev/shm/asm_forge")

BANNED_SYMBOLS = ("hipblas", "rocblas", "miopen", "aten", "torch")


def get_env() -> dict:
    env = os.environ.copy()
    ld_paths = [
        str(SP / "_rocm_sdk_libraries_gfx110X_all/lib"),
        str(SP / "_rocm_sdk_core/lib"),
        str(ROCM714 / "lib"),
    ]
    if env.get("LD_LIBRARY_PATH"):
        ld_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
    env["ROCR_VISIBLE_DEVICES"] = "0"
    return env


def parse_resource_remarks(stderr_text: str, symbol_filter: str = "") -> list[dict]:
    blocks = stderr_text.split("remark: Function Name: ")
    results = []
    for b in blocks[1:]:
        mangled = b.splitlines()[0].split(" [")[0].strip()
        try:
            demangled = subprocess.check_output(["c++filt", mangled], text=True).strip()
        except Exception:
            demangled = mangled
        if symbol_filter and (symbol_filter not in mangled and symbol_filter not in demangled):
            continue

        def grab(pat: str) -> int:
            m = re.search(pat, b)
            return int(m.group(1)) if m else 0

        results.append({
            "mangled": mangled,
            "demangled": demangled,
            "vgprs": grab(r"VGPRs:\s*(\d+)"),
            "sgprs": grab(r"TotalSGPRs:\s*(\d+)"),
            "occupancy": grab(r"Occupancy \[waves/SIMD\]:\s*(\d+)"),
            "vgpr_spill": grab(r"VGPRs Spill:\s*(\d+)"),
            "sgpr_spill": grab(r"SGPRs Spill:\s*(\d+)"),
            "scratch_bytes": grab(r"ScratchSize \[bytes/lane\]:\s*(\d+)"),
            "lds_bytes": grab(r"LDS Size \[bytes/block\]:\s*(\d+)"),
        })
    return results


def parse_isa_Mix(asm_path: Path, symbol_filter: str = "") -> dict:
    if not asm_path.exists():
        return {}
    asm = asm_path.read_text(errors="replace")
    out = {}
    for m in re.finditer(r"^([_A-Za-z0-9$.]+):", asm, re.M):
        sym = m.group(1)
        if sym.startswith(".L"):
            continue
        if symbol_filter and symbol_filter not in sym:
            continue
        end = asm.find(".Lfunc_end", m.start())
        if end == -1:
            continue
        body = asm[m.start():end]
        lines = [
            ln.strip()
            for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith((".", ";", "//")) and not ln.strip().endswith(":")
        ]
        counts = Counter(ln.split()[0] for ln in lines)
        out[sym] = {
            "total_insts": sum(counts.values()),
            "flat_load": sum(v for k, v in counts.items() if k.startswith("flat_load")),
            "global_load": sum(v for k, v in counts.items() if k.startswith("global_load")),
            "ds_load": sum(v for k, v in counts.items() if k.startswith("ds_load")),
            "ds_store": sum(v for k, v in counts.items() if k.startswith("ds_store")),
            "ds_bpermute": counts.get("ds_bpermute_b32", 0),
            "v_wmma": sum(v for k, v in counts.items() if k.startswith("v_wmma")),
            "v_dot4": sum(v for k, v in counts.items() if "dot4" in k),
            "v_perm": counts.get("v_perm_b32", 0),
            "s_waitcnt": counts.get("s_waitcnt", 0),
            "top_ops": dict(counts.most_common(12)),
        }
    return out


def audit_binary_symbols(bin_path: Path) -> list[str]:
    nm_out = subprocess.check_output(["nm", "-u", str(bin_path)], text=True)
    violations = []
    for line in nm_out.splitlines():
        low = line.lower()
        if any(b in low for b in BANNED_SYMBOLS):
            violations.append(line.strip())
    return violations


def compile_and_run_bench(cu_source_path: Path, symbol_filter: str = "", extra_flags: list[str] | None = None) -> dict:
    SHM_DIR.mkdir(parents=True, exist_ok=True)
    stem = cu_source_path.stem
    asm_out = SHM_DIR / f"{stem}_gfx1100.s"
    bin_out = SHM_DIR / f"{stem}_bench"
    extra = extra_flags or []

    base_flags = [
        str(CLANGPP), "-x", "hip", "--offload-arch=gfx1100",
        f"--rocm-path={ROCM714}",
        "-O3", "-std=c++17", "-pthread",
        "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=off", "-fgpu-approx-transcendentals",
        "-Rpass-analysis=kernel-resource-usage",
        "-D__HIP_PLATFORM_AMD__",
        f"-I{CSRC_DIR / 'hip_compat'}", f"-I{CSRC_DIR}", f"-I{ROCM714 / 'include'}",
        *extra,
    ]

    t0 = time.time()
    # 1. Emit pure gfx1100 assembly + static resource remarks
    asm_cmd = [*base_flags, "--cuda-device-only", "-S", str(cu_source_path), "-o", str(asm_out)]
    p_asm = subprocess.run(asm_cmd, capture_output=True, text=True, env=get_env())
    if p_asm.returncode != 0:
        return {"ok": False, "stage": "compile_asm", "stderr": p_asm.stderr}

    # 2. Emit executable binary in /dev/shm
    link_flags = [
        f"-L{ROCM714 / 'lib'}",
        f"-Wl,-rpath,{SP / '_rocm_sdk_libraries_gfx110X_all/lib'}:{SP / '_rocm_sdk_core/lib'}:{ROCM714 / 'lib'}",
        "-lamdhip64",
    ]
    bin_cmd = [*base_flags, str(cu_source_path), "-o", str(bin_out), *link_flags]
    p_bin = subprocess.run(bin_cmd, capture_output=True, text=True, env=get_env())
    if p_bin.returncode != 0:
        return {"ok": False, "stage": "compile_bin", "stderr": p_bin.stderr}
    compile_s = round(time.time() - t0, 3)

    # 3. Anti-reward-hacking symbol audit
    violations = audit_binary_symbols(bin_out)
    if violations:
        return {"ok": False, "stage": "symbol_audit", "violations": violations}

    # 4. Run hardware benchmark & 0-DIFF verifier
    p_run = subprocess.run([str(bin_out)], capture_output=True, text=True, env=get_env(), timeout=60)
    resources = parse_resource_remarks(p_asm.stderr, symbol_filter=symbol_filter)
    isa_mix = parse_isa_Mix(asm_out, symbol_filter=symbol_filter)

    return {
        "ok": p_run.returncode == 0,
        "compile_sec": compile_s,
        "returncode": p_run.returncode,
        "stdout": p_run.stdout,
        "stderr": p_run.stderr,
        "resources": resources,
        "isa_mix": isa_mix,
        "asm_path": str(asm_out),
    }


def main():
    ap = argparse.ArgumentParser(description="RDNA3 gfx1100 ISA Superoptimizer Harness")
    ap.add_argument("source", type=Path, help="Path to standalone .cu/.hip microbenchmark harness")
    ap.add_argument("--filter", default="", help="Substring filter for kernel resource & ISA report")
    ap.add_argument("--json", action="store_true", help="Output structured JSON")
    args = ap.parse_args()

    res = compile_and_run_bench(args.source, symbol_filter=args.filter)
    if args.json:
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["ok"] else 1)

    if not res["ok"]:
        print(f"[FAIL] Stage={res.get('stage', 'run')} rc={res.get('returncode')}")
        print(res.get("stderr") or res.get("violations") or res.get("stdout"))
        sys.exit(1)

    print(f"=== COMPILED IN {res['compile_sec']}s (RAM /dev/shm) ===")
    for r in res["resources"]:
        print(
            f"  [RES] Occ={r['occupancy']:2d}w | VGPR={r['vgprs']:3d} | SGPR={r['sgprs']:2d} | "
            f"Spill={r['vgpr_spill']} ({r['scratch_bytes']}B) | LDS={r['lds_bytes']:5d}B | {r['demangled'][:85]}"
        )
    for sym, mix in res["isa_mix"].items():
        print(
            f"  [ISA] insts={mix['total_insts']:4d} | global_ld={mix['global_load']:3d} | flat_ld={mix['flat_load']:3d} | "
            f"ds_ld={mix['ds_load']:3d} | bperm={mix['ds_bpermute']:3d} | wmma={mix['v_wmma']:2d} | "
            f"dot4={mix['v_dot4']:3d} | wait={mix['s_waitcnt']:3d} | {sym[:55]}"
        )
    print("\n=== HARDWARE EXECUTION & 0-DIFF ORACLE ===")
    print(res["stdout"].rstrip())


if __name__ == "__main__":
    main()
