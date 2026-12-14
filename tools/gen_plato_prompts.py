#!/usr/bin/env python3
"""Generate a diverse 120-prompt corpus tailored to Cliff's real workloads
(coding, refactoring, embedded MCUs, systems/GPU prose, JSON/schemas, math/reasoning)
for Plato-v4 DFlash2 hidden-tap rollout capture."""
import sys
from transformers import AutoTokenizer

TOK_DIR = r"E:\models\qwen4-35b-a3b\qwen4_fast\tokenizer-compat"

PROMPTS = [
    # --- Coding & Algorithms (Python, C++, Rust, HIP/CUDA) ---
    "Write a Python LRU cache class with O(1) get/put using a doubly linked list and dict, with full type hints.",
    "Implement a lock-free SPSC ring buffer in C++17 using std::atomic with acquire/release ordering.",
    "Write a Rust parser for a minimal INI file format returning Result<HashMap<String, HashMap<String, String>>, ParseError>.",
    "Write a Python async rate limiter using a token bucket algorithm supporting burst capacity and asyncio.Lock.",
    "Implement Dijkstra's shortest path in Python using heapq and reconstruct the path for weighted directed graphs.",
    "Write a C++17 binary search tree iterator (in-order) using an explicit stack with zero recursion.",
    "Write a Python decorator retry(max_attempts, backoff_base, exceptions) that handles both sync and async functions.",
    "Implement a compact bitset class in Rust with set, clear, test, count_ones, and bitwise AND/OR/XOR.",
    "Write a HIP/CUDA kernel for parallel warp-level softmax over rows of length 1024 in FP32.",
    "Write a Python script using sqlite3 with FTS5 to index markdown documents and support prefix search with BM25 ranking.",
    "Implement a minimal HTTP/1.1 request parser in C++17 handling method, path, headers, and Content-Length body.",
    "Write a Python function to topologically sort a DAG using Kahn's algorithm and detect cycles with a clear error message.",
    "Implement a thread pool in C++17 with std::future submit() and graceful shutdown.",
    "Write a Python generator that streams NDJSON from a large file, filters by a predicate, and batches records.",
    "Implement a persistent immutable singly linked list in Rust using std::rc::Rc.",
    "Write a C function for CRC-32 (IEEE 802.3) with both table-driven and bitwise implementations.",
    "Write a Python CLI using argparse that diffs two JSON files recursively and prints structured path changes.",
    "Implement a fast 2D spatial hash grid in Python for nearest-neighbor circle collision queries.",
    "Write a C++17 arena allocator with alignment support and reset().",
    "Implement a minimal BPE tokenizer encoder/decoder in pure Python given merges and vocab dicts.",
    # --- Embedded / Firmware / Hardware / Microchip MCU ---
    "Write bare-metal C initialization code for an ARM Cortex-M23 SysTick timer generating a 1 ms tick at 48 MHz.",
    "Explain the difference between SPI Mode 0, 1, 2, and 3 and show a clean C state machine for DMA-driven SPI master transfers.",
    "Write a C driver skeleton for reading an I2C temperature sensor (TMP117) with proper NACK recovery and bus-clear sequence.",
    "Explain how CAN FD differs from classic CAN 2.0B in frame format, bit-rate switching, and payload sizing.",
    "Write a fixed-point Q15 PID controller in C with anti-windup clamping and derivative filtering.",
    "Explain how a SAR ADC works on a 32-bit MCU, including sample-and-hold settling time and source impedance limits.",
    "Write a C circular DMA UART RX driver using idle-line detection and zero-copy ring buffer head/tail pointers.",
    "Explain SWD vs JTAG debugging on Cortex-M MCUs and how flash breakpoints differ from hardware FPB comparators.",
    "Write a C state machine for debouncing 8 GPIO buttons simultaneously using vertical counters.",
    "Explain linker script sections (.text, .rodata, .data, .bss, .noinit) and how startup code copies .data from flash to SRAM.",
    "Write a KiCad PCB layout checklist for a 4-layer board with an STM32/PIC32 MCU, USB-C, and a switching buck regulator.",
    "Explain how QEMU/Renode silicon digital twins model memory-mapped peripherals and interrupt controllers.",
    "Write a C implementation of COBS (Consistent Overhead Byte Stuffing) encode and decode for framed serial protocols.",
    "Explain hardware watchdog timers, windowed watchdogs, and safe reset-cause diagnostics in embedded firmware.",
    "Write a Python script using pyserial to flash a custom UART bootloader protocol with packet ACKs and CRC16.",
    # --- Systems / GPU / ML Inference / Compilers ---
    "Explain how Gated DeltaNet linear attention maintains O(1) memory per token compared to standard softmax KV cache.",
    "Explain why Mixture-of-Experts (MoE) decode is memory-bandwidth bound at batch size 1 and compute-bound at large batch sizes.",
    "Compare GGML IQ4_XS, IQ3_XXS, Q4_K, and Q8_0 quantization formats in terms of block size, bits per weight, and dequant cost.",
    "Explain speculative decoding rejection sampling and why greedy verification guarantees bit-exact 0-diff output.",
    "Explain how AMD RDNA3 Wave32, LDS bank conflicts, and WMMA 16x16x16 matrix instructions work.",
    "Compare CUDA Graphs vs HIP Graphs on Windows WDDM and explain where command buffer submission latency comes from.",
    "Explain how FlashAttention tiles Q, K, V in SRAM using online softmax rescaling to avoid materializing the NxN matrix.",
    "Explain knowledge distillation for speculative draft models (EAGLE / DFlash) using target hidden state taps.",
    "Compare INT8 and FP8 KV cache quantization, including per-head vs per-group scaling and outlier handling.",
    "Explain how RoPE (Rotary Position Embeddings) encodes relative position via complex rotations and how YaRN extends context.",
    "Explain PCIe Gen4 x16 bandwidth bottlenecks when spilling MoE experts to unified/pinned host RAM.",
    "Explain how LLVM lowers warp/wavefront shuffles to AMD DPP quad_perm vs ds_bpermute instructions.",
    "Compare Cloudflare Workers + Durable Objects SQLite vs traditional Postgres + Redis for low-latency global APIs.",
    "Explain how SQLite FTS5 inverted indexes and BM25 ranking work internally.",
    "Explain the difference between L1, L2, and Infinity Cache on RDNA3 GPUs during GEMV workloads.",
    # --- JSON / Structured Outputs / Tool Calling ---
    "Return a JSON object defining an OpenAPI 3.1 schema for a hardware inventory REST API with parts, stock, and footprints.",
    "Return a JSON array of 6 common DC-DC converter topologies with fields: name, vin_vout_relation, isolated, efficiency_range, typical_app.",
    "Return a JSON schema for a CNC G-code job manifest including machine, tool_table, stock_mm, and operations.",
    "Convert the following spec into clean JSON: 3D printer profile for Bambu P1S with 0.4mm nozzle, PETG, 250C hotend, 70C bed, 0.2mm layer, 15% gyroid infill.",
    "Return a JSON array of 5 Rust crates for CLI and async web development with name, category, and one-sentence summary.",
    "Return a JSON configuration for a multi-stage GitHub Actions CI pipeline testing a Python and C++ monorepo.",
    "Return a JSON table comparing 5 sorting algorithms with fields: name, best, average, worst, space, stable.",
    "Generate a valid JSON-RPC 2.0 tool call schema for an MCP server that queries MCU datasheet registers.",
    "Return a JSON array of 4 wireless protocols (BLE, Thread, Zigbee, Wi-Fi 6) with frequency, max_rate, range, and power_profile.",
    "Return a structured JSON troubleshooting tree for diagnosing a non-booting custom MCU PCB.",
    # --- Math / Physics / Engineering Reasoning ---
    "Derive the tip deflection formula for a cantilevered Euler-Bernoulli beam of length L with uniform load w and flexural rigidity EI.",
    "A buck converter steps 24V down to 3.3V at 2A with 500 kHz switching frequency. Calculate the minimum inductance for 30% peak-to-peak ripple current.",
    "Solve the recurrence T(n) = 2T(n/2) + n log n using recursion trees and state the tight asymptotic bound.",
    "Calculate the RC low-pass filter cutoff frequency for R = 4.7 kOhm and C = 10 nF, and find the attenuation in dB at 20 kHz.",
    "Prove that the sum of the first n odd positive integers equals n^2 both algebraically and by induction.",
    "A GPU has 960 GB/s memory bandwidth and 122 TFLOPS FP16 compute. What is its arithmetic intensity ridge point in FLOPs/byte?",
    "Given an MoE model with 35B total params, 3B active params, 4.25 bits/weight, estimate theoretical peak tok/s at 960 GB/s for batch=1.",
    "Calculate the trace width needed on 1 oz copper outer layer for 3A continuous current with 10C temperature rise using IPC-2221.",
    "Explain Bayes' theorem with a concrete medical diagnostic test example (1% prevalence, 99% sensitivity, 95% specificity) and compute the posterior.",
    "Derive the steady-state temperature of a MOSFET dissipating 2.5W with R_theta_JA = 42 C/W at 25C ambient.",
    # --- Refactoring / Editing / Reviewing ---
    "Refactor this Python code to be clean, typed, and avoid O(n^2) string concatenation:\n```python\ndef build_csv(rows):\n    s = ''\n    for r in rows:\n        line = ''\n        for i in range(len(r)):\n            if i > 0: line = line + ','\n            line = line + str(r[i])\n        s = s + line + '\\n'\n    return s\n```",
    "Find and fix all bugs in this C ring buffer:\n```c\ntypedef struct { uint8_t buf[64]; int head, tail; } rb_t;\nint rb_push(rb_t *r, uint8_t v) { if ((r->head + 1) % 64 == r->tail) return -1; r->buf[r->head++] = v; return 0; }\nint rb_pop(rb_t *r, uint8_t *v) { if (r->head == r->tail) return -1; *v = r->buf[r->tail++]; return 0; }\n```",
    "Convert this synchronous Python requests fetcher to async httpx with semaphore concurrency limit of 8 and per-request timeout:\n```python\ndef fetch_all(urls):\n    out = []\n    for u in urls:\n        out.append(requests.get(u).text)\n    return out\n```",
    "Optimize this SQL query and explain which composite index to add:\n```sql\nSELECT user_id, COUNT(*) FROM events WHERE status = 'done' AND created_at >= '2026-01-01' GROUP BY user_id ORDER BY COUNT(*) DESC LIMIT 20;\n```",
    "Review this C++ snippet for undefined behavior and memory safety issues:\n```cpp\nconst char* make_greeting(const std::string& name) { std::string s = \"Hello, \" + name; return s.c_str(); }\n```",
    # --- Concise Prose / Explanations / Everyday Technical Q&A ---
    "Explain the CAP theorem in 3 tight paragraphs with concrete examples of CP vs AP databases.",
    "Summarize the key differences between TCP and QUIC (HTTP/3) for mobile and high-loss networks.",
    "Explain why B-trees are preferred over red-black trees for on-disk database indexes.",
    "Explain how Git stores commits, trees, blobs, and packfiles under .git/objects.",
    "Explain how WebAssembly (WASM) sandboxing and linear memory work compared to native shared libraries.",
    "Compare PETG, ASA, and PA-CF filaments for functional robotics brackets printed on an enclosed CoreXY printer.",
    "Explain how Kalman filters fuse noisy IMU gyro and accelerometer data compared to a complementary filter.",
    "Explain the difference between symmetric (AES-GCM) and asymmetric (Ed25519/X25519) cryptography in TLS 1.3.",
    "Explain why floating-point addition is not associative and how that breaks deterministic parallel reductions on GPUs.",
    "Explain how virtual memory page tables, TLBs, and huge pages affect large-model inference latency.",
    "Give a concise troubleshooting guide for diagnosing I2C bus lockups with a logic analyzer.",
    "Explain how event loops, epoll/IOCP, and non-blocking sockets enable 100k concurrent connections on one thread.",
    "Compare LoRA, QLoRA, and full fine-tuning in terms of VRAM, trainable parameters, and catastrophic forgetting.",
    "Explain how Reed-Solomon error correction codes work at a high level and where they are used.",
    "Explain why lithium-ion cells need constant-current / constant-voltage (CC/CV) charging and cell balancing.",
    "Write a concise comparison of CMake, Meson, and Cargo for cross-platform C++/Rust projects.",
    "Explain how branch prediction and speculative execution work in modern out-of-order CPUs.",
    "Explain the difference between mutexes, spinlocks, reader-writer locks, and RCU in systems programming.",
    "Explain how Gaussian splatting renders 3D scenes in real time compared to NeRF ray marching.",
    "Give 5 practical rules for writing fast, cache-friendly C++ data structures (SoA vs AoS, alignment, prefetching).",
]


def main():
    out_path = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    lines = []
    # Mix high-reasoning (default Plato-v4 style) + low-reasoning (fast API style)
    for idx, p in enumerate(PROMPTS):
        if idx % 3 == 0:
            msgs = [{"role": "system", "content": "Reasoning effort is set to low."}, {"role": "user", "content": p}]
        else:
            msgs = [{"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(text, add_special_tokens=False)
        lines.append(",".join(map(str, ids)))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tokenized Plato-v4 training prompts to {out_path}", flush=True)


if __name__ == "__main__":
    main()
