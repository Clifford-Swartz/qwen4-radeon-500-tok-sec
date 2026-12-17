// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <functional>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#define fseeko _fseeki64
#define ftello _ftelli64
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"

#if defined(__HIP_PLATFORM_AMD__) && !defined(_WIN32)
__attribute__((constructor)) static void q4iq_default_hip_device_env() {
    if (!getenv("ROCR_VISIBLE_DEVICES") && !getenv("HIP_VISIBLE_DEVICES")) {
        setenv("ROCR_VISIBLE_DEVICES", "0", 0);
    }
}
#endif

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }
static inline size_t align4096(size_t x) { return (x + 4095ULL) & ~4095ULL; }

struct PrepackCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t model_size;
    int64_t  model_mtime;
    uint64_t dflash_size;
    int64_t  dflash_mtime;
    uint64_t dense_slab_bytes;
    uint64_t s8tc_slab_bytes;
    uint64_t df_lm_q4_bytes;
    uint64_t df_slab_bytes;
    uint64_t df_cb_bytes;
    uint32_t flags;
    uint32_t reserved;
};
static constexpr uint32_t PREPACK_MAGIC = 0x50503451u; // "Q4PP"

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        fseeko(fp, (int64_t)file_off, SEEK_SET);
        size_t done = 0;
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64ULL << 20);
            size_t got = fread(p + done, 1, chunk, fp);
            if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
            done += got;
        }
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    const uint8_t** d_exp_ptrs = nullptr; // device array [256] of VRAM/UVA pointers!
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// Parse GGUF header of ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf to locate raw IQ4_NL tensor offset!
static uint64_t find_gguf_first_tensor_offset(const std::string& path, uint64_t& out_nbytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Cannot open PLE GGUF %s\n", path.c_str()); std::exit(1); }
    auto rd_u32 = [&]() { uint32_t v=0; if (fread(&v,4,1,f)!=1) exit(1); return v; };
    auto rd_u64 = [&]() { uint64_t v=0; if (fread(&v,8,1,f)!=1) exit(1); return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); fseeko(f, (int64_t)l, SEEK_CUR); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt==0||vt==1||vt==7) fseeko(f, 1, SEEK_CUR);
        else if (vt==2||vt==3)   fseeko(f, 2, SEEK_CUR);
        else if (vt==4||vt==5||vt==6) fseeko(f, 4, SEEK_CUR);
        else if (vt==10||vt==11||vt==12) fseeko(f, 8, SEEK_CUR);
        else if (vt==8) skip_str();
        else if (vt==9) {
            uint32_t et = rd_u32(); uint64_t n = rd_u64();
            for (uint64_t i=0; i<n; ++i) skip_val(et);
        }
    };
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "Not a valid GGUF: %s\n", path.c_str()); std::exit(1);
    }
    rd_u32(); // ver
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = rd_u64();
        std::string k(kl, '\0');
        if (fread(&k[0], 1, kl, f) != kl) exit(1);
        uint32_t vt = rd_u32();
        if (k == "general.alignment" && vt == 4) align = rd_u32();
        else skip_val(vt);
    }
    uint64_t toff = 0, numel = 1;
    uint32_t tt = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        skip_str();
        uint32_t nd = rd_u32();
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) ne *= rd_u64();
        uint32_t t = rd_u32();
        uint64_t o = rd_u64();
        if (i == 0) { toff = o; numel = ne; tt = t; }
    }
    uint64_t cur = (uint64_t)ftello(f);
    uint64_t data_start = (cur + align - 1) & ~(align - 1);
    fclose(f);
    out_nbytes = (numel / ggml_blck_size(tt)) * ggml_type_size(tt);
    return data_start + toff;
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
struct Qwen4IQEngine {
    cudaStream_t stream = nullptr;
    cudaStream_t ple_stream = nullptr;
    cudaEvent_t  ev_ple_fork = nullptr;
    cudaEvent_t  ev_ple_done = nullptr;
    cublasHandle_t cublas_h = nullptr;
    void* d_cublas_ws = nullptr;
    int max_seq = 65536;
    int max_groups = 16384;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256;
    int max_verify_T = 8;
    int idx_batch = 64;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    bool df_q4_mlp  = true;  // Phase 6: On-GPU 4-bit s8tc_tile_q4_0 DFlash2 MLP (saves 95 MiB VRAM + ~180 us/draft, ~0 accept loss!)
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = 96000; // Phase 6 default: cl100k_base 96K static shortlist + special control tokens + 512-tok dynamic prompt/history supplement!
    static constexpr int DF_SUPP_MAX_TILES = 32; // 512 dynamic prompt + rolling output supplement tokens!
    static constexpr int DF_SUPP_MAX_TOKS  = DF_SUPP_MAX_TILES * 16;
    static constexpr int DF_SUPP_PROMPT_CAP = 448; // 28 tiles prompt + 4 tiles (64 slots) rolling output supplement!

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (272.8 MiB)
    uint8_t* d_exp_vram     = nullptr;
    std::vector<uint8_t*> d_exp_vram_slabs;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on 12GB 4070)
    uint8_t* d_exp_uva_dev  = nullptr;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* d_df_cb_vram   = nullptr; // Phase 6: VRAM-resident pred_cb + succ_cb on >=20GB GPUs (eliminates 14 PCIe round-trips/draft!)
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb on <20GB GPUs
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (10.73 GiB: mmap + hipHostRegister on Linux, fallback hipHostMalloc)
    uint8_t* h_ple_uva      = nullptr;
    void*    h_ple_mmap     = nullptr;
    size_t   h_ple_mmap_sz  = 0;
    int      ple_mmap_fd    = -1;
    const block_iq4_nl* d_ple_tbl = nullptr;

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    float* d_gdn_preconv[30]{};           // [8, 8192]
    float** d_gdn_conv_ptrs = nullptr;
    float** d_gdn_preconv_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [8, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [8]
    int*     d_pos        = nullptr; // [1]
    float*   d_ext_embed  = nullptr; // [pf_chunk, 2048] optional duplex fused_embeds
    bool     use_ext_embed = false;
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    int   *d_fuse_cnt = nullptr;    // [1024] self-resetting atomic retirement counters for RDNA3 fused graph kernels
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;
    float* d_sh_gate_part = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    s8tc_tile_q4_0* d_df_lm_supp_q4 = nullptr; // [32, 64] dynamic prompt+history supplement Q4_0 tiles (0.56 MiB)
    int* d_df_supp_ids     = nullptr;          // [512] true token IDs (-1 if unused)
    int* d_df_n_supp_tiles = nullptr;          // [1] active supplement tiles (0..32)
    std::vector<int> h_df_supp_ids;
    std::unordered_map<int, int> df_supp_map;
    int h_df_n_supp_tiles = 0;
    int df_supp_prompt_cnt = 0;
    int df_supp_ring_idx   = 0;

    // CUDA Graphs (0 CPU launch overhead for T=1/8/16/32/64, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    bool graphs_captured = false;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // 2-Slot Zero-VRAM Host-RAM Prefix Cache (Slot 0: system prompt/tools; Slot 1: rolling turn history)
    struct PrefixSnap {
        std::vector<int64_t> ids;
        int pos = 0;
        int df_ctx_len = 0;
        int64_t ple_prev[2]{PLE_EOS_ID, PLE_EOS_ID};
        std::vector<uint16_t> ple_conv;   // [9 * HC_DIM]
        std::vector<float>    gdn_state;  // [30 * 32 * 128 * 128]
        std::vector<float>    gdn_conv;   // [30 * 3 * GDN_QKV_DIM]
        std::vector<uint16_t> idx_tail;   // [NUM_QSA_LAYERS * 3 * 128]
        std::vector<uint16_t> df_k;       // [DF_NUM_LAYERS * DF_SLIDING_WIN * 2 * 128]
        std::vector<uint16_t> df_v;       // [DF_NUM_LAYERS * DF_SLIDING_WIN * 2 * 128]
        bool valid = false;
    };
    PrefixSnap prefix_snaps[2];
    std::vector<int64_t> kv_valid_ids;
    bool enable_prefix_cache = true;
    int last_prefix_hit_len = 0;

    void save_prefix_snap(PrefixSnap& s, const std::vector<int64_t>& ids, int pos) {
        if (pos <= 0 || (pos & 3) != 0) return;
        s.ids.assign(ids.begin(), ids.begin() + pos);
        s.pos = pos;
        s.df_ctx_len = df_ctx_len;
        s.ple_conv.resize(9 * HC_DIM);
        s.gdn_state.resize((size_t)30 * 32 * 128 * 128);
        s.gdn_conv.resize((size_t)30 * 3 * GDN_QKV_DIM);
        s.idx_tail.resize((size_t)NUM_QSA_LAYERS * 3 * 128);
        CUDA_CHECK(cudaMemcpyAsync(s.ple_prev, d_ple_prev, sizeof(s.ple_prev), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.ple_conv.data(), d_ple_conv_state, s.ple_conv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(s.gdn_state.data() + (size_t)i * 32 * 128 * 128, d_gdn_state[i],
                (size_t)32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.gdn_conv.data() + (size_t)i * 3 * GDN_QKV_DIM, d_gdn_conv_state[i],
                (size_t)3 * GDN_QKV_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(s.idx_tail.data() + (size_t)q * 3 * 128, d_idx_tail[q],
                (size_t)3 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        if (has_dflash) {
            size_t df_layer_elems = (size_t)DF_SLIDING_WIN * 2 * 128;
            s.df_k.resize((size_t)DF_NUM_LAYERS * df_layer_elems);
            s.df_v.resize((size_t)DF_NUM_LAYERS * df_layer_elems);
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(s.df_k.data() + (size_t)l * df_layer_elems, d_df_k_cache[l],
                    df_layer_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.df_v.data() + (size_t)l * df_layer_elems, d_df_v_cache[l],
                    df_layer_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        s.valid = true;
    }

    void restore_prefix_snap(const PrefixSnap& s) {
        cur_pos = s.pos;
        df_ctx_len = s.df_ctx_len;
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, s.ple_prev, sizeof(s.ple_prev), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, s.ple_conv.data(), s.ple_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], s.gdn_state.data() + (size_t)i * 32 * 128 * 128,
                (size_t)32 * 128 * 128 * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], s.gdn_conv.data() + (size_t)i * 3 * GDN_QKV_DIM,
                (size_t)3 * GDN_QKV_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], s.idx_tail.data() + (size_t)q * 3 * 128,
                (size_t)3 * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        }
        if (has_dflash && !s.df_k.empty()) {
            size_t df_layer_elems = (size_t)DF_SLIDING_WIN * 2 * 128;
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(d_df_k_cache[l], s.df_k.data() + (size_t)l * df_layer_elems,
                    df_layer_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_v_cache[l], s.df_v.data() + (size_t)l * df_layer_elems,
                    df_layer_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
    }

    // Complete host snapshot of ALL recurrent + QSA KV state so --duplex-bridge can run
    // unthrottled Gear-2 text/tool generation (`op == 3`) on the exact same resident weights
    // without disturbing a single slot of the live 80 ms voice session!
    struct FullDuplexSnap {
        int pos = 0;
        int64_t ple_prev[2]{};
        std::vector<uint16_t> ple_conv;
        std::vector<float>    gdn_state;
        std::vector<float>    gdn_conv;
        std::vector<uint8_t>  k_cache[NUM_QSA_LAYERS];
        std::vector<uint8_t>  v_cache[NUM_QSA_LAYERS];
        std::vector<uint16_t> k_scales[NUM_QSA_LAYERS];
        std::vector<uint16_t> v_scales[NUM_QSA_LAYERS];
        std::vector<int8_t>   idx_k_grp[NUM_QSA_LAYERS];
        std::vector<float>    idx_k_sc[NUM_QSA_LAYERS];
        std::vector<uint16_t> idx_tail;
    };

    void save_full_duplex_state(FullDuplexSnap& s) {
        s.pos = cur_pos;
        s.ple_conv.resize(9 * HC_DIM);
        s.gdn_state.resize((size_t)30 * 32 * 128 * 128);
        s.gdn_conv.resize((size_t)30 * 3 * GDN_QKV_DIM);
        s.idx_tail.resize((size_t)NUM_QSA_LAYERS * 3 * 128);
        CUDA_CHECK(cudaMemcpyAsync(s.ple_prev, d_ple_prev, sizeof(s.ple_prev), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(s.ple_conv.data(), d_ple_conv_state, s.ple_conv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(s.gdn_state.data() + (size_t)i * 32 * 128 * 128, d_gdn_state[i],
                (size_t)32 * 128 * 128 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.gdn_conv.data() + (size_t)i * 3 * GDN_QKV_DIM, d_gdn_conv_state[i],
                (size_t)3 * GDN_QKV_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        size_t n_tok = (size_t)std::max(0, s.pos);
        size_t n_grp = (size_t)((std::max(0, s.pos) + 3) / 4);
        size_t kv_row_bytes = (kv_mode == 0) ? (2 * 256 * sizeof(__nv_bfloat16))
                            : (kv_mode == 1) ? (2 * 256 * sizeof(int8_t))
                                             : (2 * 128 * sizeof(uint8_t));
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(s.idx_tail.data() + (size_t)q * 3 * 128, d_idx_tail[q],
                (size_t)3 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            if (n_tok > 0) {
                s.k_cache[q].resize(n_tok * kv_row_bytes);
                s.v_cache[q].resize(n_tok * kv_row_bytes);
                CUDA_CHECK(cudaMemcpyAsync(s.k_cache[q].data(), d_k_cache[q], n_tok * kv_row_bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.v_cache[q].data(), d_v_cache[q], n_tok * kv_row_bytes, cudaMemcpyDeviceToHost, stream));
                if (kv_mode > 0) {
                    s.k_scales[q].resize(n_tok * 2 * 8);
                    s.v_scales[q].resize(n_tok * 2 * 8);
                    CUDA_CHECK(cudaMemcpyAsync(s.k_scales[q].data(), d_k_scales[q], n_tok * 2 * 8 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(s.v_scales[q].data(), d_v_scales[q], n_tok * 2 * 8 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                }
            }
            if (n_grp > 0) {
                s.idx_k_grp[q].resize(n_grp * 128);
                s.idx_k_sc[q].resize(n_grp);
                CUDA_CHECK(cudaMemcpyAsync(s.idx_k_grp[q].data(), d_idx_k_grp[q], n_grp * 128 * sizeof(int8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.idx_k_sc[q].data(), d_idx_k_sc[q], n_grp * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void restore_full_duplex_state(const FullDuplexSnap& s) {
        cur_pos = s.pos;
        df_ctx_len = 0;
        kv_valid_ids.clear();
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, s.ple_prev, sizeof(s.ple_prev), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, s.ple_conv.data(), s.ple_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_state[i], s.gdn_state.data() + (size_t)i * 32 * 128 * 128,
                (size_t)32 * 128 * 128 * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state[i], s.gdn_conv.data() + (size_t)i * 3 * GDN_QKV_DIM,
                (size_t)3 * GDN_QKV_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemcpyAsync(d_idx_tail[q], s.idx_tail.data() + (size_t)q * 3 * 128,
                (size_t)3 * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            if (!s.k_cache[q].empty()) {
                CUDA_CHECK(cudaMemcpyAsync(d_k_cache[q], s.k_cache[q].data(), s.k_cache[q].size(), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_v_cache[q], s.v_cache[q].data(), s.v_cache[q].size(), cudaMemcpyHostToDevice, stream));
                if (kv_mode > 0 && !s.k_scales[q].empty()) {
                    CUDA_CHECK(cudaMemcpyAsync(d_k_scales[q], s.k_scales[q].data(), s.k_scales[q].size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_v_scales[q], s.v_scales[q].data(), s.v_scales[q].size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                }
            }
            if (!s.idx_k_grp[q].empty()) {
                CUDA_CHECK(cudaMemcpyAsync(d_idx_k_grp[q], s.idx_k_grp[q].data(), s.idx_k_grp[q].size() * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_idx_k_sc[q], s.idx_k_sc[q].data(), s.idx_k_sc[q].size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false, bool allow_fp16_pf = true
    ) {
        bool use_exact = exact_verify || (B <= 64);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if (W.N <= 128 && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if ((W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            auto launch_packed = [&](auto bt_tag, auto t1_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                constexpr bool IS_T1 = decltype(t1_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r<GT, BT, true, IS_T1>     <<<dim3(g, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_64r<GT, BT, false, IS_T1>    <<<dim3(g, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true, IS_T1> <<<dim3(n_tiles, gy), 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false, IS_T1><<<dim3(n_tiles, gy), 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true, IS_T1> <<<dim3(n_tiles, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4<GT, BT, false, IS_T1><<<dim3(n_tiles, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B == 1)  launch_packed(std::integral_constant<int, 1>{}, std::true_type{});
            else if (B <= 8)  launch_packed(std::integral_constant<int, 1>{}, std::false_type{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{}, std::false_type{});
            else              launch_packed(std::integral_constant<int, 4>{}, std::false_type{});
            return;
        }

        if (!W.is_s8tc && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
                int g = (W.N + 15) / 16;
                if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                return;
            }
            if (B >= 2 && W.K == 2048 && W.N >= 512) {
                #define CALL_MMVQ_SX(GT) do { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                    else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
                #undef CALL_MMVQ_SX
                return;
            }
            auto launch_mmvq = [&](auto b_tag) {
                constexpr int BT = decltype(b_tag)::value;
                #define CALL_MMVQ(GT) do { \
                    if (W.K == 256) { \
                        int g = (W.N + 15) / 16; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.K == 512) { \
                        int g = (W.N + 7) / 8; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else { \
                        int g = (W.N + 3) / 4; \
                        if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
                #undef CALL_MMVQ
            };
            if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
            else        launch_mmvq(std::integral_constant<int, 8>{});
            return;
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
#if defined(__HIP_PLATFORM_AMD__)
        const bool prefer_fp16_pf = (allow_fp16_pf && !out_f32 && W.is_s8tc && W.K > 256 && W.K <= 4096 && d_pf_A_f16 != nullptr);
#else
        const bool prefer_fp16_pf = (allow_fp16_pf && !out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr);
#endif
        if (prefer_fp16_pf) {
            size_t n_a = (size_t)B * W.K;
            k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
#if defined(__HIP_PLATFORM_AMD__)
            float al32 = 1.0f, be32 = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, B, W.K,
                &al32,
                W_h,        CUDA_R_16F, W.K,
                d_pf_A_f16, CUDA_R_16F, W.K,
                &be32,
                Y,          CUDA_R_16F, W.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
#else
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, B, W.K,
                &al16,
                W_h,        CUDA_R_16F, W.K,
                d_pf_A_f16, CUDA_R_16F, W.K,
                &be16,
                Y,          CUDA_R_16F, W.N,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
#endif
            size_t n_y = (size_t)B * W.N;
            k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
            return;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 288 (multiple of 32 & 16!) so rocBLAS (16x16x16 WMMA) & cuBLAS hit Tensor Cores!
            if (W.N == 260 && out_f32) N_eff = 288;
            int n_tiles = (N_eff + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = d_pf_W_bf16;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        }

#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        if (out_f32 && (W.K & 63) == 0) {
            dim3 g_bf((N_eff + 31) >> 5, (B + 63) >> 6);
            k_bf16_wmma_pf_32x64_f32_amd<<<g_bf, 128, 0, stream>>>(W_bf, X_bf16, reinterpret_cast<float*>(Y), N_eff, W.K, B);
            return;
        }
#endif

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N_eff, B, W.K,
            &alpha,
            W_bf,   CUDA_R_16BF, W.K,
            X_bf16, CUDA_R_16BF, W.K,
            &beta,
            Y, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ));
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale
    ) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        int lo_pri = 0, hi_pri = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_pri, &hi_pri));
        CUDA_CHECK(cudaStreamCreateWithPriority(&ple_stream, cudaStreamNonBlocking, hi_pri));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_fork, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_done, cudaEventDisableTiming));
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUDA_CHECK(cudaMalloc(&d_cublas_ws, 4ULL << 20));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        Q4IQFile mf;
        mf.open(model_path);

        // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
        // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
        size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
        bool embed_in_uva = (eff_total_b < (20ULL << 30));
        use_s8tc_packed   = (eff_total_b >= (14ULL << 30));
        if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
        else if (eff_total_b >= (14ULL << 30)) max_verify_T = 16;
        else                                   max_verify_T = 8;
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (14ULL << 30)) pf_chunk = 512;
        else                                   pf_chunk = 256;
        bool make_df_lm_q4 = (!dflash_path.empty() && eff_total_b >= (18ULL << 30));

        // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
        size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
        std::vector<std::string> dense_names, pack_names;
        for (const auto& kv : mf.map) {
            const std::string& name = kv.first;
            if (name.find(".moe.blobs") != std::string::npos) continue;
            if (name.find(".moe.meta")  != std::string::npos) continue;
            if (embed_in_uva && name == "embed_tokens") continue;
            const auto& e = kv.second;
            bool can_pack = use_s8tc_packed && gtype_supports_s8tc(e.ggml_type)
                         && e.ndim == 2 && (e.shape[1] % 32 == 0) && e.shape[0] >= 16;
            if (can_pack) {
                pack_names.push_back(name);
                size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
                s8tc_slab_bytes += align256(pb);
                if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
            } else {
                dense_names.push_back(name);
                dense_slab_bytes += align256(e.nbytes);
            }
        }
        // Sort by file offset for pure sequential NVMe reads (zero random seeks)!
        std::sort(dense_names.begin(), dense_names.end(), [&](const std::string& a, const std::string& b) {
            return mf.entry(a).offset < mf.entry(b).offset;
        });
        std::sort(pack_names.begin(), pack_names.end(), [&](const std::string& a, const std::string& b) {
            return mf.entry(a).offset < mf.entry(b).offset;
        });

        double t0 = now_sec();
        CUDA_CHECK(cudaMalloc(&d_dense_slab, dense_slab_bytes));
        if (s8tc_slab_bytes > 0) CUDA_CHECK(cudaMalloc(&d_dense_s8tc, s8tc_slab_bytes));
        std::unordered_map<std::string, uint8_t*> dev_ptrs;
        std::unordered_map<std::string, bool> is_packed;

        // Pre-compute deterministic slab offsets (sorted by file offset) so both prepack cache & cold load match 1:1!
        {
            size_t cur = 0;
            for (const auto& name : dense_names) {
                dev_ptrs[name] = d_dense_slab + cur;
                is_packed[name] = false;
                cur += align256(mf.entry(name).nbytes);
            }
            size_t pcur = 0;
            for (const auto& name : pack_names) {
                const auto& e = mf.entry(name);
                dev_ptrs[name] = d_dense_s8tc + pcur;
                is_packed[name] = true;
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                pcur += align256(pb);
            }
        }
        size_t df_lm_q4_bytes = 0;
        if (make_df_lm_q4 && mf.has("lm_head")) {
            const auto& lme = mf.entry("lm_head");
            df_lm_q4_bytes = (size_t)((lme.shape[0] + 15) >> 4) * (size_t)(lme.shape[1] >> 5) * sizeof(s8tc_tile_q4_0);
        }

        // Peek DFlash2 metadata early so Dense + s8tc + DF2-Q4 LM + DFlash2 can all load from a single prepacked DMA blob!
        Q4IQFile df;
        size_t df_gpu_bytes = 0, df_max_raw = 0, df_cb_bytes = 0;
        bool df_cb_in_vram = (!dflash_path.empty() && eff_total_b >= (20ULL << 30));
        auto df_target_gtype = [&](const std::string& name, const Q4IQTensorEntry& e) -> uint32_t {
            if (df_q4_mlp && e.ggml_type == GGML_TYPE_Q8_0 && e.ndim == 2
                && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0) && name.size() >= 3) {
                std::string suf = name.substr(name.size() - 3);
                if (suf == ".gu" || suf == ".dn") return GGML_TYPE_Q4_0;
            }
            return e.ggml_type;
        };
        std::vector<std::string> df_gpu_names;
        std::unordered_map<std::string, uint8_t*> df_ptrs;
        std::unordered_map<std::string, bool> df_packed;
        if (!dflash_path.empty()) {
            df.open(dflash_path);
            for (const auto& kv : df.map) {
                if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                df_gpu_names.push_back(kv.first);
                const auto& e = kv.second;
                uint32_t tgt_gt = df_target_gtype(kv.first, e);
                bool can_p = (tgt_gt == GGML_TYPE_Q4_0 || tgt_gt == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(tgt_gt)) : e.nbytes;
                df_gpu_bytes += align256(bsz);
                if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
            }
            std::sort(df_gpu_names.begin(), df_gpu_names.end(), [&](const std::string& a, const std::string& b) {
                return df.entry(a).offset < df.entry(b).offset;
            });
            df_cb_bytes = align256(df.entry("sel.pred_cb").nbytes) + align256(df.entry("sel.succ_cb").nbytes);
        }

        // Try zero-copy prepacked VRAM slab cache (<model_path>.prepack) on Linux 24GB+ tier!
        bool prepack_hit = false;
        std::string prepack_path = model_path + ".prepack";
        PrepackCacheHeader pp_want{};
        size_t pp_off_dense = 4096;
        size_t pp_off_s8tc  = align4096(pp_off_dense + dense_slab_bytes);
        size_t pp_off_dflm  = align4096(pp_off_s8tc  + s8tc_slab_bytes);
        size_t pp_off_df    = align4096(pp_off_dflm  + df_lm_q4_bytes);
        size_t pp_off_cb    = align4096(pp_off_df    + df_gpu_bytes);
        size_t pp_total_sz  = align4096(pp_off_cb    + df_cb_bytes);
#ifndef _WIN32
        bool can_prepack = (!embed_in_uva);
        if (can_prepack) {
            struct stat mst{}, dst{};
            if (stat(model_path.c_str(), &mst) == 0) {
                pp_want.magic = PREPACK_MAGIC;
                pp_want.version = 1;
                pp_want.model_size = (uint64_t)mst.st_size;
                pp_want.model_mtime = (int64_t)mst.st_mtime;
                if (!dflash_path.empty() && stat(dflash_path.c_str(), &dst) == 0) {
                    pp_want.dflash_size = (uint64_t)dst.st_size;
                    pp_want.dflash_mtime = (int64_t)dst.st_mtime;
                }
                pp_want.dense_slab_bytes = dense_slab_bytes;
                pp_want.s8tc_slab_bytes  = s8tc_slab_bytes;
                pp_want.df_lm_q4_bytes   = df_lm_q4_bytes;
                pp_want.df_slab_bytes    = df_gpu_bytes;
                pp_want.df_cb_bytes      = df_cb_bytes;
                pp_want.flags = (use_s8tc_packed ? 1u : 0u) | (make_df_lm_q4 ? 2u : 0u) | (!dflash_path.empty() ? 4u : 0u) | (df_q4_mlp ? 8u : 0u);
                int ppfd = open(prepack_path.c_str(), O_RDONLY);
                if (ppfd >= 0) {
                    struct stat pst{};
                    PrepackCacheHeader got{};
                    if (fstat(ppfd, &pst) == 0 && (size_t)pst.st_size >= pp_total_sz
                        && pread(ppfd, &got, sizeof(got), 0) == (ssize_t)sizeof(got)
                        && memcmp(&got, &pp_want, sizeof(got)) == 0) {
                        void* ppmap = mmap(nullptr, pp_total_sz, PROT_READ, MAP_SHARED, ppfd, 0);
                        if (ppmap != MAP_FAILED) {
                            bool reg_ok = (cudaHostRegister(ppmap, pp_total_sz, cudaHostRegisterMapped | cudaHostRegisterReadOnly) == cudaSuccess);
                            const uint8_t* base = reinterpret_cast<const uint8_t*>(ppmap);
                            if (df_lm_q4_bytes > 0) CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                            if (df_gpu_bytes > 0) CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
                            if (df_cb_bytes > 0) {
                                if (df_cb_in_vram) CUDA_CHECK(cudaMalloc(&d_df_cb_vram, df_cb_bytes));
                                else               CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, df_cb_bytes, cudaHostAllocMapped));
                            }
                            // Fire GPU DMAs asynchronously from zero-copy page cache!
                            if (dense_slab_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(d_dense_slab, base + pp_off_dense, dense_slab_bytes, cudaMemcpyHostToDevice, stream));
                            if (s8tc_slab_bytes > 0)  CUDA_CHECK(cudaMemcpyAsync(d_dense_s8tc, base + pp_off_s8tc,  s8tc_slab_bytes,  cudaMemcpyHostToDevice, stream));
                            if (df_lm_q4_bytes > 0)   CUDA_CHECK(cudaMemcpyAsync(d_df_lm_q4,   base + pp_off_dflm,  df_lm_q4_bytes,   cudaMemcpyHostToDevice, stream));
                            if (df_gpu_bytes > 0)     CUDA_CHECK(cudaMemcpyAsync(d_df_slab,    base + pp_off_df,    df_gpu_bytes,     cudaMemcpyHostToDevice, stream));
                            if (df_cb_bytes > 0) {
                                if (df_cb_in_vram) CUDA_CHECK(cudaMemcpyAsync(d_df_cb_vram, base + pp_off_cb, df_cb_bytes, cudaMemcpyHostToDevice, stream));
                                else               memcpy(h_df_cb_uva, base + pp_off_cb, df_cb_bytes);
                            }
                            CUDA_CHECK(cudaStreamSynchronize(stream));
                            if (reg_ok) (void)cudaHostUnregister(ppmap);
                            munmap(ppmap, pp_total_sz);
                            prepack_hit = true;
                        }
                    }
                    close(ppfd);
                }
            }
        }
#endif

        if (!prepack_hit) {
            // Double-buffered pinned staging + async H2D / s8tc repack (eliminates pageable bounce copies & ~280 syncs!)
            size_t max_dense_sz = 0;
            for (const auto& name : dense_names) max_dense_sz = std::max(max_dense_sz, (size_t)mf.entry(name).nbytes);
            size_t pin_sz = std::max<size_t>({max_dense_sz, max_pack_raw, 16ULL << 20});
            size_t slot_sz = std::min<size_t>(pin_sz, 64ULL << 20);
            uint8_t* h_pin[2]{nullptr, nullptr};
            cudaEvent_t ev[2]{nullptr, nullptr};
            CUDA_CHECK(cudaHostAlloc(&h_pin[0], slot_sz, cudaHostAllocMapped));
            CUDA_CHECK(cudaHostAlloc(&h_pin[1], slot_sz, cudaHostAllocMapped));
            CUDA_CHECK(cudaEventCreate(&ev[0]));
            CUDA_CHECK(cudaEventCreate(&ev[1]));
            int slot = 0;

            size_t cur = 0;
            for (const auto& name : dense_names) {
                const auto& e = mf.entry(name);
                if (e.nbytes <= slot_sz) {
                    CUDA_CHECK(cudaEventSynchronize(ev[slot]));
                    mf.read_tensor_host(name, h_pin[slot]);
                    CUDA_CHECK(cudaMemcpyAsync(d_dense_slab + cur, h_pin[slot], e.nbytes, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(ev[slot], stream));
                    slot ^= 1;
                } else {
                    size_t rem = e.nbytes, off = 0;
                    while (rem > 0) {
                        size_t ch = std::min(rem, slot_sz);
                        CUDA_CHECK(cudaEventSynchronize(ev[slot]));
                        mf.read_slice(e.offset + off, h_pin[slot], ch);
                        CUDA_CHECK(cudaMemcpyAsync(d_dense_slab + cur + off, h_pin[slot], ch, cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaEventRecord(ev[slot], stream));
                        slot ^= 1;
                        off += ch;
                        rem -= ch;
                    }
                }
                cur += align256(e.nbytes);
            }
            if (!pack_names.empty()) {
                uint8_t* d_tmp[2]{nullptr, nullptr};
                CUDA_CHECK(cudaMalloc(&d_tmp[0], max_pack_raw));
                CUDA_CHECK(cudaMalloc(&d_tmp[1], max_pack_raw));
                size_t pcur = 0;
                for (const auto& name : pack_names) {
                    const auto& e = mf.entry(name);
                    int s = slot;
                    CUDA_CHECK(cudaEventSynchronize(ev[s]));
                    if (e.nbytes <= slot_sz) {
                        mf.read_tensor_host(name, h_pin[s]);
                        CUDA_CHECK(cudaMemcpyAsync(d_tmp[s], h_pin[s], e.nbytes, cudaMemcpyHostToDevice, stream));
                    } else {
                        CUDA_CHECK(cudaEventSynchronize(ev[s ^ 1]));
                        size_t rem = e.nbytes, off = 0;
                        int cs = s;
                        while (rem > 0) {
                            size_t ch = std::min(rem, slot_sz);
                            CUDA_CHECK(cudaEventSynchronize(ev[cs]));
                            mf.read_slice(e.offset + off, h_pin[cs], ch);
                            CUDA_CHECK(cudaMemcpyAsync(d_tmp[s] + off, h_pin[cs], ch, cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaEventRecord(ev[cs], stream));
                            cs ^= 1;
                            off += ch;
                            rem -= ch;
                        }
                    }
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = ((N + 15) >> 4) * (K >> 5);
                    #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp[s], d_dense_s8tc + pcur, N, K, rb)
                    DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                    #undef CALL_RP
                    if (make_df_lm_q4 && name == "lm_head") {
                        CUDA_CHECK(cudaMalloc(&d_df_lm_q4, df_lm_q4_bytes));
                        #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp[s], reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                        #undef CALL_Q4LM
                    }
                    CUDA_CHECK(cudaEventRecord(ev[s], stream));
                    slot ^= 1;
                    size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                    pcur += align256(pb);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaFree(d_tmp[0]));
                CUDA_CHECK(cudaFree(d_tmp[1]));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            CUDA_CHECK(cudaEventDestroy(ev[0]));
            CUDA_CHECK(cudaEventDestroy(ev[1]));
            CUDA_CHECK(cudaFreeHost(h_pin[0]));
            CUDA_CHECK(cudaFreeHost(h_pin[1]));
        }
        if (embed_in_uva) {
            const auto& e = mf.entry("embed_tokens");
            CUDA_CHECK(cudaHostAlloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped));
            mf.read_tensor_host("embed_tokens", h_embed_uva);
            void* dev_p = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
            printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
        } else {
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
        }

        auto get_mat = [&](const std::string& name) -> GMat {
            const auto& e = mf.entry(name);
            GMat m;
            m.ptr = dev_ptrs.at(name);
            m.gtype = e.ggml_type;
            m.N = (int)e.shape[0];
            m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = e.nbytes;
            m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
            m.is_s8tc = is_packed[name];
            return m;
        };
        auto get_f32 = [&](const std::string& name) -> const float* {
            return reinterpret_cast<const float*>(dev_ptrs.at(name));
        };

        w_lm_head     = get_mat("lm_head");
        w_out_hc_norm = get_f32("output_hc.norm");
        w_out_hc_down = get_mat("output_hc.down");
        w_out_hc_up   = get_mat("output_hc.up");
        d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
        d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
        d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
        w_ple_key     = get_mat("ple.key_proj");
        w_ple_val     = get_mat("ple.value_proj");
        w_ple_nk      = get_f32("ple.norm_key");
        w_ple_nq      = get_f32("ple.norm_query");
        w_ple_nc      = get_f32("ple.norm_conv");
        w_ple_conv    = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d"));

        size_t total_exp_bytes = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.ahc_norm     = get_f32(lp + "ahc.norm");
            lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
            lw.ahc_up       = get_mat(lp + "ahc.up");
            lw.mhc_norm     = get_f32(lp + "mhc.norm");
            lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
            lw.mhc_up       = get_mat(lp + "mhc.up");
            if (l % 4 != 3) {
                lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
                lw.gdn_ba      = get_mat(lp + "gdn.ba");
                lw.gdn_conv    = get_f32(lp + "gdn.conv");
                lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
                lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
                lw.gdn_norm    = get_f32(lp + "gdn.norm");
                lw.gdn_out     = get_mat(lp + "gdn.out");
            } else {
                lw.attn_q      = get_mat(lp + "attn.q");
                lw.attn_k      = get_mat(lp + "attn.k");
                lw.attn_v      = get_mat(lp + "attn.v");
                lw.attn_q_norm = get_f32(lp + "attn.q_norm");
                lw.attn_k_norm = get_f32(lp + "attn.k_norm");
                lw.attn_o      = get_mat(lp + "attn.o");
                lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
                lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
                lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
            }
            lw.moe_router  = get_mat(lp + "moe.router");
            lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
            lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
            lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
            lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? " + 0.27 GiB DF2-Q4 LM" : "",
               prepack_hit ? ", prepack-DMA" : "", now_sec() - t0);

        // 2. Load DFlash2 (already DMA'd if prepack_hit; otherwise repack & populate .prepack cache for future boots!)
        if (!dflash_path.empty()) {
            if (prepack_hit) {
                size_t cur = 0;
                for (const auto& name : df_gpu_names) {
                    const auto& e = df.entry(name);
                    uint32_t tgt_gt = df_target_gtype(name, e);
                    bool can_p = (tgt_gt == GGML_TYPE_Q4_0 || tgt_gt == GGML_TYPE_Q8_0)
                               && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = can_p;
                    size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(tgt_gt)) : e.nbytes;
                    cur += align256(bsz);
                }
            } else {
                CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
                uint8_t* d_df_tmp[2]{nullptr, nullptr};
                if (df_max_raw > 0) {
                    CUDA_CHECK(cudaMalloc(&d_df_tmp[0], df_max_raw));
                    CUDA_CHECK(cudaMalloc(&d_df_tmp[1], df_max_raw));
                }
                size_t df_pin_sz = std::max<size_t>(df_max_raw, 8ULL << 20);
                uint8_t* h_df_pin[2]{nullptr, nullptr};
                cudaEvent_t df_ev[2]{nullptr, nullptr};
                CUDA_CHECK(cudaHostAlloc(&h_df_pin[0], df_pin_sz, cudaHostAllocMapped));
                CUDA_CHECK(cudaHostAlloc(&h_df_pin[1], df_pin_sz, cudaHostAllocMapped));
                CUDA_CHECK(cudaEventCreate(&df_ev[0]));
                CUDA_CHECK(cudaEventCreate(&df_ev[1]));
                int dslot = 0;
                size_t cur = 0;
                for (const auto& name : df_gpu_names) {
                    const auto& e = df.entry(name);
                    uint32_t tgt_gt = df_target_gtype(name, e);
                    CUDA_CHECK(cudaEventSynchronize(df_ev[dslot]));
                    df.read_tensor_host(name, h_df_pin[dslot]);
                    bool can_p = (tgt_gt == GGML_TYPE_Q4_0 || tgt_gt == GGML_TYPE_Q8_0)
                               && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                    if (can_p) {
                        CUDA_CHECK(cudaMemcpyAsync(d_df_tmp[dslot], h_df_pin[dslot], e.nbytes, cudaMemcpyHostToDevice, stream));
                        int N = (int)e.shape[0], K = (int)e.shape[1];
                        size_t rb = e.nbytes / (size_t)N;
                        int total_w = (N >> 4) * (K >> 5);
                        if (e.ggml_type == GGML_TYPE_Q8_0 && tgt_gt == GGML_TYPE_Q4_0) {
                            k_repack_lmhead_to_df_q4_0<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(
                                d_df_tmp[dslot], reinterpret_cast<s8tc_tile_q4_0*>(d_df_slab + cur), N, K, rb);
                        } else if (tgt_gt == GGML_TYPE_Q4_0) {
                            k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp[dslot], d_df_slab + cur, N, K, rb);
                        } else {
                            k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp[dslot], d_df_slab + cur, N, K, rb);
                        }
                        df_ptrs[name] = d_df_slab + cur;
                        df_packed[name] = true;
                        cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(tgt_gt));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(d_df_slab + cur, h_df_pin[dslot], e.nbytes, cudaMemcpyHostToDevice, stream));
                        df_ptrs[name] = d_df_slab + cur;
                        df_packed[name] = false;
                        cur += align256(e.nbytes);
                    }
                    CUDA_CHECK(cudaEventRecord(df_ev[dslot], stream));
                    dslot ^= 1;
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaEventDestroy(df_ev[0]));
                CUDA_CHECK(cudaEventDestroy(df_ev[1]));
                CUDA_CHECK(cudaFreeHost(h_df_pin[0]));
                CUDA_CHECK(cudaFreeHost(h_df_pin[1]));
                if (d_df_tmp[0]) CUDA_CHECK(cudaFree(d_df_tmp[0]));
                if (d_df_tmp[1]) CUDA_CHECK(cudaFree(d_df_tmp[1]));
                // pred_cb + succ_cb: VRAM on >=20GB GPUs (eliminates PCIe stalls), zero-copy UVA RAM on <20GB!
                const auto& ep = df.entry("sel.pred_cb");
                CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, df_cb_bytes, cudaHostAllocMapped));
                df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
                df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
                if (df_cb_in_vram) {
                    CUDA_CHECK(cudaMalloc(&d_df_cb_vram, df_cb_bytes));
                    CUDA_CHECK(cudaMemcpy(d_df_cb_vram, h_df_cb_uva, df_cb_bytes, cudaMemcpyHostToDevice));
                }
            }
            const auto& ep = df.entry("sel.pred_cb");
            void* dev_cb = d_df_cb_vram;
            if (dev_cb == nullptr) {
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
            }
            d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
            d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));

            auto df_mat = [&](const std::string& name) -> GMat {
                const auto& e = df.entry(name);
                uint32_t tgt_gt = df_target_gtype(name, e);
                GMat m; m.ptr = df_ptrs.at(name); m.gtype = tgt_gt;
                m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.is_s8tc = df_packed[name];
                if (m.is_s8tc) {
                    m.nbytes = (size_t)(m.N >> 4) * (size_t)(m.K >> 5) * s8tc_tile_bytes_rt(tgt_gt);
                    m.row_bytes = m.nbytes / (size_t)m.N;
                } else {
                    m.nbytes = e.nbytes;
                    m.row_bytes = e.nbytes / (size_t)m.N;
                }
                return m;
            };
            df_fc        = df_mat("fc");
            df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
            df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
            df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                std::string dp = "D" + std::to_string(l) + ".";
                auto& dl = df_layers[l];
                dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
                dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
                dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
                dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
                dl.qkv        = df_mat(dp + "qkv");
                dl.o          = df_mat(dp + "o");
                dl.gu         = df_mat(dp + "gu");
                dl.dn         = df_mat(dp + "dn");
                dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
                dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
                dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
                dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
            }
            df.close();
            has_dflash = true;
            printf("Loaded DFlash2 drafter (%.1f MiB VRAM%s%s%s)\n",
                   df_gpu_bytes / 1048576.0,
                   df_cb_in_vram ? " + 242.5 MiB VRAM codebooks" : " + 0-VRAM UVA codebooks",
                   df_q4_mlp ? ", Q4-MLP" : "",
                   prepack_hit ? ", prepack-DMA" : "");
        }

        // Write prepack cache once on miss (atomic rename so future boots load all 3.7 GiB in ~0.25s!)
#ifndef _WIN32
        if (can_prepack && !prepack_hit && pp_want.magic == PREPACK_MAGIC) {
            double tc = now_sec();
            std::string tmp_path = prepack_path + ".tmp";
            int wfd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (wfd >= 0) {
                bool ok = (ftruncate(wfd, (off_t)pp_total_sz) == 0);
                if (ok) ok = (pwrite(wfd, &pp_want, sizeof(pp_want), 0) == (ssize_t)sizeof(pp_want));
                constexpr size_t DUMP_CH = 64ULL << 20;
                uint8_t* h_dump = nullptr;
                if (ok && cudaHostAlloc(&h_dump, DUMP_CH, cudaHostAllocMapped) == cudaSuccess) {
                    auto dump_dev = [&](const uint8_t* dptr, size_t nbytes, size_t foff) {
                        size_t done = 0;
                        while (ok && done < nbytes) {
                            size_t ch = std::min(DUMP_CH, nbytes - done);
                            if (cudaMemcpy(h_dump, dptr + done, ch, cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
                            size_t wdone = 0;
                            while (wdone < ch) {
                                ssize_t w = pwrite(wfd, h_dump + wdone, ch - wdone, (off_t)(foff + done + wdone));
                                if (w <= 0) { ok = false; break; }
                                wdone += (size_t)w;
                            }
                            done += ch;
                        }
                    };
                    if (dense_slab_bytes > 0) dump_dev(d_dense_slab, dense_slab_bytes, pp_off_dense);
                    if (s8tc_slab_bytes > 0)  dump_dev(d_dense_s8tc, s8tc_slab_bytes,  pp_off_s8tc);
                    if (df_lm_q4_bytes > 0)   dump_dev(d_df_lm_q4,   df_lm_q4_bytes,   pp_off_dflm);
                    if (df_gpu_bytes > 0)     dump_dev(d_df_slab,    df_gpu_bytes,     pp_off_df);
                    if (ok && df_cb_bytes > 0) {
                        size_t wdone = 0;
                        while (wdone < df_cb_bytes) {
                            ssize_t w = pwrite(wfd, h_df_cb_uva + wdone, df_cb_bytes - wdone, (off_t)(pp_off_cb + wdone));
                            if (w <= 0) { ok = false; break; }
                            wdone += (size_t)w;
                        }
                    }
                    (void)cudaFreeHost(h_dump);
                } else {
                    ok = false;
                }
                close(wfd);
                if (ok && rename(tmp_path.c_str(), prepack_path.c_str()) == 0) {
                    printf("Saved prepack VRAM cache (%s, %.2f GiB) in %.2fs (future boots skip repack!)\n",
                           prepack_path.c_str(), pp_total_sz / 1073741824.0, now_sec() - tc);
                } else {
                    unlink(tmp_path.c_str());
                }
            }
        }
        if (d_df_cb_vram != nullptr && h_df_cb_uva != nullptr) {
            (void)cudaFreeHost(h_df_cb_uva);
            h_df_cb_uva = nullptr;
        }
#endif

        // 3. Load optional Control Vector (--cvec)
        if (!cvec_path.empty()) {
            Q4IQFile cf;
            cf.open(cvec_path);
            std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
            cf.read_tensor_host("cvec.dirs", dirs.data());
            cf.read_tensor_host("cvec.scales", h_cvec_scales);
            CUDA_CHECK(cudaMalloc(&d_cvec_dirs, dirs.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
            cf.close();
            has_cvec = true;
            printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
        }

        // 4. Auto-select highest-precision KV mode & allocate states + KV + scratch!
        max_seq = req_max_seq;
        max_groups = (max_seq + 3) / 4;
        if (req_kv_mode >= 0) {
            kv_mode = req_kv_mode;
        } else {
            // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
            if (eff_total_b >= (20ULL << 30)) {
                if (max_seq <= 65536) kv_mode = 0;
                else if (max_seq <= 524544) kv_mode = 1;
                else kv_mode = 2;
            } else {
                kv_mode = (max_seq <= 131072) ? 1 : 2;
            }
        }
        allocate_states_and_scratch(!disable_wy && eff_total_b >= (14ULL << 30));

        // 5. Auto-Resident Expert Placement BEFORE pinning 10.7 GiB PLE RAM (prevents Windows 32GB pagefile thrash!)
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        size_t res_b = (size_t)vram_reserve_mb << 20;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }

        // Build priority order of (layer, expert) from Q4EP measured histogram if present!
        std::vector<std::pair<int, int>> order;
        order.reserve(NUM_LAYERS * NUM_EXPERTS);
        bool loaded_prof = false;
        if (!exp_prof_path.empty()) {
            FILE* ef = fopen(exp_prof_path.c_str(), "rb");
            if (ef) {
                uint32_t magic = 0;
                if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                    std::vector<uint32_t> cnts(NUM_LAYERS * NUM_EXPERTS);
                    if (fread(cnts.data(), 4, cnts.size(), ef) == cnts.size()) {
                        std::vector<std::pair<uint32_t, int>> ranked;
                        ranked.reserve(cnts.size());
                        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
                            ranked.push_back({cnts[idx], idx});
                        }
                        std::stable_sort(ranked.begin(), ranked.end(),
                            [](const auto& a, const auto& b){ return a.first > b.first; });
                        for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                        loaded_prof = true;
                    }
                }
                fclose(ef);
            }
        }
        if (!loaded_prof) {
            order.clear();
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    order.push_back({l, e});
        }

        // Partition experts into VRAM vs UVA RAM
        std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
        size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
        vram_experts = 0;
        for (const auto& le : order) {
            size_t bsz = align256(layers[le.first].blob_bytes);
            if (vram_exp_bytes + bsz <= avail_for_exp) {
                in_vram[le.first * 256 + le.second] = true;
                vram_exp_bytes += bsz;
                vram_experts++;
            } else {
                uva_exp_bytes += bsz;
            }
        }

        double te = now_sec();
        printf("Partitioning experts: free=%.2f GiB, avail=%.2f GiB -> VRAM=%.2f GiB (%d), UVA=%.2f GiB (%d)\n",
               free_b / 1073741824.0, avail_for_exp / 1073741824.0,
               vram_exp_bytes / 1073741824.0, vram_experts,
               uva_exp_bytes / 1073741824.0, total_experts - vram_experts);
        fflush(stdout);
        if (uva_exp_bytes > 0) {
            CUDA_CHECK(cudaHostAlloc(&h_exp_uva, uva_exp_bytes, cudaHostAllocMapped));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
            d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        size_t u_cur = 0;
        constexpr size_t STAGE_CHUNK = 32ULL << 20;
        bool all_vram_aligned = (vram_experts == total_experts);
        if (all_vram_aligned) {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (layers[l].blob_bytes != align256(layers[l].blob_bytes)) { all_vram_aligned = false; break; }
            }
        }
        if (all_vram_aligned) {
            // Fast path: 100% VRAM experts — 4-thread parallel pread + double-buffered 32 MiB pinned staging
            // (beats hipHostRegister on 11.3 GiB by ~3x because it uses multi-queue NVMe/CPU copy without KFD fault storms!)
            struct LayerSlice {
                uint8_t* dst = nullptr;
                uint64_t f0 = 0;
                uint64_t f1 = 0;
            };
            std::vector<LayerSlice> lslices;
            lslices.reserve(NUM_LAYERS);
            for (int l = 0; l < NUM_LAYERS; ++l) {
                std::string bname = "L" + std::to_string(l) + ".moe.blobs";
                const auto& e_ent = mf.entry(bname);
                size_t bsz = layers[l].blob_bytes;
                size_t layer_vram_bytes = (size_t)NUM_EXPERTS * bsz;
                uint8_t* d_layer_slab = nullptr;
                CUDA_CHECK(cudaMalloc(&d_layer_slab, layer_vram_bytes));
                d_exp_vram_slabs.push_back(d_layer_slab);
                const uint8_t* h_ptrs[NUM_EXPERTS];
                for (int e = 0; e < NUM_EXPERTS; ++e) h_ptrs[e] = d_layer_slab + (size_t)e * bsz;
                CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                lslices.push_back({d_layer_slab, e_ent.offset, e_ent.offset + layer_vram_bytes});
            }
            std::sort(lslices.begin(), lslices.end(), [](const LayerSlice& a, const LayerSlice& b) {
                return a.f0 < b.f0;
            });

            {
                struct ExpChunk {
                    uint8_t* dst = nullptr;
                    uint64_t file_off = 0;
                    size_t   nbytes = 0;
                };
                std::vector<ExpChunk> chunks;
                chunks.reserve(NUM_LAYERS * 12);
                for (const auto& ls : lslices) {
                    size_t len = (size_t)(ls.f1 - ls.f0);
                    for (size_t off = 0; off < len; off += STAGE_CHUNK) {
                        size_t n = std::min<size_t>(STAGE_CHUNK, len - off);
                        chunks.push_back({ls.dst + off, ls.f0 + off, n});
                    }
                }

                uint8_t* h_stage[2]{nullptr, nullptr};
                cudaEvent_t h_ev[2]{nullptr, nullptr};
                CUDA_CHECK(cudaHostAlloc(&h_stage[0], STAGE_CHUNK, cudaHostAllocMapped));
                CUDA_CHECK(cudaHostAlloc(&h_stage[1], STAGE_CHUNK, cudaHostAllocMapped));
                CUDA_CHECK(cudaEventCreate(&h_ev[0]));
                CUDA_CHECK(cudaEventCreate(&h_ev[1]));

                std::mutex mtx;
                std::condition_variable cv;
                int slot_state[2]{0, 0};
                size_t slot_n[2]{0, 0};
                uint8_t* slot_dst[2]{nullptr, nullptr};

                std::thread io_th([&]() {
#ifndef _WIN32
                    int rfd = open(model_path.c_str(), O_RDONLY);
                    if (rfd >= 0 && !chunks.empty()) {
                        uint64_t f0 = chunks.front().file_off;
                        uint64_t f1 = chunks.back().file_off + chunks.back().nbytes;
                        (void)posix_fadvise(rfd, (off_t)f0, (off_t)(f1 - f0), POSIX_FADV_WILLNEED);
                    }
                    constexpr int N_READERS = 4;
                    std::mutex rmtx;
                    std::condition_variable rcv_go, rcv_done;
                    uint64_t job_seq = 0;
                    int job_done = 0;
                    bool job_stop = false;
                    uint8_t* job_buf = nullptr;
                    uint64_t job_off = 0;
                    size_t   job_len = 0;
                    std::thread readers[N_READERS];
                    if (rfd >= 0) {
                        for (int tid = 0; tid < N_READERS; ++tid) {
                            readers[tid] = std::thread([&, tid]() {
                                uint64_t seen = 0;
                                while (true) {
                                    uint8_t* buf = nullptr; uint64_t off = 0; size_t len = 0;
                                    {
                                        std::unique_lock<std::mutex> lk(rmtx);
                                        rcv_go.wait(lk, [&]() { return job_stop || job_seq != seen; });
                                        if (job_stop) return;
                                        seen = job_seq;
                                        buf = job_buf; off = job_off; len = job_len;
                                    }
                                    size_t per = (len + N_READERS - 1) / N_READERS;
                                    size_t s0 = (size_t)tid * per;
                                    size_t s1 = std::min(len, s0 + per);
                                    size_t cur = s0;
                                    while (cur < s1) {
                                        ssize_t got = pread(rfd, buf + cur, s1 - cur, (off_t)(off + cur));
                                        if (got <= 0) { fprintf(stderr, "Short expert pread\n"); std::exit(1); }
                                        cur += (size_t)got;
                                    }
                                    {
                                        std::lock_guard<std::mutex> lk(rmtx);
                                        if (++job_done == N_READERS) rcv_done.notify_one();
                                    }
                                }
                            });
                        }
                    }
#endif
                    for (size_t ci = 0; ci < chunks.size(); ++ci) {
                        int s = (int)(ci & 1);
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [&]() { return slot_state[s] == 0; });
                        }
                        const auto& c = chunks[ci];
#ifndef _WIN32
                        if (rfd >= 0) {
                            {
                                std::lock_guard<std::mutex> lk(rmtx);
                                job_buf = h_stage[s];
                                job_off = c.file_off;
                                job_len = c.nbytes;
                                job_done = 0;
                                ++job_seq;
                            }
                            rcv_go.notify_all();
                            {
                                std::unique_lock<std::mutex> lk(rmtx);
                                rcv_done.wait(lk, [&]() { return job_done == N_READERS; });
                            }
                        } else
#endif
                        {
                            mf.read_slice(c.file_off, h_stage[s], c.nbytes);
                        }
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            slot_n[s] = c.nbytes;
                            slot_dst[s] = c.dst;
                            slot_state[s] = 1;
                        }
                        cv.notify_one();
                    }
#ifndef _WIN32
                    if (rfd >= 0) {
                        {
                            std::lock_guard<std::mutex> lk(rmtx);
                            job_stop = true;
                        }
                        rcv_go.notify_all();
                        for (int tid = 0; tid < N_READERS; ++tid) readers[tid].join();
                        close(rfd);
                    }
#endif
                });

                for (size_t ci = 0; ci < chunks.size(); ++ci) {
                    int s = (int)(ci & 1);
                    size_t n = 0;
                    uint8_t* dst = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv.wait(lk, [&]() { return slot_state[s] == 1; });
                        n = slot_n[s];
                        dst = slot_dst[s];
                    }
                    CUDA_CHECK(cudaMemcpyAsync(dst, h_stage[s], n, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaEventRecord(h_ev[s], stream));
                    CUDA_CHECK(cudaEventSynchronize(h_ev[s]));
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        slot_state[s] = 0;
                    }
                    cv.notify_one();
                }
                io_th.join();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaEventDestroy(h_ev[0]));
                CUDA_CHECK(cudaEventDestroy(h_ev[1]));
                CUDA_CHECK(cudaFreeHost(h_stage[0]));
                CUDA_CHECK(cudaFreeHost(h_stage[1]));
            }
        } else {
            uint8_t* h_stage_pin = nullptr;
            CUDA_CHECK(cudaHostAlloc(&h_stage_pin, STAGE_CHUNK, cudaHostAllocMapped));
            for (int l = 0; l < NUM_LAYERS; ++l) {
                std::string bname = "L" + std::to_string(l) + ".moe.blobs";
                const auto& e_ent = mf.entry(bname);
                size_t bsz = layers[l].blob_bytes;
                size_t bsz_a = align256(bsz);

                int layer_vram_cnt = 0;
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    if (in_vram[l * 256 + e]) layer_vram_cnt++;
                }
                uint8_t* d_layer_slab = nullptr;
                size_t layer_vram_bytes = (size_t)layer_vram_cnt * bsz_a;
                if (layer_vram_bytes > 0) {
                    CUDA_CHECK(cudaMalloc(&d_layer_slab, layer_vram_bytes));
                    d_exp_vram_slabs.push_back(d_layer_slab);
                }

                fseeko(mf.fp, (int64_t)e_ent.offset, SEEK_SET);
                const uint8_t* h_ptrs[NUM_EXPERTS];
                size_t lv_cur = 0;
                size_t stage_off = 0, stage_dst_off = 0;
                auto flush_stage = [&]() {
                    if (stage_off > 0) {
                        CUDA_CHECK(cudaMemcpy(d_layer_slab + stage_dst_off, h_stage_pin, stage_off, cudaMemcpyHostToDevice));
                        stage_dst_off += stage_off;
                        stage_off = 0;
                    }
                };
                for (int e = 0; e < NUM_EXPERTS; ++e) {
                    if (in_vram[l * 256 + e]) {
                        if (stage_off + bsz_a > STAGE_CHUNK) flush_stage();
                        if (fread(h_stage_pin + stage_off, 1, bsz, mf.fp) != bsz) { fprintf(stderr, "Short expert read L%d e%d\n", l, e); std::exit(1); }
                        if (bsz_a > bsz) memset(h_stage_pin + stage_off + bsz, 0, bsz_a - bsz);
                        h_ptrs[e] = d_layer_slab + lv_cur;
                        stage_off += bsz_a;
                        lv_cur += bsz_a;
                    } else {
                        if (fread(h_exp_uva + u_cur, 1, bsz, mf.fp) != bsz) { fprintf(stderr, "Short expert read L%d e%d\n", l, e); std::exit(1); }
                        h_ptrs[e] = d_exp_uva_dev + u_cur;
                        u_cur += bsz_a;
                    }
                }
                flush_stage();
                CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
                CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaFreeHost(h_stage_pin));
        }
        mf.close();

        printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, UVA RAM = %.2f GiB, profile=%s) loaded in %.2fs\n",
               vram_experts, total_experts, 100.0 * vram_experts / total_experts,
               vram_exp_bytes / 1073741824.0, uva_exp_bytes / 1073741824.0,
               loaded_prof ? "yes" : "round-robin", now_sec() - te);
        fflush(stdout);

        // 6. Load PLE IQ4_NL table (10.73 GiB) on a worker thread overlapped with cuBLAS warmup + reset_state()!
        std::thread ple_load_th([&]() {
            double tp = now_sec();
            uint64_t ple_bytes = 0;
            uint64_t ple_off = find_gguf_first_tensor_offset(ple_gguf_path, ple_bytes);
            bool used_mmap = false;
#ifndef _WIN32
            int pfd = open(ple_gguf_path.c_str(), O_RDONLY);
            if (pfd >= 0) {
                struct stat st{};
                if (fstat(pfd, &st) == 0 && (uint64_t)st.st_size >= ple_off + ple_bytes) {
                    void* mp = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, pfd, 0);
                    if (mp != MAP_FAILED) {
                        (void)madvise(mp, (size_t)st.st_size, MADV_WILLNEED);
                        cudaError_t re = cudaHostRegister(mp, (size_t)st.st_size, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
                        if (re == cudaSuccess) {
                            void* dev_p = nullptr;
                            if (cudaHostGetDevicePointer(&dev_p, mp, 0) == cudaSuccess && dev_p != nullptr) {
                                h_ple_mmap = mp;
                                h_ple_mmap_sz = (size_t)st.st_size;
                                ple_mmap_fd = pfd;
                                d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(reinterpret_cast<const uint8_t*>(dev_p) + ple_off);
                                used_mmap = true;
                            } else {
                                (void)cudaHostUnregister(mp);
                                munmap(mp, (size_t)st.st_size);
                                close(pfd);
                            }
                        } else {
                            munmap(mp, (size_t)st.st_size);
                            close(pfd);
                        }
                    } else {
                        close(pfd);
                    }
                } else {
                    close(pfd);
                }
            }
#endif
            if (!used_mmap) {
                CUDA_CHECK(cudaHostAlloc(&h_ple_uva, ple_bytes, cudaHostAllocMapped));
                FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
                fseeko(pf, (int64_t)ple_off, SEEK_SET);
                size_t done = 0;
                while (done < ple_bytes) {
                    size_t chunk = std::min<size_t>(ple_bytes - done, 256ULL << 20);
                    size_t got = fread(h_ple_uva + done, 1, chunk, pf);
                    if (got == 0) { fprintf(stderr, "Short PLE read\n"); std::exit(1); }
                    done += got;
                }
                fclose(pf);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
                d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_p);
            }
            printf("Loaded PLE IQ4_NL table (%.2f GiB, %s) into zero-copy UVA RAM in %.2fs\n",
                   ple_bytes / 1073741824.0, used_mmap ? "mmap+HostReg" : "HostAlloc+fread", now_sec() - tp);
        });

        // Warm up cuBLAS BF16-TC + FP16-TC kernels + reset_state() CONCURRENTLY while PLE registers!
        {
            float al = 1.0f, be = 0.0f;
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            int wb = pf_chunk;
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 288, wb, 8192, &al,
                d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
                d_hc_down_inj_f32, CUDA_R_32F, 288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
                d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
                d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (d_pf_A_f16 != nullptr) {
                CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                    d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                    d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        reset_state();
        ple_load_th.join();

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
        printf("Ready! max_seq=%d (%s KV, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               max_seq, kv_str, (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0);
        capture_graphs();
    }

    void allocate_states_and_scratch(bool enable_wy) {
        CUDA_CHECK(cudaMalloc(&d_ple_prev, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_state[i],     32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv[i],    (size_t)max_verify_T * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_save[i],    (size_t)max_verify_T * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save[i],  (size_t)max_verify_T * 12288 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(float*), cudaMemcpyHostToDevice));

        // KV Cache (10 QSA layers)
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(int8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            } else {
                size_t kb = (size_t)max_seq * 2 * 128 * sizeof(uint8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            }
            CUDA_CHECK(cudaMalloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_k_sc[q],  (size_t)max_groups * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_tail[q],  3 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16)));
        }

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMalloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            }
        }

        int C = pf_chunk;
        CUDA_CHECK(cudaMalloc(&d_tok_ids, C * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_len, sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_hyper,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_normed, (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_inj_f32, (size_t)C * 288 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_down, (size_t)C * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_up,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mixed,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_inj_w,   (size_t)C * 4 * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_q8_8192, (size_t)C * 256 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_256,  (size_t)C * 8   * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_2048, (size_t)C * 64  * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_4096, (size_t)C * 128 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_512,  (size_t)C * 16  * sizeof(block_q8_1)));

        CUDA_CHECK(cudaMalloc(&d_ple_emb, (size_t)C * PLE_IN_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_k,   (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_kn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_qn,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_v,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_gv,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ple_gvn, (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_gdn_qkvz,  (size_t)C * 12288 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_gdn_ba_f32,(size_t)C * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gdn_core,  (size_t)C * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_block_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_q_raw,    (size_t)C * 8192 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v_raw,    (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_idx_qk,   (size_t)C * 640 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_rot,    (size_t)C * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q_gate,   (size_t)C * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)C * 4096 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_idx_q_s8, (size_t)C * 4 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_idx_q_sc, (size_t)C * 4 * sizeof(float)));
        // Score buffer: idx_batch tokens * max_groups floats (4 MiB at 64K, 16 MiB at 1M!)
        idx_batch = (max_groups <= 32768) ? 64 : 16;
        CUDA_CHECK(cudaMalloc(&d_qsa_scores, (size_t)idx_batch * max_groups * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qsa_topk,   (size_t)C * 512 * sizeof(int)));
        // Split-KV scratch (n_splits=16 for ALL verify sizes T=1..max_verify_T -> 100% 0-DIFF parity!)
        size_t max_part_slots = std::max<size_t>((size_t)max_verify_T * 16 * 16, (size_t)C * 16 * 1);
        CUDA_CHECK(cudaMalloc(&d_part_O, max_part_slots * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_m, max_part_slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_l, max_part_slots * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_router_logits, (size_t)C * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids,      (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,        (size_t)C * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_cnt,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_off,       257 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act_exp,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_act,         sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok,    (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_slot,   (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_exp,      1024 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_start,    1024 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tile_cnt,      1024 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_tiles,       sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hc_part4,      (size_t)4 * max_verify_T * 260 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fuse_cnt,      1024 * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_fuse_cnt,       0, 1024 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_moe_inter_q8,  (size_t)C * 8 * 16 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_moe_part8,     (size_t)C * 8 * HIDDEN_SIZE * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_sh_g,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_u,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_act,      (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_out,      (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_gate_f32, (size_t)C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_gate_part, (size_t)C * 64 * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int)));

        // Prefill cuBLAS workspace: W [12288, 2048] = 48 MiB + A_f16 [C, 4096] = 8 MiB (for 114-TFLOPS FP16-TC!)
        CUDA_CHECK(cudaMalloc(&d_pf_W_bf16, (size_t)12288 * 2048 * sizeof(__nv_bfloat16)));
        if (enable_wy) CUDA_CHECK(cudaMalloc(&d_pf_A_f16, (size_t)C * 4096 * sizeof(half)));

        // Wave 4.5 Chunk-64 WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB GPUs!)
        if (enable_wy) {
            int C_pad = ((C + 63) / 64) * 64;
            int n_ch_max = C_pad / 64;
            CUDA_CHECK(cudaMalloc(&d_wy_W,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_wy_U,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_wy_Q,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_wy_K,     (size_t)32 * C_pad * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_wy_Mqk,   (size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_wy_Glast, (size_t)32 * n_ch_max * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_wy_halo,  (size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * sizeof(float)));
        }

        if (has_dflash) {
            CUDA_CHECK(cudaMalloc(&d_df_taps,     (size_t)C * 10240 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_h,    (size_t)C * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_kv,   (size_t)C * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_x,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_xn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_c1,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_coeffs,   8 * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_qkv,      8 * 2560 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_attn,     8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_o,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_gu,       8 * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_dn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_hproj,    8 * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_10240, (size_t)C * 320 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_2048,  (size_t)C * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_6144,  8 * 192 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_part_v,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_i,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_v,  7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_i,  7 * 16 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_anchor,   sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_block,    8 * sizeof(int64_t)));
            CUDA_CHECK(cudaMemset(d_df_part_v,  0, 7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_df_part_i,  0, 7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_df_top16_v, 0, 7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_df_top16_i, 0, 7 * 16 * sizeof(int64_t)));
            if (d_df_lm_q4 != nullptr) {
                CUDA_CHECK(cudaMalloc(&d_df_lm_supp_q4, (size_t)DF_SUPP_MAX_TILES * 64 * sizeof(s8tc_tile_q4_0)));
                CUDA_CHECK(cudaMalloc(&d_df_supp_ids,   (size_t)DF_SUPP_MAX_TOKS * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_df_n_supp_tiles, sizeof(int)));
                CUDA_CHECK(cudaMemset(d_df_lm_supp_q4,  0, (size_t)DF_SUPP_MAX_TILES * 64 * sizeof(s8tc_tile_q4_0)));
                CUDA_CHECK(cudaMemset(d_df_n_supp_tiles, 0, sizeof(int)));
                h_df_supp_ids.assign(DF_SUPP_MAX_TOKS, -1);
                CUDA_CHECK(cudaMemcpy(d_df_supp_ids, h_df_supp_ids.data(), (size_t)DF_SUPP_MAX_TOKS * sizeof(int), cudaMemcpyHostToDevice));
                k_df_gather_supp_q4<<<dim3(DF_SUPP_MAX_TILES, 4), 256, 0, stream>>>(
                    reinterpret_cast<const s8tc_tile_q4_0*>(d_df_lm_q4), d_df_supp_ids, d_df_lm_supp_q4, 0);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
    }

    inline bool is_in_df_static_vocab(int64_t tok) const {
        return (tok >= 0 && tok < df_vocab_limit) || (tok >= 248032 && tok < VOCAB_SIZE);
    }

    void seed_df_prompt_supplement(const std::vector<int64_t>& ids) {
        if (!has_dflash || d_df_lm_q4 == nullptr || d_df_lm_supp_q4 == nullptr) return;
        df_supp_map.clear();
        h_df_supp_ids.assign(DF_SUPP_MAX_TOKS, -1);
        df_supp_prompt_cnt = 0;
        df_supp_ring_idx   = 0;
        if (df_vocab_limit >= VOCAB_SIZE) {
            if (h_df_n_supp_tiles != 0) {
                h_df_n_supp_tiles = 0;
                CUDA_CHECK(cudaMemcpyAsync(d_df_n_supp_tiles, &h_df_n_supp_tiles, sizeof(int), cudaMemcpyHostToDevice, stream));
            }
            return;
        }
        int cnt = 0;
        for (int i = (int)ids.size() - 1; i >= 0 && cnt < DF_SUPP_PROMPT_CAP; --i) {
            int64_t t = ids[i];
            if (t < 0 || t >= VOCAB_SIZE || is_in_df_static_vocab(t)) continue;
            int ti = (int)t;
            if (df_supp_map.find(ti) == df_supp_map.end()) {
                df_supp_map[ti] = cnt;
                h_df_supp_ids[cnt] = ti;
                ++cnt;
            }
        }
        df_supp_prompt_cnt = cnt;
        h_df_n_supp_tiles  = (cnt + 15) >> 4;
        CUDA_CHECK(cudaMemcpy(d_df_n_supp_tiles, &h_df_n_supp_tiles, sizeof(int), cudaMemcpyHostToDevice));
        if (h_df_n_supp_tiles > 0) {
            CUDA_CHECK(cudaMemcpy(d_df_supp_ids, h_df_supp_ids.data(),
                (size_t)h_df_n_supp_tiles * 16 * sizeof(int), cudaMemcpyHostToDevice));
            k_df_gather_supp_q4<<<dim3(h_df_n_supp_tiles, 4), 256, 0, stream>>>(
                reinterpret_cast<const s8tc_tile_q4_0*>(d_df_lm_q4), d_df_supp_ids, d_df_lm_supp_q4, 0);
        }
    }

    void update_df_rolling_supplement(const int64_t* verified_toks, int n_acc) {
        if (!has_dflash || d_df_lm_q4 == nullptr || d_df_lm_supp_q4 == nullptr || df_vocab_limit >= VOCAB_SIZE) return;
        uint32_t dirty_tiles = 0;
        int ring_base = df_supp_prompt_cnt;
        int ring_cap  = DF_SUPP_MAX_TOKS - ring_base;
        if (ring_cap <= 0) return;
        for (int k = 0; k < n_acc; ++k) {
            int64_t t = verified_toks[k];
            if (t < 0 || t >= VOCAB_SIZE || is_in_df_static_vocab(t)) continue;
            int ti = (int)t;
            if (df_supp_map.find(ti) != df_supp_map.end()) continue;
            int slot = ring_base + (df_supp_ring_idx % ring_cap);
            ++df_supp_ring_idx;
            int old_tok = h_df_supp_ids[slot];
            if (old_tok >= 0) df_supp_map.erase(old_tok);
            h_df_supp_ids[slot] = ti;
            df_supp_map[ti] = slot;
            dirty_tiles |= (1u << (slot >> 4));
        }
        if (dirty_tiles != 0) {
            int active_toks = ring_base + std::min(df_supp_ring_idx, ring_cap);
            int need_tiles  = (active_toks + 15) >> 4;
            if (need_tiles > h_df_n_supp_tiles) {
                h_df_n_supp_tiles = need_tiles;
                CUDA_CHECK(cudaMemcpy(d_df_n_supp_tiles, &h_df_n_supp_tiles, sizeof(int), cudaMemcpyHostToDevice));
            }
            for (int tl = (ring_base >> 4); tl < h_df_n_supp_tiles; ++tl) {
                if (dirty_tiles & (1u << tl)) {
                    CUDA_CHECK(cudaMemcpy(d_df_supp_ids + tl * 16, h_df_supp_ids.data() + tl * 16,
                        16 * sizeof(int), cudaMemcpyHostToDevice));
                    k_df_gather_supp_q4<<<dim3(1, 4), 256, 0, stream>>>(
                        reinterpret_cast<const s8tc_tile_q4_0*>(d_df_lm_q4), d_df_supp_ids, d_df_lm_supp_q4, tl);
                }
            }
        }
    }

    void reset_state() {
        cur_pos = 0;
        df_ctx_len = 0;
        kv_valid_ids.clear();
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Core Target Forward Pass (B=1, B=8 verify, or B<=256 prefill!)
    // ========================================================================
    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head) {
        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        bool exact_path    = (is_verify || B <= 64);
        bool need_dense_q8 = exact_path;

        // 0. Phase 6: On large non-graph prefill batches (!exact_path, B > 64 -> 16+ MB random host-RAM reads!),
        //    fork high-priority async ple_stream so PCIe 4.0 x16 lookup overlaps 100% of Layer 0 while keeping
        //    T=1/T=8/DF+Verify captured HIP Graphs 100% single-stream monolithic AQL burst (0 HSA signal split!)
        const bool async_ple = (!exact_path && ple_stream != nullptr);
        if (async_ple) {
            CUDA_CHECK(cudaEventRecord(ev_ple_fork, stream));
            CUDA_CHECK(cudaStreamWaitEvent(ple_stream, ev_ple_fork, 0));
            k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, ple_stream>>>(
                d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
            if (!is_verify) {
                k_ple_prev_commit_iq<<<1, 32, 0, ple_stream>>>(d_ple_prev, d_tok_ids, B);
            }
            CUDA_CHECK(cudaEventRecord(ev_ple_done, ple_stream));
        }

        // 1. Embed + widen to 4 streams [B, 8192]
        if (use_ext_embed && d_ext_embed != nullptr) {
            k_ext_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_ext_embed, d_hyper);
        } else {
            k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
        }
        // Initial grouped RMSNorm for Layer 0 attn HC
        k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);

        int gdn_idx = 0, qsa_idx = 0, tap_idx = 0;

        // Wave 4.6 / Phase 5: 4-way multi-block split-K HC down_inj (+ fused atomic epilogue on RDNA3 = -80 launches/step!)
        auto run_hc_down_inj = [&](const GMat& W) {
            if (exact_path && W.is_s8tc && (W.K & 127) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
#if defined(__HIP_PLATFORM_AMD__)
                if (W.N == 260 && d_fuse_cnt != nullptr) {
                    auto launch_sk4_f = [&](auto bt_tag, auto t1_tag) {
                        constexpr int BT = decltype(bt_tag)::value;
                        constexpr bool IS_T1 = decltype(t1_tag)::value;
                        int gz = (B + BT * 8 - 1) / (BT * 8);
                        #define CALL_HC_SK4F(GT) k_s8tc_packed_16r_sk4x8_fused_hc<GT, BT, IS_T1><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, d_hc_down, d_q8_256, d_inj_w, d_fuse_cnt, W.N, W.K, B)
                        DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4F);
                        #undef CALL_HC_SK4F
                    };
                    if      (B == 1)  launch_sk4_f(std::integral_constant<int, 1>{}, std::true_type{});
                    else if (B <= 8)  launch_sk4_f(std::integral_constant<int, 1>{}, std::false_type{});
                    else if (B <= 16) launch_sk4_f(std::integral_constant<int, 2>{}, std::false_type{});
                    else              launch_sk4_f(std::integral_constant<int, 4>{}, std::false_type{});
                    return;
                }
#endif
                auto launch_sk4 = [&](auto bt_tag, auto t1_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    constexpr bool IS_T1 = decltype(t1_tag)::value;
                    int gz = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_HC_SK4(GT) k_s8tc_packed_16r_sk4x8_part<GT, BT, IS_T1><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                    DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4);
                    #undef CALL_HC_SK4
                };
                if      (B == 1)  launch_sk4(std::integral_constant<int, 1>{}, std::true_type{});
                else if (B <= 8)  launch_sk4(std::integral_constant<int, 1>{}, std::false_type{});
                else if (B <= 16) launch_sk4(std::integral_constant<int, 2>{}, std::false_type{});
                else              launch_sk4(std::integral_constant<int, 4>{}, std::false_type{});
                k_hc_down_silu_q8_inj_sk4<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else {
                matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
                int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 288 : W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
            }
        };

        // Phase 4: Fused HC Up-Projection + Sigmoid Stream Mix + Inline Q8_1 (+ optional sh_gate_part)
        // Best for B <= 16 (2-4 KB LDS -> 6 WG/WGP; for B > 16, standard 64r keeps higher occupancy!)
        auto run_hc_up_mix = [&](const GMat& W_up, const __nv_bfloat16* norm_in, block_q8_1* out_q8,
                                 const float* sh_gw, float* sh_gp) -> bool {
            if (exact_path && B <= 16 && W_up.is_s8tc && W_up.N == HC_DIM && W_up.K == HC_LOW_RANK) {
                auto launch_hm = [&](auto bt_tag, auto t1_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    constexpr bool IS_T1 = decltype(t1_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_HC_UP_MIX(GT) k_hc_up_mix_q8<GT, BT, IS_T1><<<dim3(64, gy), 256, 0, stream>>>(W_up.ptr, d_q8_256, norm_in, d_mixed, out_q8, sh_gw, sh_gp, B)
                    DISPATCH_S8TC_TYPE(W_up.gtype, CALL_HC_UP_MIX);
                    #undef CALL_HC_UP_MIX
                };
                if      (B == 1)  launch_hm(std::integral_constant<int, 1>{}, std::true_type{});
                else if (B <= 8)  launch_hm(std::integral_constant<int, 1>{}, std::false_type{});
                else              launch_hm(std::integral_constant<int, 2>{}, std::false_type{});
                return true;
            }
            return false;
        };

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                if (async_ple) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_ple_done, 0));
                } else {
                    k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, stream>>>(
                        d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
                    if (!is_verify) {
                        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B);
                    }
                }
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__))
                if (exact_path && w_ple_key.gtype == GGML_TYPE_BF16 && w_ple_val.gtype == GGML_TYPE_BF16
                    && w_ple_key.K == w_ple_val.K && (w_ple_key.K & 15) == 0) {
                    int nt_dual = ((w_ple_key.N + 15) >> 4) + ((w_ple_val.N + 15) >> 4);
                    k_bf16_tc_dual_16r_sk4<<<dim3(nt_dual, (B + 7) / 8), 128, 0, stream>>>(
                        reinterpret_cast<const __nv_bfloat16*>(w_ple_key.ptr), d_ple_k, w_ple_key.N,
                        reinterpret_cast<const __nv_bfloat16*>(w_ple_val.ptr), d_ple_v, w_ple_val.N,
                        d_ple_emb, w_ple_key.K, B);
                } else
#endif
                {
                    matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, exact_path);
                    matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, exact_path);
                }
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, d_ple_gvn);
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, d_ple_gvn, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B);
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
            }

            // Attention Hyper-Connection Input Mix (fused hc_up + mix + Q8_1!)
            run_hc_down_inj(lw.ahc_down_inj);
            if (!run_hc_up_mix(lw.ahc_up, d_normed, need_dense_q8 ? d_q8_2048 : nullptr, nullptr, nullptr)) {
                matmul_iq(lw.ahc_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
                k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr);
            }

            // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}!
            if (has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, tap_idx);
                tap_idx++;
            }

            // Attention / GDN Sub-Block
            if (l % 4 != 3) {
                int gi = gdn_idx++;
                if (exact_path && lw.gdn_qkvz.is_s8tc && lw.gdn_ba.is_s8tc
                    && lw.gdn_qkvz.K == lw.gdn_ba.K && lw.gdn_ba.gtype == GGML_TYPE_Q8_0) {
                    int n_tot = ((lw.gdn_qkvz.N + 15) >> 4) + ((lw.gdn_ba.N + 15) >> 4);
                    auto launch_gdn_dual = [&](auto bt_tag, auto t1_tag) {
                        constexpr int BT = decltype(bt_tag)::value;
                        constexpr bool IS_T1 = decltype(t1_tag)::value;
                        int gy = (B + BT * 8 - 1) / (BT * 8);
                        #define CALL_GDN_DUAL(GT0) k_s8tc_packed_dual_hetero_16r_sk4<GT0, GGML_TYPE_Q8_0, BT, IS_T1><<<dim3(n_tot, gy), 128, 0, stream>>>(lw.gdn_qkvz.ptr, d_gdn_qkvz, lw.gdn_qkvz.N, lw.gdn_ba.ptr, d_gdn_ba_f32, lw.gdn_ba.N, d_q8_2048, lw.gdn_qkvz.K, B)
                        DISPATCH_S8TC_TYPE(lw.gdn_qkvz.gtype, CALL_GDN_DUAL);
                        #undef CALL_GDN_DUAL
                    };
                    if      (B == 1)  launch_gdn_dual(std::integral_constant<int, 1>{}, std::true_type{});
                    else if (B <= 8)  launch_gdn_dual(std::integral_constant<int, 1>{}, std::false_type{});
                    else if (B <= 16) launch_gdn_dual(std::integral_constant<int, 2>{}, std::false_type{});
                    else              launch_gdn_dual(std::integral_constant<int, 4>{}, std::false_type{});
                } else {
                    matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, d_gdn_qkvz, B, false, false, exact_path);
                    matmul_iq(lw.gdn_ba,   d_mixed, d_q8_2048, d_gdn_ba_f32, B, true, false, exact_path);
                }
                if (!is_verify && B >= 64 && d_wy_W != nullptr) {
                    // Wave 4.5: Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (53ms -> ~15ms!)
                    int n_ch  = (B + 63) / 64;
                    int C_pad = n_ch * 64;
                    k_pf_gdn_conv1d_save_halo_iq<<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                        d_gdn_qkvz, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                    k_pf_gdn_conv1d_silu_par_iq<<<dim3(64, n_ch), 128, 0, stream>>>(
                        d_gdn_qkvz, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        d_gdn_qkvz, d_gdn_ba_f32, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
                } else {
                    k_gdn_conv1d_silu_fast_iq<<<64, 128, 0, stream>>>(
                        d_gdn_qkvz, lw.gdn_conv, d_gdn_conv_state[gi],
                        is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B,
                        is_verify ? d_gdn_qkvz_save[gi] : nullptr,
                        is_verify ? d_gdn_ba_f32 : nullptr,
                        is_verify ? d_gdn_ba_save[gi] : nullptr);
                    if (is_verify && B >= 64 && d_wy_W != nullptr) {
                        // Wave 4.7: Chunk-64 WY read-only GDN verify (4x faster at T=64/128!)
                        int n_ch  = (B + 63) / 64;
                        int C_pad = n_ch * 64;
                        k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                            d_gdn_qkvz, d_gdn_ba_f32, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                        k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                            d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                            d_gdn_state[gi], nullptr, d_gdn_core, B, C_pad, n_ch);
                    } else {
                        // Wave 2: Read-only GDN verify (state_out=nullptr) eliminates 120 MB/step global writes + 60 MiB VRAM!
                        k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                            d_gdn_qkvz, d_gdn_ba_f32, lw.gdn_neg_A, lw.gdn_dt_bias,
                            d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                            d_gdn_core, B);
                    }
                }
                k_gdn_norm_gate_q8<<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, d_gdn_qkvz, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
            } else {
                int qi = qsa_idx++;
                bool ran_idx_qk_fused = false;
                if (exact_path && lw.attn_q.is_s8tc && lw.attn_k.is_s8tc && lw.attn_v.is_s8tc
                    && lw.attn_q.gtype == lw.attn_k.gtype && lw.attn_q.gtype == lw.attn_v.gtype
                    && lw.attn_q.K == lw.attn_k.K && lw.attn_q.K == lw.attn_v.K) {
                    int n_tot = ((lw.attn_q.N + 15) >> 4) + ((lw.attn_k.N + 15) >> 4) + ((lw.attn_v.N + 15) >> 4);
#if defined(__HIP_PLATFORM_AMD__)
                    if (B <= 8 && lw.attn_idx_qk.gtype == GGML_TYPE_BF16 && lw.attn_idx_qk.K == lw.attn_q.K && (lw.attn_idx_qk.K & 15) == 0) {
                        int n_quad = n_tot + ((lw.attn_idx_qk.N + 15) >> 4);
                        const __nv_bfloat16* w_idx_bf = reinterpret_cast<const __nv_bfloat16*>(lw.attn_idx_qk.ptr);
                        if (B == 1) {
                            #define CALL_QKV_Q1(GT) k_s8tc_packed_qkv_bf16_idx_16r_sk4<GT, true><<<dim3(n_quad, 1), 128, 0, stream>>>(lw.attn_q.ptr, d_q_raw, lw.attn_q.N, lw.attn_k.ptr, d_k_raw, lw.attn_k.N, lw.attn_v.ptr, d_v_raw, lw.attn_v.N, w_idx_bf, d_idx_qk, lw.attn_idx_qk.N, d_q8_2048, d_mixed, lw.attn_q.K, 1)
                            DISPATCH_S8TC_TYPE(lw.attn_q.gtype, CALL_QKV_Q1);
                            #undef CALL_QKV_Q1
                        } else {
                            #define CALL_QKV_Q8(GT) k_s8tc_packed_qkv_bf16_idx_16r_sk4<GT, false><<<dim3(n_quad, 1), 128, 0, stream>>>(lw.attn_q.ptr, d_q_raw, lw.attn_q.N, lw.attn_k.ptr, d_k_raw, lw.attn_k.N, lw.attn_v.ptr, d_v_raw, lw.attn_v.N, w_idx_bf, d_idx_qk, lw.attn_idx_qk.N, d_q8_2048, d_mixed, lw.attn_q.K, B)
                            DISPATCH_S8TC_TYPE(lw.attn_q.gtype, CALL_QKV_Q8);
                            #undef CALL_QKV_Q8
                        }
                        ran_idx_qk_fused = true;
                    }
#endif
                    if (!ran_idx_qk_fused) {
                        auto launch_qkv = [&](auto bt_tag, auto t1_tag) {
                            constexpr int BT = decltype(bt_tag)::value;
                            constexpr bool IS_T1 = decltype(t1_tag)::value;
                            int gy = (B + BT * 8 - 1) / (BT * 8);
                            #define CALL_QKV_TRIPLE(GT) k_s8tc_packed_triple_16r_sk4<GT, BT, IS_T1><<<dim3(n_tot, gy), 128, 0, stream>>>(lw.attn_q.ptr, d_q_raw, lw.attn_q.N, lw.attn_k.ptr, d_k_raw, lw.attn_k.N, lw.attn_v.ptr, d_v_raw, lw.attn_v.N, d_q8_2048, lw.attn_q.K, B)
                            DISPATCH_S8TC_TYPE(lw.attn_q.gtype, CALL_QKV_TRIPLE);
                            #undef CALL_QKV_TRIPLE
                        };
                        if      (B == 1)  launch_qkv(std::integral_constant<int, 1>{}, std::true_type{});
                        else if (B <= 8)  launch_qkv(std::integral_constant<int, 1>{}, std::false_type{});
                        else if (B <= 16) launch_qkv(std::integral_constant<int, 2>{}, std::false_type{});
                        else              launch_qkv(std::integral_constant<int, 4>{}, std::false_type{});
                    }
                } else {
                    matmul_iq(lw.attn_q, d_mixed, d_q8_2048, d_q_raw, B, false, false, exact_path);
                    matmul_iq(lw.attn_k, d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                    matmul_iq(lw.attn_v, d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                }
                if (!ran_idx_qk_fused) {
                    matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path);
                }

                k_qsa_qkv_rope_store_kv_iq<<<dim3(B, 25), 256, 0, stream>>>(
                    d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                    lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                    d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                    d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_idx_k_grp[qi], d_idx_k_sc[qi],
                    is_verify ? d_idx_raw_save[qi] : nullptr,
                    pos_ptr, pos_imm, kv_mode);
                if (!is_verify) {
                    k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                        d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                }

                // Native QSA Top-512 Groups Sparse Selection when use_sparse (else exact dense!)
                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, 1);
                        k_qsa_topk_512grp_iq<<<1, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups);
                    } else if (B <= 8) {
                        k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, B);
                        k_qsa_topk_512grp_iq<<<B, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups);
                    } else {
                        // Wave 4.5: Batched 64-query concurrent QSA indexer (27ms -> ~3ms at B=1024!)
                        for (int q0 = 0; q0 < B; q0 += idx_batch) {
                            int qb = std::min(idx_batch, B - q0);
                            int n_q8 = (qb + 7) / 8;
                            int n_sp = (n_q8 >= 4) ? 64 : 128;
                            k_qsa_idx_score_s8tc_batched<<<dim3(n_sp, n_q8), 128, 0, stream>>>(
                                d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores,
                                pos_ptr, pos_imm + q0, max_groups, qb);
                            k_qsa_topk_512grp_iq<<<qb, 512, 0, stream>>>(
                                d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups);
                        }
                    }
                    topk_arg = d_qsa_topk;
                }

                // Wave 4.5: Keep n_splits=16 across ALL verify sizes (T=1/8/16/32/64) for 100% 0-DIFF parity!
                int n_splits = (is_verify || B == 1) ? 16 : 1;
                if (!is_verify && B >= 64) {
                    // Wave 4 / Phase 6: GQA-8 FP16-TC Attention (+ 2-Token 100% RDNA3 16x16x16 WMMA on dense causal prefill!)
#if defined(__HIP_PLATFORM_AMD__)
                    if (topk_arg == nullptr && n_splits == 1) {
                        int g2 = (B + 1) >> 1;
                        if (kv_mode == 0) {
                            k_qsa_gqa8_2tok_f16tc_amd<0><<<dim3(g2, 2, 1), 128, 0, stream>>>(
                                d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr,
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B);
                        } else if (kv_mode == 1) {
                            k_qsa_gqa8_2tok_f16tc_amd<1><<<dim3(g2, 2, 1), 128, 0, stream>>>(
                                d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B);
                        } else {
                            k_qsa_gqa8_2tok_f16tc_amd<2><<<dim3(g2, 2, 1), 128, 0, stream>>>(
                                d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                                d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B);
                        }
                    } else
#endif
                    if (kv_mode == 0) {
                        k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else if (kv_mode == 1) {
                        k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else {
                        k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    }
                } else {
                    if (kv_mode == 0) {
                        k_qsa_splitkv_gqa8_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else if (kv_mode == 1) {
                        k_qsa_splitkv_gqa8_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else {
                        k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    }
                }
                k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
                matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
            }

            // Attn HC Combine + Next FFN HC Norm + Inline Q8_1
            k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);

            // FFN Hyper-Connection Input Mix (fused hc_up + mix + Q8_1 + sh_gate_part!)
            run_hc_down_inj(lw.mhc_down_inj);
            bool used_fused_mhc = run_hc_up_mix(lw.mhc_up, d_normed, d_q8_2048, lw.moe_sh_gate, d_sh_gate_part);
            if (!used_fused_mhc) {
                matmul_iq(lw.mhc_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
                k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, d_q8_2048, lw.moe_sh_gate, d_sh_gate_f32);
            }

            // Shared Expert (Q8_0) + Triple-Fused SwiGLU & F32 Router on RDNA3 (-80 launches/step!)
            bool ran_router_fused = false;
            bool ran_sh_swiglu_fused = false;
            if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
                && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
#if defined(__HIP_PLATFORM_AMD__)
                if (d_fuse_cnt != nullptr && lw.moe_sh_g.N == 512 && lw.moe_sh_g.K == 2048
                    && lw.moe_router.gtype == GGML_TYPE_F32 && lw.moe_router.N == 256 && lw.moe_router.K == 2048) {
                    const float* w_rf32 = reinterpret_cast<const float*>(lw.moe_router.ptr);
                    auto launch_sh_rf = [&](auto bt_tag, auto t1_tag) {
                        constexpr int BT = decltype(bt_tag)::value;
                        constexpr bool IS_T1 = decltype(t1_tag)::value;
                        int gy = (B + BT * 8 - 1) / (BT * 8);
                        #define CALL_SH_RF(GT) k_s8tc_sh_gu_swiglu_and_router_f32<GT, BT, IS_T1><<<dim3(320, gy), 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_fuse_cnt + 128, w_rf32, d_mixed, d_router_logits, B)
                        DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_RF);
                        #undef CALL_SH_RF
                    };
                    if      (B == 1)  launch_sh_rf(std::integral_constant<int, 1>{}, std::true_type{});
                    else if (B <= 8)  launch_sh_rf(std::integral_constant<int, 1>{}, std::false_type{});
                    else if (B <= 16) launch_sh_rf(std::integral_constant<int, 2>{}, std::false_type{});
                    else              launch_sh_rf(std::integral_constant<int, 4>{}, std::false_type{});
                    ran_router_fused = true;
                    ran_sh_swiglu_fused = true;
                }
#endif
                if (!ran_sh_swiglu_fused) {
                    int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4);
                    auto launch_sh_dual = [&](auto bt_tag, auto t1_tag) {
                        constexpr int BT = decltype(bt_tag)::value;
                        constexpr bool IS_T1 = decltype(t1_tag)::value;
                        int gy = (B + BT * 8 - 1) / (BT * 8);
                        #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT, IS_T1><<<dim3(dual_g, gy), 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                        DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                        #undef CALL_SH_DUAL
                    };
                    if      (B == 1)  launch_sh_dual(std::integral_constant<int, 1>{}, std::true_type{});
                    else if (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{}, std::false_type{});
                    else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{}, std::false_type{});
                    else              launch_sh_dual(std::integral_constant<int, 4>{}, std::false_type{});
                }
            } else {
                matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path);
                matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path);
            }
            if (!ran_sh_swiglu_fused) {
                k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
            }
            matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path);

            // MoE Router (F32) -> 1-Barrier Register Top-8 Softmax (+ Fused MoE Grouping on RDNA3 = -40 launches/step!)
            if (!ran_router_fused) {
                matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
            }
            bool ran_moe_group_fused = false;
#if defined(__HIP_PLATFORM_AMD__)
            if (B >= 2 && exact_path && d_fuse_cnt != nullptr && (d_exp_hist == nullptr || is_verify)) {
                k_router_topk8_fused_group_iq<<<B, 256, 0, stream>>>(
                    d_router_logits, d_topk_ids, d_topk_w, B, d_fuse_cnt + 256,
                    d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot);
                ran_moe_group_fused = true;
            }
#endif
            if (!ran_moe_group_fused) {
                k_router_topk8_1bar_iq<<<B, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w);
            }
            if (d_exp_hist != nullptr && !is_verify) {
                launch_acc_exp_hist(l, B);
            }

            // MoE Routed Experts (Unified Hot-VRAM / Cold-UVA Pointer Array!)
            if (B == 1) {
                #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
                #undef CALL_MOE_GU_T1
#if defined(__HIP_PLATFORM_AMD__)
                #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 32), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#else
                #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 128), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#endif
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
                #undef CALL_MOE_DN_T1
            } else {
                bool use_wl = (!exact_path);
                if (!ran_moe_group_fused) {
                    k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
                        use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
                }
                int max_exp_grid = (B <= 8) ? 64 : ((B <= 16) ? 128 : 256);
                if (exact_path) {
                    // Exact __dp4a grouped MoE (100% 0-diff across T=1, 8, 16, 32, 64, 128!)
                    if (B <= 16) {
                        #define CALL_MOE_GU_GRP(GT) k_moe_gu_silu_q8_grouped_v2<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_GRP);
                        #undef CALL_MOE_GU_GRP
                    } else {
                        #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                        #undef CALL_MOE_GU_PF8
                    }
#if defined(__HIP_PLATFORM_AMD__)
                    #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(max_exp_grid, 32), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#else
                    #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(max_exp_grid, 128), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#endif
                    DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                    #undef CALL_MOE_DN_GRP
                } else {
                    // Wave 4.6 Prefill (B > 64): 64-Token Ping-Pong Work-Tile Direct-INT8-TC (ALL 6 I-quants incl. IQ1_M!)
                    // At B<=2048, sum_e ceil(c_e/64) <= (16384 + 256*63)/64 = 508 <= 512!
                    int wl_grid = (B <= 1024) ? 384 : 512;
                    if (gtype_supports_moe_s8tc(lw.gu_type)) {
                        #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                        #undef CALL_MOE_GU_WL
                    } else {
                        #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                        #undef CALL_MOE_GU_PF
                    }
                    if (gtype_supports_moe_s8tc(lw.dn_type)) {
#if defined(__HIP_PLATFORM_AMD__)
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#else
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(wl_grid, 64), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#endif
                        DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                        #undef CALL_MOE_DN_WL
                    } else {
#if defined(__HIP_PLATFORM_AMD__)
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 32), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#else
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 128), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
#endif
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                        #undef CALL_MOE_DN_PF
                    }
                }
            }

            // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
            // Keep FP32 direct combine across ALL verify sizes (B<=64) for 100% 0-DIFF; use 1-read pre-reducer on prefill!
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
            float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
            if (!is_verify && B > 64) {
                k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, nullptr);
            } else {
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, nullptr, d_moe_part8, d_sh_out,
                    used_fused_mhc ? nullptr : d_sh_gate_f32, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, (l + 1 < NUM_LAYERS) ? d_q8_8192 : nullptr,
                    used_fused_mhc ? d_sh_gate_part : nullptr);
            }
        }

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head) {
            int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            launch_output_hc_and_lmhead(norm_src, lm_B);
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void launch_acc_exp_hist(int layer, int B);
    void enable_expert_profiler() {
        if (!d_exp_hist) {
            CUDA_CHECK(cudaMalloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_step_latency() {
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            double wt0 = now_sec();
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            double wall_ms = (now_sec() - wt0) * 1000.0;
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE] %-24s: wall=%.3f ms | event=%.3f ms\n", name, wall_ms / iters, ms / iters);
        };
        int p0 = 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        bench("T=1 dense (graph)",       [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 15);
        bench("T=1 dense (graph+sync)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); CUDA_CHECK(cudaStreamSynchronize(stream)); }, 20);
        bench("T=1 dense (NO-GRAPH)",    [&]() { forward_target_body(1, false, false, d_pos, 0, true); }, 20);
        bench("T=1 dense (NO-GRAPH+s)",  [&]() { forward_target_body(1, false, false, d_pos, 0, true); CUDA_CHECK(cudaStreamSynchronize(stream)); }, 20);
        bench("T=8 verify (graph)",      [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20);
        bench("T=8 verify (NO-GRAPH+s)", [&]() { forward_target_body(8, true, false, d_pos, 0, true); CUDA_CHECK(cudaStreamSynchronize(stream)); }, 20);
        if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15);
        if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10);
        if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10);
        if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8);
        if (has_dflash) {
            bench("DFlash2 draft (graph)",    [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 30);
            bench("DFlash2 draft (NO-GRAPH)", [&]() { dflash2_draft_body(d_df_ctx_len, 0); CUDA_CHECK(cudaStreamSynchronize(stream)); }, 30);
            bench("DF+Verify mega (graph)",   [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 15);
            bench("DF+Verify (NO-GRAPH+s)",   [&]() { dflash2_draft_body(d_df_ctx_len, 0, d_tok_ids); forward_target_body(8, true, false, d_pos, 0, true); CUDA_CHECK(cudaStreamSynchronize(stream)); }, 20);
            bench("commit(acc=5, graph)",     [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
            bench("commit(acc=5, NO-GRAPH)",  [&]() { commit_verify_state_body(5, d_pos, 0); CUDA_CHECK(cudaStreamSynchronize(stream)); }, 30);
        }
        // Component micro-profile (per-op cost for T=1 and T=8!)
        const auto& lw0 = layers[0];
        const auto& lw3 = layers[3];
        bench("30x s8tc gdn.qkvz T=1", [&]() { for (int i=0;i<30;++i) matmul_iq(layers[(i/3)*4+(i%3)].gdn_qkvz, d_mixed, d_q8_2048, d_gdn_qkvz, 1, false, false, true); }, 5);
        bench("30x s8tc gdn.qkvz T=8", [&]() { for (int i=0;i<30;++i) matmul_iq(layers[(i/3)*4+(i%3)].gdn_qkvz, d_mixed, d_q8_2048, d_gdn_qkvz, 8, false, false, true); }, 5);
        bench("30x s8tc gdn.out T=1",  [&]() { for (int i=0;i<30;++i) matmul_iq(layers[(i/3)*4+(i%3)].gdn_out, d_gdn_core, d_q8_4096, d_block_out, 1, false, false, true); }, 5);
        bench("30x s8tc gdn.out T=8",  [&]() { for (int i=0;i<30;++i) matmul_iq(layers[(i/3)*4+(i%3)].gdn_out, d_gdn_core, d_q8_4096, d_block_out, 8, false, false, true); }, 5);
        bench("80x hc_down_inj T=1",   [&]() { for (int l=0;l<40;++l) {
            int n_tiles = (layers[l].ahc_down_inj.N + 15) >> 4;
            k_s8tc_packed_16r_sk4x8_part<GGML_TYPE_Q8_0, 1, true><<<dim3(n_tiles, 4, 1), 256, 0, stream>>>(layers[l].ahc_down_inj.ptr, d_q8_8192, d_hc_part4, layers[l].ahc_down_inj.N, layers[l].ahc_down_inj.K, 1);
            k_s8tc_packed_16r_sk4x8_part<GGML_TYPE_Q8_0, 1, true><<<dim3(n_tiles, 4, 1), 256, 0, stream>>>(layers[l].mhc_down_inj.ptr, d_q8_8192, d_hc_part4, layers[l].mhc_down_inj.N, layers[l].mhc_down_inj.K, 1);
        } }, 5);
        bench("80x hc_down_inj T=8",   [&]() { for (int l=0;l<40;++l) {
            int n_tiles = (layers[l].ahc_down_inj.N + 15) >> 4;
            k_s8tc_packed_16r_sk4x8_part<GGML_TYPE_Q8_0, 1, false><<<dim3(n_tiles, 4, 1), 256, 0, stream>>>(layers[l].ahc_down_inj.ptr, d_q8_8192, d_hc_part4, layers[l].ahc_down_inj.N, layers[l].ahc_down_inj.K, 8);
            k_s8tc_packed_16r_sk4x8_part<GGML_TYPE_Q8_0, 1, false><<<dim3(n_tiles, 4, 1), 256, 0, stream>>>(layers[l].mhc_down_inj.ptr, d_q8_8192, d_hc_part4, layers[l].mhc_down_inj.N, layers[l].mhc_down_inj.K, 8);
        } }, 5);
        bench("80x hc_up T=1",         [&]() { for (int l=0;l<40;++l) { matmul_iq(layers[l].ahc_up, d_hc_down, d_q8_256, d_hc_up, 1, false, false, true); matmul_iq(layers[l].mhc_up, d_hc_down, d_q8_256, d_hc_up, 1, false, false, true); } }, 5);
        bench("80x hc_up T=8",         [&]() { for (int l=0;l<40;++l) { matmul_iq(layers[l].ahc_up, d_hc_down, d_q8_256, d_hc_up, 8, false, false, true); matmul_iq(layers[l].mhc_up, d_hc_down, d_q8_256, d_hc_up, 8, false, false, true); } }, 5);
        bench("40x router F32 T=1",    [&]() { for (int l=0;l<40;++l) matmul_iq(layers[l].moe_router, d_mixed, d_q8_2048, d_router_logits, 1, true, false, true); }, 5);
        bench("40x router F32 T=8",    [&]() { for (int l=0;l<40;++l) matmul_iq(layers[l].moe_router, d_mixed, d_q8_2048, d_router_logits, 8, true, false, true); }, 5);
        bench("40x sh_gu+sh_d T=1",    [&]() { for (int l=0;l<40;++l) {
            int dg = 2 * ((layers[l].moe_sh_g.N + 15) >> 4);
            k_s8tc_packed_dual_16r_sk4<GGML_TYPE_Q8_0, 1, true><<<dim3(dg, 1), 128, 0, stream>>>(layers[l].moe_sh_g.ptr, layers[l].moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, layers[l].moe_sh_g.N, layers[l].moe_sh_g.K, 1);
            matmul_iq(layers[l].moe_sh_d, d_sh_act, d_q8_512, d_sh_out, 1, false, false, true);
        } }, 5);
        bench("40x sh_gu+sh_d T=8",    [&]() { for (int l=0;l<40;++l) {
            int dg = 2 * ((layers[l].moe_sh_g.N + 15) >> 4);
            k_s8tc_packed_dual_16r_sk4<GGML_TYPE_Q8_0, 1, false><<<dim3(dg, 1), 128, 0, stream>>>(layers[l].moe_sh_g.ptr, layers[l].moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, layers[l].moe_sh_g.N, layers[l].moe_sh_g.K, 8);
            matmul_iq(layers[l].moe_sh_d, d_sh_act, d_q8_512, d_sh_out, 8, false, false, true);
        } }, 5);
        bench("10x QSA dense T=1",     [&]() { for (int q=0;q<10;++q) {
            const auto& ql = layers[q*4+3];
            matmul_iq(ql.attn_q, d_mixed, d_q8_2048, d_q_raw, 1, false, false, true);
            matmul_iq(ql.attn_k, d_mixed, d_q8_2048, d_k_raw, 1, false, false, true);
            matmul_iq(ql.attn_v, d_mixed, d_q8_2048, d_v_raw, 1, false, false, true);
            matmul_iq(ql.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, 1, false, false, true);
            matmul_iq(ql.attn_o, d_attn_out, d_q8_4096, d_block_out, 1, false, false, true);
        } }, 5);
        bench("10x QSA dense T=8",     [&]() { for (int q=0;q<10;++q) {
            const auto& ql = layers[q*4+3];
            matmul_iq(ql.attn_q, d_mixed, d_q8_2048, d_q_raw, 8, false, false, true);
            matmul_iq(ql.attn_k, d_mixed, d_q8_2048, d_k_raw, 8, false, false, true);
            matmul_iq(ql.attn_v, d_mixed, d_q8_2048, d_v_raw, 8, false, false, true);
            matmul_iq(ql.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, 8, false, false, true);
            matmul_iq(ql.attn_o, d_attn_out, d_q8_4096, d_block_out, 8, false, false, true);
        } }, 5);
        bench("1x PLE (L1) T=1",       [&]() {
            k_ple_iq4_nl_lookup<<<dim3(1, 16), 128, 0, stream>>>(d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
            matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, 1, false, false, true);
            matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, 1, false, false, true);
        }, 10);
        bench("1x lm_head T=1",        [&]() { launch_output_hc_and_lmhead(d_normed, 1); }, 10);
        bench("1x lm_head T=8",        [&]() { launch_output_hc_and_lmhead(d_normed, 8); }, 10);
        bench("40x MoE T=1 (IQ4_XS)",  [&]() {
            for (int l=0;l<NUM_LAYERS;++l) {
                #define CALL_P_GU(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(layers[l].d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, layers[l].gu_row_bytes, layers[l].up_off)
                DISPATCH_GGML_TYPE(layers[l].gu_type, CALL_P_GU);
                #undef CALL_P_GU
#if defined(__HIP_PLATFORM_AMD__)
                #define CALL_P_DN(GT) k_moe_down_t1<GT><<<dim3(8, 32), 256, 0, stream>>>(layers[l].d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, layers[l].dn_row_bytes, layers[l].dn_off)
#else
                #define CALL_P_DN(GT) k_moe_down_t1<GT><<<dim3(8, 128), 256, 0, stream>>>(layers[l].d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, layers[l].dn_row_bytes, layers[l].dn_off)
#endif
                DISPATCH_GGML_TYPE(layers[l].dn_type, CALL_P_DN);
                #undef CALL_P_DN
            }
        }, 5);
        bench("40x MoE T=8 (IQ4_XS)",  [&]() {
            for (int l=0;l<NUM_LAYERS;++l) {
                k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(d_topk_ids, 8, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot, nullptr, nullptr, nullptr, nullptr);
                #define CALL_P8_GU(GT) k_moe_gu_silu_q8_grouped_v2<GT><<<dim3(64, 16), 256, 0, stream>>>(layers[l].d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, layers[l].gu_row_bytes, layers[l].up_off)
                DISPATCH_GGML_TYPE(layers[l].gu_type, CALL_P8_GU);
                #undef CALL_P8_GU
#if defined(__HIP_PLATFORM_AMD__)
                #define CALL_P8_DN(GT) k_moe_down_grouped<GT><<<dim3(64, 32), 256, 0, stream>>>(layers[l].d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, layers[l].dn_row_bytes, layers[l].dn_off)
#else
                #define CALL_P8_DN(GT) k_moe_down_grouped<GT><<<dim3(64, 128), 256, 0, stream>>>(layers[l].d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, layers[l].dn_row_bytes, layers[l].dn_off)
#endif
                DISPATCH_GGML_TYPE(layers[l].dn_type, CALL_P8_DN);
                #undef CALL_P8_DN
            }
        }, 5);
        bench("30x GDN recur T=1",     [&]() {
            for (int i=0;i<30;++i) k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(d_gdn_qkvz, d_gdn_ba_f32, lw0.gdn_neg_A, lw0.gdn_dt_bias, d_gdn_state[i], nullptr, nullptr, d_gdn_core, 1);
        }, 5);
        bench("30x GDN recur T=8",     [&]() {
            for (int i=0;i<30;++i) k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(d_gdn_qkvz, d_gdn_ba_f32, lw0.gdn_neg_A, lw0.gdn_dt_bias, d_gdn_state[i], nullptr, nullptr, d_gdn_core, 8);
        }, 5);
        // Long-context sparse breakdown (pos=6000, DF ctx_len=6000 -> 2048 sliding window!)
        int p6k = 6000;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p6k, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p6k, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (has_dflash) {
            bench("DFlash2 draft pos=6000",   [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 30);
            bench("DF+Verify sparse p=6000",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_sparse, stream)); }, 15);
            bench("T=8 verify sparse p=6000", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_sparse, stream)); }, 15);
            bench("10x QSA idx+topk T=8 6K",  [&]() {
                for (int qi=0;qi<NUM_QSA_LAYERS;++qi) {
                    k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi], d_qsa_scores, d_pos, 0, max_groups, 8);
                    k_qsa_topk_512grp_iq<<<8, 512, 0, stream>>>(d_qsa_scores, d_qsa_topk, d_pos, 0, max_groups);
                }
            }, 15);
            bench("10x QSA splitkv T=8 6K",   [&]() {
                for (int qi=0;qi<NUM_QSA_LAYERS;++qi) {
                    if (kv_mode == 0) k_qsa_splitkv_gqa8_iq<0><<<dim3(8, 2, 16), 256, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, d_qsa_topk, d_part_O, d_part_m, d_part_l, d_pos, 0, 16);
                    else              k_qsa_splitkv_gqa8_iq<1><<<dim3(8, 2, 16), 256, 0, stream>>>(d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], d_qsa_topk, d_part_O, d_part_m, d_part_l, d_pos, 0, 16);
                }
            }, 15);
            bench("5x DF attn ctx=2048",      [&]() {
                for (int l=0;l<DF_NUM_LAYERS;++l) {
#if defined(__HIP_PLATFORM_AMD__)
                    k_df_attn_gqa8_splitkv_q8<<<dim3(8, 2, 8), 256, 0, stream>>>(d_df_qkv, df_layers[l].q_norm, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], d_part_O, d_part_m, d_part_l, d_df_ctx_len, 0);
                    k_df_attn_gqa8_reduce_q8<<<dim3(8, 16), 128, 0, stream>>>(d_part_O, d_part_m, d_part_l, d_df_attn, d_df_q8_2048);
#else
                    k_df_attn_q8<<<dim3(8, 16), 128, 0, stream>>>(d_df_qkv, df_layers[l].q_norm, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], d_df_attn, d_df_ctx_len, 0);
#endif
                }
            }, 20);
        }
        if (pf_chunk >= 1024) {
            int BP = pf_chunk;
            CUDA_CHECK(cudaMemsetAsync(d_tok_ids, 0, (size_t)BP * sizeof(int64_t), stream));
            bench("PF B=2048 full body", [&]() { forward_target_body(BP, false, false, nullptr, 0, true); }, 3);
        }
        (void)lw3;
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm) {
        if (!has_dflash || n_tok <= 0) return;
        bool need_q8 = (n_tok <= 64);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, 10240 / 128), 128, 0, stream>>>(d_df_taps, d_df_q8_10240, 10240);
        matmul_iq(df_fc, d_df_taps, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false, false, false, false);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, stream>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false, false, false, false);
            k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, stream>>>(
                d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
        }
        if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm, int64_t* mirror_tok_ids = nullptr) {
#if defined(__HIP_PLATFORM_AMD__)
        k_df_embed_rmsnorm_iq<<<8, 256, 0, stream>>>(d_df_anchor, d_embed, df_layers[0].in_norm, d_df_x, d_df_xn);
#else
        k_df_embed_block_iq<<<dim3(8, 8), 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
        k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);
#endif

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
#if defined(__HIP_PLATFORM_AMD__)
            if (d_fuse_cnt != nullptr) {
                k_df_bf16_cproj_grouped_conv_q8<<<32, 256, 0, stream>>>(
                    dl.aconv_proj, d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, d_fuse_cnt + 768);
            } else
#endif
            {
                GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
                matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);
            }

            matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
#if defined(__HIP_PLATFORM_AMD__)
            k_df_attn_gqa8_splitkv_q8<<<dim3(8, 2, 8), 256, 0, stream>>>(
                d_df_qkv, dl.q_norm, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l],
                d_part_O, d_part_m, d_part_l, ctx_len_ptr, ctx_len_imm);
            k_df_attn_gqa8_reduce_q8<<<dim3(8, 16), 128, 0, stream>>>(
                d_part_O, d_part_m, d_part_l, d_df_attn, d_df_q8_2048);
#else
            k_df_attn_q8<<<dim3(8, 16), 128, 0, stream>>>(
                d_df_qkv, dl.q_norm, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_df_attn, ctx_len_ptr, ctx_len_imm);
            k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
#endif
            matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

#if defined(__HIP_PLATFORM_AMD__)
            k_df_conv1_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_x, dl.post_norm, d_df_xn, nullptr);
            if (d_fuse_cnt != nullptr) {
                k_df_bf16_cproj_grouped_conv_q8<<<32, 256, 0, stream>>>(
                    dl.mconv_proj, d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, d_fuse_cnt + 784);
            } else {
                GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
                matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
                k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
            }
#else
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);
            GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
#endif
#if defined(__HIP_PLATFORM_AMD__)
            if (dl.gu.is_s8tc && dl.gu.N == 12288 && dl.gu.K == 2048 && d_fuse_cnt != nullptr) {
                #define CALL_DF_GUF(GT) k_df_s8tc_gu_swiglu_6144_q8<GT><<<dim3(768, 1), 128, 0, stream>>>(dl.gu.ptr, d_df_q8_2048, d_df_gu, d_df_q8_6144, d_fuse_cnt + 512)
                DISPATCH_S8TC_TYPE(dl.gu.gtype, CALL_DF_GUF);
                #undef CALL_DF_GUF
            } else {
                matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
                k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
            }
#else
            matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
            k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
#endif
            matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
#if defined(__HIP_PLATFORM_AMD__)
            k_df_conv1_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
#else
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
#endif
        }

        // Wave 4 / Phase 6: Coalesced 4-warp Split-K INT8-TC DFlash2 Top-16 LM-Head + Dynamic 512-Token Prompt/History Supplement!
        if (d_df_lm_q4 != nullptr) {
            k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(
                d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit,
                reinterpret_cast<const uint8_t*>(d_df_lm_supp_q4), d_df_supp_ids, d_df_n_supp_tiles);
        } else if (w_lm_head.is_s8tc) {
            #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
            #undef CALL_DFLM_P
        } else {
            switch (w_lm_head.gtype) {
                case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<7, 128, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);

        GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
        k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
            d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block, mirror_tok_ids);
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { (void)cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_df_draft);
        clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
        for (int i = 0; i < 8; ++i) clr(graph_commit[i]);

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        int64_t dummy[128];
        for (int i = 0; i < 128; ++i) dummy[i] = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        forward_target_body(1, false, false, d_pos, 0, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        reset_state();

        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
        if (has_dflash) {
            graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
            graph_df_verify_dense = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0, d_tok_ids);
                forward_target_body(8, true, false, d_pos, 0, true);
            });
            graph_df_verify_sparse = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0, d_tok_ids);
                forward_target_body(8, true, true, d_pos, 0, true);
            });
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0); });
        }
        graphs_captured = true;
        printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, commit[1..8]%s, df_vocab=%d)!\n",
               max_verify_T, pf_chunk, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit);
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid!)
    // ========================================================================
    int64_t prefill(const std::vector<int64_t>& ids) {
        int N = (int)ids.size();
        int start_p = 0;
        last_prefix_hit_len = 0;

        if (enable_prefix_cache && N >= 64) {
            int best_idx = -1, best_pos = 0;
            for (int s = 0; s < 2; ++s) {
                const auto& sn = prefix_snaps[s];
                if (!sn.valid || sn.pos < 64 || sn.pos >= N) continue;
                if (sn.pos > (int)kv_valid_ids.size()) continue;
                if (sn.pos <= best_pos) continue;
                if (std::memcmp(sn.ids.data(), ids.data(), (size_t)sn.pos * sizeof(int64_t)) == 0 &&
                    std::memcmp(kv_valid_ids.data(), ids.data(), (size_t)sn.pos * sizeof(int64_t)) == 0) {
                    best_idx = s;
                    best_pos = sn.pos;
                }
            }
            if (best_idx >= 0) {
                restore_prefix_snap(prefix_snaps[best_idx]);
                start_p = best_pos;
                last_prefix_hit_len = best_pos;
                kv_valid_ids.resize(start_p);
            }
        }
        if (start_p == 0) {
            reset_state();
        }
        if (has_dflash) {
            seed_df_prompt_supplement(ids);
        }

        // Identify 4-token-aligned chat-turn snapshot targets:
        //   t0 = end of first <|im_end|> (pins JAC's ~5K system prompt + tools across turns & new chats)
        //   t1 = end of last <|im_end|> (pins all prior multi-turn history up to the latest user turn)
        int t0 = -1, t1 = -1;
        if (enable_prefix_cache && N >= 128) {
            constexpr int64_t IM_END_ID = 248046;
            int first_end = -1, last_end = -1;
            for (int i = 0; i < N; ++i) {
                if (ids[i] == IM_END_ID) {
                    if (first_end < 0 && i >= 256) first_end = i;
                    last_end = i;
                }
            }
            if (first_end >= 256) {
                int cand0 = (first_end + 1) & ~3;
                if (cand0 >= 256 && cand0 < N) t0 = cand0;
            }
            if (last_end >= 64) {
                int cand1 = (last_end + 1) & ~3;
                if (cand1 >= 64 && cand1 < N && cand1 != t0) t1 = cand1;
            }
            if (t1 < 0 && N >= 256) {
                int cand1 = (N - 1) & ~3;
                if (cand1 >= 256 && cand1 < N && cand1 != t0) t1 = cand1;
            }
        }
        int df_win_start = std::max(start_p, N - DF_SLIDING_WIN);
        bool need_s0 = (t0 > start_p && (!has_dflash || t0 >= df_win_start) &&
                        !(prefix_snaps[0].valid && prefix_snaps[0].pos == t0 &&
                          std::memcmp(prefix_snaps[0].ids.data(), ids.data(), (size_t)t0 * sizeof(int64_t)) == 0));
        bool need_s1 = (t1 > start_p && (!has_dflash || t1 >= df_win_start) &&
                        !(prefix_snaps[1].valid && prefix_snaps[1].pos == t1 &&
                          std::memcmp(prefix_snaps[1].ids.data(), ids.data(), (size_t)t1 * sizeof(int64_t)) == 0));

        for (int p = start_p; p < N; ) {
            int B = std::min(pf_chunk, N - p);
            if (need_s0 && p < t0 && p + B > t0) B = t0 - p;
            if (need_s1 && p < t1 && p + B > t1) B = t1 - p;
            bool is_last = (p + B == N);
            bool sparse  = (p + B > 2051);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            forward_target_body(B, false, sparse, nullptr, p, is_last);
            if (has_dflash && p + B > df_win_start) {
                int skip = std::max(0, df_win_start - p);
                if (skip == 0) {
                    dflash2_commit_ctx(B, nullptr, p);
                } else {
                    int rem = B - skip;
                    CUDA_CHECK(cudaMemcpyAsync(d_df_taps, d_df_taps + (size_t)skip * 10240,
                        (size_t)rem * 10240 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
                    dflash2_commit_ctx(rem, nullptr, p + skip);
                }
            }
            kv_valid_ids.insert(kv_valid_ids.end(), ids.begin() + p, ids.begin() + p + B);
            cur_pos = p + B;
            p += B;
            if (need_s0 && cur_pos == t0) { save_prefix_snap(prefix_snaps[0], ids, cur_pos); need_s0 = false; }
            if (need_s1 && cur_pos == t1) { save_prefix_snap(prefix_snaps[1], ids, cur_pos); need_s1 = false; }
        }
        int64_t next_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return next_tok;
    }

    // Full-Duplex step_batch: feeds ple_ids[N] (for Layer-1 20B PLE lookup) + fused_embeds[N, 2048]
    // and returns last slot's argmax token + post-output-HC 2048-dim hidden vector (result_norm).
    void duplex_step_batch(
        const std::vector<int64_t>& ple_ids,
        const float* embeds_f32,
        int32_t& out_tok,
        std::vector<float>& out_hidden
    ) {
        int N = (int)ple_ids.size();
        out_hidden.assign(HIDDEN_SIZE, 0.0f);
        out_tok = 0;
        if (N <= 0) return;
        if (cur_pos + N >= max_seq) {
            reset_state();
        }
        if (!d_ext_embed) {
            CUDA_CHECK(cudaMalloc(&d_ext_embed, (size_t)pf_chunk * HIDDEN_SIZE * sizeof(float)));
        }
        use_ext_embed = true;
        for (int p = 0; p < N; ) {
            int B = std::min(pf_chunk, N - p);
            bool is_last = (p + B == N);
            bool sparse  = (cur_pos + B > 2051);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ple_ids.data() + p, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_ext_embed, embeds_f32 + (size_t)p * HIDDEN_SIZE, (size_t)B * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice, stream));
            forward_target_body(B, false, sparse, nullptr, cur_pos, is_last);
            cur_pos += B;
            p += B;
        }
        use_ext_embed = false;
        int64_t next_tok = 0;
        std::vector<uint16_t> h_bf16(HIDDEN_SIZE);
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_bf16.data(), d_mixed, (size_t)HIDDEN_SIZE * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        out_tok = (int32_t)next_tok;
        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            uint32_t u = ((uint32_t)h_bf16[i]) << 16;
            float fv;
            std::memcpy(&fv, &u, sizeof(float));
            out_hidden[i] = fv;
        }
    }

    void dump_taps_for_seq(const std::vector<int64_t>& full_ids, int prompt_len, FILE* out_f) {
        if (!has_dflash || !out_f || full_ids.empty()) return;
        reset_state();
        int N = (int)full_ids.size();
        int32_t hdr[2] = { prompt_len, N };
        fwrite(hdr, sizeof(int32_t), 2, out_f);
        std::vector<int32_t> ids32(N);
        for (int i = 0; i < N; ++i) ids32[i] = (int32_t)full_ids[i];
        fwrite(ids32.data(), sizeof(int32_t), N, out_f);
        std::vector<uint16_t> h_taps(64ULL * 10240);
        for (int p = 0; p < N; p += 64) {
            int B = std::min(64, N - p);
            bool sparse = (p + B > 2051);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, full_ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            forward_target_body(B, false, sparse, nullptr, p, false);
            size_t n_u16 = (size_t)B * 10240;
            CUDA_CHECK(cudaMemcpyAsync(h_taps.data(), d_df_taps, n_u16 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fwrite(h_taps.data(), sizeof(uint16_t), n_u16, out_f);
            cur_pos = p + B;
        }
        fflush(out_f);
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false
    ) {
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
        if (is_stop(tok) || max_new <= 1) { dec_sec = 1e-9; return out; }

        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            cudaGraphExec_t g = (cur_pos + 1 > 2051) ? graph_t1_sparse : graph_t1_dense;
            CUDA_CHECK(cudaGraphLaunch(g, stream));
            CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cur_pos += 1;
            out.push_back(tok);
            if (stream_tokens) { printf("T %lld\n", (long long)tok); fflush(stdout); }
            if (is_stop(tok)) break;
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit exactly n_acc (1..128) verified tokens (read-only verify -> exact FP32 GDN/PLE/QSA/DFlash2 commit for 100% 0-DIFF across T=1..128!)
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm) {
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3; // map 0..29 -> non-QSA layer index!
            k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                d_gdn_qkvz_save[gi], d_gdn_ba_save[gi], layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                d_gdn_state[gi], d_gdn_state[gi], nullptr, nullptr, n_acc);
        }
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, 30), 256, 0, stream>>>(d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc);
        k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc);
        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc);
        for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
            k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(d_idx_tail[qi], d_idx_raw_save[qi], 128, 0, pos_ptr, base_pos_imm, n_acc);
        }
        if (has_dflash) dflash2_commit_ctx(n_acc, pos_ptr, base_pos_imm);
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false
    ) {
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids);
        pf_sec = now_sec() - t0;

        std::vector<int64_t> hist = prompt_ids;
        std::vector<int64_t> out;
        out.reserve(max_new);
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (stream_tokens) { printf("T %lld\n", (long long)anchor); fflush(stdout); }
        if (is_stop(anchor) || max_new <= 1) { dec_sec = 1e-9; avg_accept = 1.0; return out; }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
        std::unordered_map<uint64_t, PosRing> ngram4_pos;
        auto hash4 = [](int64_t a, int64_t b, int64_t c, int64_t d) -> uint64_t {
            uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ULL;
            h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ULL;
            h ^= (uint64_t)c * 0x94D049BB133111EBULL;
            h ^= (uint64_t)d * 0x517CC1B727220A95ULL;
            return h;
        };
        auto insert4 = [&](int idx) {
            if (idx < 3) return;
            auto& ring = ngram4_pos[hash4(hist[idx-3], hist[idx-2], hist[idx-1], hist[idx])];
            ring.p[ring.n & 3] = idx;
            ring.n++;
        };
        if (use_prompt_lookup) {
            for (int i = 3; i < (int)hist.size() - 1; ++i) insert4(i);
        }

        double td0 = now_sec();
        int steps = 0, total_acc = 0;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int64_t draft_blk[128], verify_ids[128];

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
            int T = 8;
            bool got_lookup = false;
            if (use_prompt_lookup && hist.size() >= 4) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                auto it4 = ngram4_pos.find(hash4(hist[hs-4], hist[hs-3], hist[hs-2], hist[hs-1]));
                if (it4 != ngram4_pos.end()) {
                    const auto& ring = it4->second;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 4) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                if (avail >= 4) {
                    int rem_new = max_new - (int)out.size();
                    // High-confidence verbatim block match (>=12 consecutive tokens matching source file) -> smooth ramp!
                    if (best_ctx >= 12 && avail >= 32) pl_win = std::max(pl_win, std::min(16, max_verify_T));
                    int cap_win = std::min(pl_win, max_verify_T);
                    if      (cap_win >= 128 && avail >= 64 && rem_new >= 64 && cur_pos + 128 < max_seq) T = 128;
                    else if (cap_win >= 64  && avail >= 32 && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                    else if (cap_win >= 32  && avail >= 16 && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                    else if (cap_win >= 16  && avail >= 8  && rem_new >= 8  && cur_pos + 16  < max_seq) T = 16;
                    else T = 8;
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : hist[mpos + avail];
                    }
                    got_lookup = true;
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            bool sparse = (cur_pos + T > 2051);
            if (got_lookup) {
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                cudaGraphExec_t g = nullptr;
                if      (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                CUDA_CHECK(cudaGraphLaunch(g, stream));
            } else if (has_dflash) {
                T = 8;
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anchor, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(sparse ? graph_df_verify_sparse : graph_df_verify_dense, stream));
                CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            } else {
                break;
            }
            CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            int n_acc = 1;
            for (int k = 0; k < T - 1; ++k) {
                if (verify_ids[k] == draft_blk[k + 1]) n_acc++;
                else break;
            }
            if (got_lookup) {
                if (n_acc == T)          pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T)  pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 8;
            }
            if (n_acc <= 8) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else {
                commit_verify_state_body(n_acc, d_pos, 0);
            }
            if (has_dflash && !got_lookup) {
                update_df_rolling_supplement(verify_ids, n_acc);
            }
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;

            bool stopped = false;
            size_t prev_sz = out.size();
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = verify_ids[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup && hist.size() >= 5) insert4((int)hist.size() - 2);
                if (is_stop(tok)) { stopped = true; break; }
            }
            if (stream_tokens && out.size() > prev_sz) {
                printf("T ");
                for (size_t k = prev_sz; k < out.size(); ++k)
                    printf("%s%lld", (k > prev_sz) ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
            }
            if (stopped) break;
            anchor = verify_ids[n_acc - 1];
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        return out;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) + optional fused Q8_1 quantizer for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf, // [B, 256]
    block_q8_1* __restrict__ out_q8     // [B, 8] (optional, for quantized Q8_0 output_hc.up!)
) {
    int b = blockIdx.x, tid = threadIdx.x;
    __nv_bfloat16 vb = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
    out_bf[(size_t)b * 256 + tid] = vb;
    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        int lane = tid & 31, blk = tid >> 5;
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
        block_q8_1* dst = out_q8 + (size_t)b * 8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    const block_q8_1* out_down_q8 = nullptr;
    if (w_out_hc_down.is_s8tc) {
        k_quantize_bf16_to_q8_1<<<dim3(lm_B, HC_DIM / 128), 128, 0, stream>>>(norm_src, d_q8_8192, HC_DIM);
        out_down_q8 = d_q8_8192;
    }
    matmul_iq(w_out_hc_down, norm_src, out_down_q8, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, w_out_hc_up.is_s8tc ? d_q8_256 : nullptr);
    matmul_iq(w_out_hc_up, d_hc_down, w_out_hc_up.is_s8tc ? d_q8_256 : nullptr, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int lm_parts = 480; // 5x96 CUs on RX 7900 XTX (zero tail wave!)
#else
    constexpr int lm_parts = 492;
#endif
    if (w_lm_head.is_s8tc) {
        auto launch_lm_p = [&](auto bt_tag, auto t1_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            constexpr bool IS_T1 = decltype(t1_tag)::value;
            int gy = (lm_B + BT * 8 - 1) / (BT * 8);
            #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT, IS_T1><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
            #undef CALL_LMP
        };
        if      (lm_B == 1)  launch_lm_p(std::integral_constant<int, 1>{}, std::true_type{});
        else if (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{}, std::false_type{});
        else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{}, std::false_type{});
        else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{}, std::false_type{});
        else                 launch_lm_p(std::integral_constant<int, 8>{}, std::false_type{});
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

int main(int argc, char** argv) {
    std::string model_path   = "/root/models/qwen4_iq.q4iq";
    std::string ple_path     = "/root/models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string dump_taps    = "";
    std::string mode         = "both";
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    int max_seq = 65536, max_new = 128, kv_mode = -1, vram_res = 384, force_vram = 0, df_vocab = 96000;
    float cvec_scale = 1.0f;
    bool profile_step = false;
    bool no_wy = false;
    bool no_prefix_cache = false;
    bool df_q4_mlp = true;
    bool serve_stdin = false;
    bool duplex_bridge = false;
    int  duplex_pad_id = 248044;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--model")           model_path   = next();
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--df-q4-mlp")       df_q4_mlp    = true;
        else if (a == "--no-df-q4-mlp")    df_q4_mlp    = false;
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--dump-taps")       dump_taps    = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--no-prefix-cache") no_prefix_cache = true;
        else if (a == "--serve-stdin")     serve_stdin  = true;
        else if (a == "--duplex-bridge")   duplex_bridge = true;
        else if (a == "--pad-id")          duplex_pad_id = std::stoi(next());
        else if (a == "--ctx")             max_seq      = std::stoi(next());
        else if (a == "--ngl")             { (void)next(); }
        else if (a == "--threads")         { (void)next(); }
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }

    int duplex_bin_fd = -1;
    if (duplex_bridge) {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
        _setmode(_fileno(stdout), _O_BINARY);
        duplex_bin_fd = _dup(_fileno(stdout));
        if (duplex_bin_fd >= 0) _setmode(duplex_bin_fd, _O_BINARY);
        int devnull = _open("NUL", _O_WRONLY);
        if (devnull >= 0) { _dup2(devnull, _fileno(stdout)); _close(devnull); }
#else
        duplex_bin_fd = dup(STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDOUT_FILENO); close(devnull); }
#endif
    }

    Qwen4IQEngine eng;
    eng.df_vocab_limit = df_vocab;
    eng.df_q4_mlp = df_q4_mlp;
    eng.disable_wy = no_wy;
    eng.enable_prefix_cache = !no_prefix_cache;
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency();

    if (duplex_bridge) {
#ifdef _WIN32
        FILE* bin_out = (duplex_bin_fd >= 0) ? _fdopen(duplex_bin_fd, "wb") : stdout;
#else
        FILE* bin_out = (duplex_bin_fd >= 0) ? fdopen(duplex_bin_fd, "wb") : stdout;
#endif
        eng.reset_state();
        fprintf(stderr, "READY %d %d %d\n", HIDDEN_SIZE, VOCAB_SIZE, duplex_pad_id);
        fflush(stderr);
        std::vector<int32_t> ids32;
        std::vector<int64_t> ids64;
        std::vector<float> embeds;
        std::vector<float> last_h(HIDDEN_SIZE, 0.0f);
        uint32_t op = 0;
        while (fread(&op, sizeof(uint32_t), 1, stdin) == 1) {
            if (op == 0) break;
            if (op == 2) {
                eng.reset_state();
                uint32_t ack = 1;
                fwrite(&ack, sizeof(uint32_t), 1, bin_out);
                fflush(bin_out);
                continue;
            }
            if (op == 1) {
                uint32_t n_slots = 0;
                if (fread(&n_slots, sizeof(uint32_t), 1, stdin) != 1) break;
                ids32.resize(n_slots);
                ids64.resize(n_slots);
                embeds.resize((size_t)n_slots * HIDDEN_SIZE);
                if (n_slots > 0) {
                    if (fread(ids32.data(), sizeof(int32_t), n_slots, stdin) != n_slots) break;
                    if (fread(embeds.data(), sizeof(float), (size_t)n_slots * HIDDEN_SIZE, stdin) != (size_t)n_slots * HIDDEN_SIZE) break;
                    for (uint32_t k = 0; k < n_slots; ++k) ids64[k] = (int64_t)ids32[k];
                }
                int32_t tok_id = 0;
                eng.duplex_step_batch(ids64, embeds.data(), tok_id, last_h);
                float top_logit = 0.0f, pad_logit = 0.0f;
                fwrite(&tok_id, sizeof(int32_t), 1, bin_out);
                fwrite(&top_logit, sizeof(float), 1, bin_out);
                fwrite(&pad_logit, sizeof(float), 1, bin_out);
                fwrite(last_h.data(), sizeof(float), HIDDEN_SIZE, bin_out);
                fflush(bin_out);
                continue;
            }
            if (op == 3) {
                // Gear-2 Unthrottled Text/Tool Generation on the exact same resident weights!
                // Saves full voice KV/GDN/PLE state, runs generate_nospec, restores voice state bit-exact.
                uint32_t n_prompt = 0, max_new = 256, n_stops = 0;
                if (fread(&n_prompt, sizeof(uint32_t), 1, stdin) != 1) break;
                if (fread(&max_new, sizeof(uint32_t), 1, stdin) != 1) break;
                if (fread(&n_stops, sizeof(uint32_t), 1, stdin) != 1) break;
                std::vector<int32_t> stops32(n_stops), p32(n_prompt);
                if (n_stops > 0 && fread(stops32.data(), sizeof(int32_t), n_stops, stdin) != n_stops) break;
                if (n_prompt > 0 && fread(p32.data(), sizeof(int32_t), n_prompt, stdin) != n_prompt) break;
                std::vector<int64_t> stops64(n_stops), p64(n_prompt);
                for (uint32_t k = 0; k < n_stops; ++k) stops64[k] = (int64_t)stops32[k];
                for (uint32_t k = 0; k < n_prompt; ++k) p64[k] = (int64_t)p32[k];

                Qwen4IQEngine::FullDuplexSnap snap;
                eng.save_full_duplex_state(snap);
                bool prev_pc = eng.enable_prefix_cache;
                eng.enable_prefix_cache = false;
                eng.use_ext_embed = false;
                double pf_s = 0.0, dec_s = 0.0, avg_acc = 1.0;
                int avail = std::max(1, eng.max_seq - (int)p64.size() - 16);
                int clamped_new = std::min((int)max_new, avail);
                std::vector<int64_t> out64;
                if (!p64.empty()) {
                    if (eng.has_dflash) {
                        out64 = eng.generate_spec(p64, clamped_new, stops64, true, pf_s, dec_s, avg_acc, false);
                    } else {
                        out64 = eng.generate_nospec(p64, clamped_new, stops64, pf_s, dec_s, false);
                    }
                }
                eng.enable_prefix_cache = prev_pc;
                eng.restore_full_duplex_state(snap);

                uint32_t n_out = (uint32_t)out64.size();
                std::vector<int32_t> out32(n_out);
                for (uint32_t k = 0; k < n_out; ++k) out32[k] = (int32_t)out64[k];
                fwrite(&n_out, sizeof(uint32_t), 1, bin_out);
                if (n_out > 0) fwrite(out32.data(), sizeof(int32_t), n_out, bin_out);
                fflush(bin_out);
                continue;
            }
        }
        return 0;
    }

    auto stop_ids = parse_i64_csv(stop_str);

    if (serve_stdin) {
        std::vector<int64_t> w_ids = {9707, 1879};
        double wp = 0.0, wd = 0.0, wa = 1.0;
        eng.generate_nospec(w_ids, 4, stop_ids, wp, wd, false);
        if (eng.has_dflash) eng.generate_spec(w_ids, 8, stop_ids, true, wp, wd, wa, false);
        printf("READY\n");
        fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") break;
            std::istringstream iss(line);
            std::string cmd, req_mode, req_stops_str, req_ids_str;
            int req_max_new = 512;
            if (!(iss >> cmd >> req_mode >> req_max_new >> req_stops_str >> req_ids_str) || cmd != "GEN") {
                printf("ERR bad_request\n");
                fflush(stdout);
                continue;
            }
            auto req_prompt = parse_i64_csv(req_ids_str);
            if (req_prompt.empty()) {
                printf("ERR empty_prompt\n");
                fflush(stdout);
                continue;
            }
            int avail = eng.max_seq - (int)req_prompt.size() - 16;
            if (avail < 1) {
                printf("ERR prompt_too_long %zu %d\n", req_prompt.size(), eng.max_seq);
                fflush(stdout);
                continue;
            }
            if (req_max_new < 1) req_max_new = 1;
            if (req_max_new > avail) req_max_new = avail;
            auto req_stops = (req_stops_str == "-") ? stop_ids : parse_i64_csv(req_stops_str);
            double pf_s = 1e-9, dec_s = 1e-9, avg_acc = 1.0;
            std::vector<int64_t> out;
            if (req_mode == "nospec" || !eng.has_dflash) {
                out = eng.generate_nospec(req_prompt, req_max_new, req_stops, pf_s, dec_s, true);
            } else {
                bool use_pl = (req_mode == "hybrid");
                out = eng.generate_spec(req_prompt, req_max_new, req_stops, use_pl, pf_s, dec_s, avg_acc, true);
            }
            double pf_tps = (pf_s > 0.0) ? ((double)req_prompt.size() / pf_s) : 0.0;
            double dec_tps = (out.size() > 1 && dec_s > 0.0) ? ((double)(out.size() - 1) / dec_s) : 0.0;
            printf("DONE %zu %.1f %.1f %.3f\n", out.size(), pf_tps, dec_tps, avg_acc);
            fflush(stdout);
        }
        return 0;
    }

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }

    FILE* taps_f = nullptr;
    if (!dump_taps.empty()) {
        taps_f = fopen(dump_taps.c_str(), "wb");
        if (!taps_f) { fprintf(stderr, "Cannot open dump-taps %s\n", dump_taps.c_str()); return 1; }
        uint32_t magic = 0x54503451u; // "Q4PT"
        uint32_t nseq = (uint32_t)prompts.size();
        fwrite(&magic, 4, 1, taps_f);
        fwrite(&nseq, 4, 1, taps_f);
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if ((mode == "both" || mode == "hybrid-both") && !ns_out.empty() && !df_out.empty()) {
            size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, n, (match == n && ns_out.size() == df_out.size()) ? "0-DIFF PASS" : "DIFF");
        }
        if (taps_f) {
            const auto& gen = !df_out.empty() ? df_out : ns_out;
            std::vector<int64_t> full = pr;
            full.insert(full.end(), gen.begin(), gen.end());
            eng.dump_taps_for_seq(full, (int)pr.size(), taps_f);
        }
        fflush(stdout);
    }
    if (taps_f) fclose(taps_f);
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return 0;
}
