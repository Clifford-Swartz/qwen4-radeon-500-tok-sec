#pragma once
#include <cstdint>
#include <cstddef>

namespace q4 {

// Exact Qwen4-35B-A3B architectural constants
constexpr int NUM_LAYERS            = 40;
constexpr int HIDDEN_SIZE           = 2048;
constexpr int HC_COUNT              = 4;
constexpr int HC_DIM                = HC_COUNT * HIDDEN_SIZE; // 8192
constexpr int HC_LOWRANK            = 256;
constexpr int VOCAB_SIZE            = 248320;

// MoE constants
constexpr int NUM_EXPERTS           = 256;
constexpr int TOP_K                 = 8;
constexpr int MOE_INTER             = 512;
constexpr int SHARED_INTER          = 512;

// Gated DeltaNet (30 linear_attention layers: layer_idx % 4 != 3)
constexpr int GDN_NUM_K_HEADS       = 16;
constexpr int GDN_NUM_V_HEADS       = 32;
constexpr int GDN_HEAD_DIM          = 128;
constexpr int GDN_KEY_DIM           = GDN_NUM_K_HEADS * GDN_HEAD_DIM;   // 2048
constexpr int GDN_VAL_DIM           = GDN_NUM_V_HEADS * GDN_HEAD_DIM;   // 4096
constexpr int GDN_CONV_DIM          = GDN_KEY_DIM * 2 + GDN_VAL_DIM;    // 8192
constexpr int GDN_CONV_K            = 4;

// QSA Full Attention (10 full_attention layers: layer_idx % 4 == 3)
constexpr int ATTN_NUM_Q_HEADS      = 16;
constexpr int ATTN_NUM_KV_HEADS     = 2;
constexpr int ATTN_HEAD_DIM         = 256;
constexpr int ATTN_ROPE_DIM         = 64;  // partial_rotary_factor = 0.25
constexpr int ATTN_Q_DIM            = ATTN_NUM_Q_HEADS * ATTN_HEAD_DIM;  // 4096
constexpr int ATTN_KV_DIM           = ATTN_NUM_KV_HEADS * ATTN_HEAD_DIM; // 512
constexpr int QSA_INDEX_N_HEADS     = 4;
constexpr int QSA_INDEX_KV_HEADS    = 1;
constexpr int QSA_INDEX_HEAD_DIM    = 128;
constexpr int QSA_TOKEN_BUDGET      = 2048;
constexpr int QSA_COMPRESS_RATIO    = 4;
constexpr float ROPE_THETA          = 10000000.0f;
constexpr float RMS_NORM_EPS        = 1e-6f;

// PLE (Per-Layer N-gram Embedding at layer_idx = 1)
constexpr int PLE_LAYER_IDX         = 1;
constexpr int PLE_EMBED_DIM         = 2048;
constexpr int PLE_NGRAM_SIZE        = 3;
constexpr int PLE_HEADS_PER_NGRAM   = 8;
constexpr int PLE_NGRAM_HEADS       = (PLE_NGRAM_SIZE - 1) * PLE_HEADS_PER_NGRAM; // 16
constexpr int PLE_HEAD_DIM          = PLE_EMBED_DIM / PLE_NGRAM_HEADS;            // 128
constexpr int PLE_CONV_K            = 4;
constexpr int PLE_CONV_DILATION     = 3;
constexpr int PLE_CONV_STATE_LEN    = (PLE_CONV_K - 1) * PLE_CONV_DILATION;       // 9
constexpr int64_t PLE_EOS_TOKEN_ID  = 248044;

// DFlash2 drafter constants
constexpr int DFLASH_NUM_LAYERS     = 5;
constexpr int DFLASH_INTER          = 6144;
constexpr int DFLASH_NUM_Q_HEADS    = 16;
constexpr int DFLASH_NUM_KV_HEADS   = 2;
constexpr int DFLASH_HEAD_DIM       = 128;
constexpr int DFLASH_BLOCK_SIZE     = 8;
constexpr int DFLASH_MASK_TOKEN_ID  = 248077;
constexpr int DFLASH_SLIDING_WIN    = 2048;
constexpr int DFLASH_CONV_TAPS      = 2;
constexpr int DFLASH_CONV_GROUP     = 16;
constexpr int DFLASH_CONV_NUM_GRP   = HIDDEN_SIZE / DFLASH_CONV_GROUP;            // 128
constexpr int DFLASH_SEL_RANK       = 256;
constexpr int DFLASH_SEL_TOPK       = 16;
// DFlash2 target_layer_ids = [19, 23, 27, 31, 35] are HF-style AFTER-layer outputs,
// which correspond to BEFORE-layer attn_hyper_connection mixed inputs of layers [20, 24, 28, 32, 36]!
constexpr int DFLASH_TARGET_LAYERS[5] = {20, 24, 28, 32, 36};

// Quantization descriptors
constexpr int NVFP4_GROUP_SIZE      = 16;
constexpr int MXFP8_GROUP_SIZE      = 32;

inline bool is_full_attn_layer(int layer_idx) {
    return (layer_idx % 4) == 3;
}

// Flat binary manifest entry (64-byte aligned offsets in .q4b file)
struct TensorEntry {
    char     name[128];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t dtype;    // 0=BF16, 1=FP32, 2=F8_E4M3, 3=U8(NVFP4/UE8M0), 4=I64
    uint32_t ndim;
    int64_t  shape[4];
};

constexpr uint64_t Q4B_MAGIC   = 0x314234514A53434EULL; // "NCSCJ4B1"
constexpr uint32_t Q4B_VERSION = 1;

struct Q4BHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint64_t data_start_offset;
    uint64_t total_file_bytes;
};

} // namespace q4
