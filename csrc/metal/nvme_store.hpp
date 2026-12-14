#pragma once
// NVMe-streamed storage (POSIX pread + F_RDAHEAD=0 + F_NOCACHE + hot in-RAM LRU caches)
// for PLE n-gram table (10.73 GiB), embed_tokens (0.95 GiB), DFlash2 codebooks (0.24 GiB),
// and dynamic cold MoE experts on 16 GB Apple Silicon Macs.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <atomic>
#include <algorithm>
#include <functional>

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <dispatch/dispatch.h>

#include "../model_format_iq.hpp"

namespace q4metal {

static inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    _Float16 fh;
    std::memcpy(&fh, &h, 2);
    return (float)fh;
}

static inline void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = ::pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (got <= 0) {
            std::fprintf(stderr, "[NVMe] pread failed at off=%llu len=%zu\n",
                         (unsigned long long)(offset + done), nbytes - done);
            std::exit(1);
        }
        done += (size_t)got;
    }
}

static inline int open_nvme_nocache(const std::string& path, bool nocache = true) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[NVMe] Cannot open %s\n", path.c_str());
        std::exit(1);
    }
#ifdef F_RDAHEAD
    ::fcntl(fd, F_RDAHEAD, 0);
#endif
#ifdef F_NOCACHE
    if (nocache) ::fcntl(fd, F_NOCACHE, 1);
#endif
    return fd;
}

// Parse GGUF header to locate raw IQ4_NL PLE tensor offset (mirrors engine_iq.cu)
static inline uint64_t find_gguf_first_tensor_offset(const std::string& path, uint64_t& out_nbytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "Cannot open PLE GGUF %s\n", path.c_str()); std::exit(1); }
    auto rd_u32 = [&]() { uint32_t v = 0; if (std::fread(&v, 4, 1, f) != 1) std::exit(1); return v; };
    auto rd_u64 = [&]() { uint64_t v = 0; if (std::fread(&v, 8, 1, f) != 1) std::exit(1); return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); fseeko(f, (off_t)l, SEEK_CUR); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt == 0 || vt == 1 || vt == 7) fseeko(f, 1, SEEK_CUR);
        else if (vt == 2 || vt == 3)       fseeko(f, 2, SEEK_CUR);
        else if (vt == 4 || vt == 5 || vt == 6) fseeko(f, 4, SEEK_CUR);
        else if (vt == 10 || vt == 11 || vt == 12) fseeko(f, 8, SEEK_CUR);
        else if (vt == 8) skip_str();
        else if (vt == 9) {
            uint32_t et = rd_u32(); uint64_t n = rd_u64();
            for (uint64_t i = 0; i < n; ++i) skip_val(et);
        }
    };
    char magic[4];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "Not a valid GGUF: %s\n", path.c_str()); std::exit(1);
    }
    rd_u32();
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = rd_u64();
        std::string k(kl, '\0');
        if (std::fread(&k[0], 1, kl, f) != kl) std::exit(1);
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
    std::fclose(f);
    out_nbytes = (numel / q4iq::ggml_blck_size(tt)) * q4iq::ggml_type_size(tt);
    return data_start + toff;
}

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// 1. PLE IQ4_NL NVMe Store + Direct-Mapped Hot N-Gram Cache (or RAM mmap >=48GB)
//    Each row = 128 elems = 4 * block_iq4_nl (4 * 18 = 72 bytes).
// ============================================================================
struct PleNvmeStore {
    static constexpr size_t ROW_BYTES = 4 * 18; // 72 bytes

    struct CacheSlot {
        int64_t row_id = -1;
        uint8_t raw[ROW_BYTES];
    };

    int fd = -1;
    uint64_t data_off = 0;
    uint64_t total_bytes = 0;
    bool use_mmap = false;
    const uint8_t* mmap_base = nullptr;
    size_t mmap_len = 0;

    int64_t mult[3]{};
    int64_t offs[16]{};
    int64_t vsz[16]{};
    int64_t prev_toks[2] = {q4iq::PLE_EOS_ID, q4iq::PLE_EOS_ID};

    std::vector<CacheSlot> cache;
    size_t cache_mask = 0;

    std::atomic<uint64_t> stat_hits{0};
    std::atomic<uint64_t> stat_misses{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};

    void init(const std::string& gguf_path,
              const int64_t* m3, const int64_t* o16, const int64_t* v16,
              bool ram_resident, size_t cache_mb) {
        std::memcpy(mult, m3, sizeof(mult));
        std::memcpy(offs, o16, sizeof(offs));
        std::memcpy(vsz, v16, sizeof(vsz));
        data_off = find_gguf_first_tensor_offset(gguf_path, total_bytes);
        use_mmap = ram_resident;

        if (use_mmap) {
            fd = ::open(gguf_path.c_str(), O_RDONLY);
            if (fd < 0) { std::fprintf(stderr, "Cannot open PLE %s\n", gguf_path.c_str()); std::exit(1); }
            struct stat st{};
            ::fstat(fd, &st);
            mmap_len = (size_t)st.st_size;
            void* p = ::mmap(nullptr, mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) { std::fprintf(stderr, "PLE mmap failed\n"); std::exit(1); }
            ::madvise(p, mmap_len, MADV_WILLNEED);
            mmap_base = reinterpret_cast<const uint8_t*>(p) + data_off;
        } else {
            fd = open_nvme_nocache(gguf_path, true);
            size_t slots = 1;
            size_t target = (cache_mb << 20) / sizeof(CacheSlot);
            while ((slots << 1) <= target) slots <<= 1;
            if (slots < 1024) slots = 1024;
            cache.resize(slots);
            cache_mask = slots - 1;
        }
    }

    ~PleNvmeStore() {
        if (use_mmap && mmap_base) {
            ::munmap((void*)(mmap_base - data_off), mmap_len);
        }
        if (fd >= 0) ::close(fd);
    }

    void reset() {
        prev_toks[0] = q4iq::PLE_EOS_ID;
        prev_toks[1] = q4iq::PLE_EOS_ID;
    }

    void commit_tokens(const int64_t* tok_ids, int commit_n) {
        if (commit_n <= 0) return;
        if (commit_n >= 2) {
            prev_toks[0] = tok_ids[commit_n - 2];
            prev_toks[1] = tok_ids[commit_n - 1];
        } else {
            prev_toks[0] = prev_toks[1];
            prev_toks[1] = tok_ids[0];
        }
    }

    static inline void dequant_row_iq4nl_to_bf16(const uint8_t* raw72, uint16_t* dst128) {
        for (int blk = 0; blk < 4; ++blk) {
            const uint8_t* bp = raw72 + blk * 18;
            uint16_t d16;
            std::memcpy(&d16, bp, 2);
            float scale = fp16_to_f32(d16);
            const uint8_t* qs = bp + 2;
            uint16_t* out = dst128 + blk * 32;
            for (int j = 0; j < 16; ++j) {
                uint8_t b = qs[j];
                out[j]      = f32_to_bf16_rn(scale * (float)KVALUES_IQ4NL[b & 0xF]);
                out[j + 16] = f32_to_bf16_rn(scale * (float)KVALUES_IQ4NL[b >> 4]);
            }
        }
    }

    inline int64_t compute_row(const int64_t* tok_ids, int b, int h) const {
        int64_t t0 = tok_ids[b];
        int64_t t1 = (b >= 1) ? tok_ids[b - 1] : prev_toks[1];
        int64_t t2 = (b >= 2) ? tok_ids[b - 2] : ((b == 1) ? prev_toks[1] : prev_toks[0]);
        if (t1 == q4iq::PLE_EOS_ID) t2 = q4iq::PLE_EOS_ID;
        int64_t mixed = (t0 * mult[0]) ^ (t1 * mult[1]);
        if (h >= 8) mixed ^= (t2 * mult[2]);
        int64_t vs = vsz[h];
        int64_t rem = mixed % vs;
        if (rem < 0) rem += vs;
        return rem + offs[h];
    }

    // Lookup [B, 16] PLE rows and write dequantized BF16 into ple_emb_out [B, 2048]
    void lookup_batch(const int64_t* tok_ids, int B, uint16_t* ple_emb_out) {
        if (use_mmap) {
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < 16; ++h) {
                    int64_t row = compute_row(tok_ids, b, h);
                    dequant_row_iq4nl_to_bf16(mmap_base + (size_t)row * ROW_BYTES,
                                              ple_emb_out + (size_t)b * 2048 + h * 128);
                }
            }
            return;
        }

        const int total = B * 16;
        struct MissItem { int idx; int64_t row; size_t slot; };
        std::vector<MissItem> misses;
        misses.reserve(total);

        for (int idx = 0; idx < total; ++idx) {
            int b = idx >> 4;
            int h = idx & 15;
            int64_t row = compute_row(tok_ids, b, h);
            size_t slot = ((uint64_t)row * 0x9E3779B97F4A7C15ULL >> 24) & cache_mask;
            if (cache[slot].row_id == row) {
                stat_hits.fetch_add(1, std::memory_order_relaxed);
                dequant_row_iq4nl_to_bf16(cache[slot].raw, ple_emb_out + (size_t)b * 2048 + h * 128);
            } else {
                misses.push_back({idx, row, slot});
            }
        }

        if (!misses.empty()) {
            const size_t nm = misses.size();
            stat_misses.fetch_add(nm, std::memory_order_relaxed);
            stat_ssd_bytes.fetch_add(nm * ROW_BYTES, std::memory_order_relaxed);
            std::vector<uint8_t> tmp(nm * ROW_BYTES);

            if (nm >= 4) {
                uint8_t* tmp_ptr = tmp.data();
                const MissItem* miss_ptr = misses.data();
                int fd_cap = fd;
                uint64_t off_cap = data_off;
                dispatch_apply(nm, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
                    pread_exact(fd_cap, tmp_ptr + i * ROW_BYTES, ROW_BYTES,
                                off_cap + (uint64_t)miss_ptr[i].row * ROW_BYTES);
                    int b = miss_ptr[i].idx >> 4;
                    int h = miss_ptr[i].idx & 15;
                    dequant_row_iq4nl_to_bf16(tmp_ptr + i * ROW_BYTES,
                                              ple_emb_out + (size_t)b * 2048 + h * 128);
                });
            } else {
                for (size_t i = 0; i < nm; ++i) {
                    pread_exact(fd, tmp.data() + i * ROW_BYTES, ROW_BYTES,
                                data_off + (uint64_t)misses[i].row * ROW_BYTES);
                    int b = misses[i].idx >> 4;
                    int h = misses[i].idx & 15;
                    dequant_row_iq4nl_to_bf16(tmp.data() + i * ROW_BYTES,
                                              ple_emb_out + (size_t)b * 2048 + h * 128);
                }
            }
            for (size_t i = 0; i < nm; ++i) {
                cache[misses[i].slot].row_id = misses[i].row;
                std::memcpy(cache[misses[i].slot].raw, tmp.data() + i * ROW_BYTES, ROW_BYTES);
            }
        }
    }
};

// ============================================================================
// 2. Embed Tokens NVMe Store (0.95 GiB -> 16 MiB RAM cache + 4 KB pread!)
// ============================================================================
struct EmbedNvmeStore {
    static constexpr size_t ROW_BYTES = q4iq::HIDDEN_SIZE * 2; // 4096 bytes

    struct CacheSlot {
        int64_t tok_id = -1;
        uint16_t data[q4iq::HIDDEN_SIZE];
    };

    int fd = -1;
    uint64_t file_off = 0;
    bool ram_resident = false;
    std::vector<uint16_t> ram_table;
    std::vector<CacheSlot> cache;
    size_t cache_mask = 0;

    std::atomic<uint64_t> stat_ssd_bytes{0};

    void init(const std::string& model_path, uint64_t off, size_t nbytes, bool resident, size_t cache_slots = 4096) {
        file_off = off;
        ram_resident = resident;
        if (resident) {
            fd = ::open(model_path.c_str(), O_RDONLY);
            ram_table.resize(nbytes / 2);
            pread_exact(fd, ram_table.data(), nbytes, off);
            ::close(fd);
            fd = -1;
        } else {
            fd = open_nvme_nocache(model_path, true);
            size_t s = 1;
            while ((s << 1) <= cache_slots) s <<= 1;
            cache.resize(s);
            cache_mask = s - 1;
        }
    }

    ~EmbedNvmeStore() { if (fd >= 0) ::close(fd); }

    void lookup_batch(const int64_t* tok_ids, int B, uint16_t* dst_bf16) {
        if (ram_resident) {
            for (int b = 0; b < B; ++b) {
                std::memcpy(dst_bf16 + (size_t)b * q4iq::HIDDEN_SIZE,
                            ram_table.data() + (size_t)tok_ids[b] * q4iq::HIDDEN_SIZE, ROW_BYTES);
            }
            return;
        }
        for (int b = 0; b < B; ++b) {
            int64_t tok = tok_ids[b];
            size_t slot = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL >> 20) & cache_mask;
            if (cache[slot].tok_id != tok) {
                pread_exact(fd, cache[slot].data, ROW_BYTES, file_off + (uint64_t)tok * ROW_BYTES);
                cache[slot].tok_id = tok;
                stat_ssd_bytes.fetch_add(ROW_BYTES, std::memory_order_relaxed);
            }
            std::memcpy(dst_bf16 + (size_t)b * q4iq::HIDDEN_SIZE, cache[slot].data, ROW_BYTES);
        }
    }
};

// ============================================================================
// 3. DFlash2 Codebooks (pred_cb + succ_cb = 242 MiB -> 8 MiB cache on 16 GB!)
// ============================================================================
struct DFlashCodebookStore {
    static constexpr int RANK = q4iq::DF_SEL_RANK; // 256
    static constexpr size_t ROW_BYTES = RANK * 2;  // 512 bytes

    struct RowSlot {
        int64_t id = -1;
        uint16_t v[RANK];
    };

    int fd = -1;
    uint64_t pred_off = 0, succ_off = 0;
    bool ram_resident = false;
    std::vector<uint16_t> pred_ram, succ_ram;
    std::vector<RowSlot> pred_cache, succ_cache;
    size_t mask = 0;
    std::atomic<uint64_t> stat_ssd_bytes{0};

    void init(const std::string& df_path, uint64_t p_off, uint64_t s_off, size_t nbytes, bool resident) {
        pred_off = p_off;
        succ_off = s_off;
        ram_resident = resident;
        if (resident) {
            int f = ::open(df_path.c_str(), O_RDONLY);
            pred_ram.resize(nbytes / 2);
            succ_ram.resize(nbytes / 2);
            pread_exact(f, pred_ram.data(), nbytes, p_off);
            pread_exact(f, succ_ram.data(), nbytes, s_off);
            ::close(f);
        } else {
            fd = open_nvme_nocache(df_path, true);
            size_t slots = 8192; // 4 MiB each -> 8 MiB total
            pred_cache.resize(slots);
            succ_cache.resize(slots);
            mask = slots - 1;
        }
    }

    ~DFlashCodebookStore() { if (fd >= 0) ::close(fd); }

    const uint16_t* get_pred(int64_t tok) {
        if (ram_resident) return pred_ram.data() + (size_t)tok * RANK;
        size_t s = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL >> 20) & mask;
        if (pred_cache[s].id != tok) {
            pread_exact(fd, pred_cache[s].v, ROW_BYTES, pred_off + (uint64_t)tok * ROW_BYTES);
            pred_cache[s].id = tok;
            stat_ssd_bytes.fetch_add(ROW_BYTES, std::memory_order_relaxed);
        }
        return pred_cache[s].v;
    }

    const uint16_t* get_succ(int64_t tok) {
        if (ram_resident) return succ_ram.data() + (size_t)tok * RANK;
        size_t s = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL >> 20) & mask;
        if (succ_cache[s].id != tok) {
            pread_exact(fd, succ_cache[s].v, ROW_BYTES, succ_off + (uint64_t)tok * ROW_BYTES);
            succ_cache[s].id = tok;
            stat_ssd_bytes.fetch_add(ROW_BYTES, std::memory_order_relaxed);
        }
        return succ_cache[s].v;
    }

    // Exact greedy walk mirroring k_df_selector_greedy_iq (runs in <0.05 ms on CPU!)
    void run_selector_greedy(
        int64_t anchor_tok,
        const int64_t* cand_ids,   // [7, 16]
        const float* unary_logits, // [7, 16]
        const uint16_t* h_proj,    // [7, 256] BF16
        int64_t* out_block         // [8]
    ) {
        out_block[0] = anchor_tok;
        int64_t cur = anchor_tok;
        float ph[RANK];
        for (int s = 0; s < 7; ++s) {
            const uint16_t* pr = get_pred(cur);
            const uint16_t* hp = h_proj + (size_t)s * RANK;
            for (int d = 0; d < RANK; ++d) ph[d] = bf16_to_f32(pr[d]) * bf16_to_f32(hp[d]);

            int best_c = 0;
            float best_sc = -1e30f;
            for (int c = 0; c < 16; ++c) {
                int64_t cid = cand_ids[s * 16 + c];
                const uint16_t* sc = get_succ(cid);
                float dot = 0.0f;
                for (int d = 0; d < RANK; ++d) dot += ph[d] * bf16_to_f32(sc[d]);
                float score = unary_logits[s * 16 + c] + dot;
                if (score > best_sc) { best_sc = score; best_c = c; }
            }
            cur = cand_ids[s * 16 + best_c];
            out_block[1 + s] = cur;
        }
    }
};

// ============================================================================
// 4. Cold MoE Expert Dynamic LRU Cache in Shared MTLBuffer (16 GB Tier)
//    Slot count >= 256 so an entire layer's worst-case prefill batch fits at once!
// ============================================================================
struct ColdExpertCache {
    int fd = -1;
    uint8_t* stage_ptr = nullptr; // MTLBuffer.contents
    size_t slot_stride = 0;       // aligned max expert blob bytes
    int n_slots = 0;

    // File offsets & blob sizes for all 40 * 256 experts
    uint64_t file_off[q4iq::NUM_LAYERS][q4iq::NUM_EXPERTS]{};
    size_t   blob_bytes[q4iq::NUM_LAYERS]{};
    bool     is_static[q4iq::NUM_LAYERS][q4iq::NUM_EXPERTS]{};

    // LRU metadata
    int      slot_of[q4iq::NUM_LAYERS * q4iq::NUM_EXPERTS];
    std::vector<int>      slot_key;   // layer*256 + exp_id, or -1
    std::vector<uint64_t> slot_lru;   // last-used tick
    uint64_t tick = 1;

    uint64_t stat_static_hits = 0;
    uint64_t stat_lru_hits    = 0;
    uint64_t stat_ssd_misses  = 0;
    uint64_t stat_ssd_bytes   = 0;

    ColdExpertCache() {
        std::fill(std::begin(slot_of), std::end(slot_of), -1);
    }

    void init(const std::string& model_path, uint8_t* stage_base, size_t stride, int slots) {
        fd = open_nvme_nocache(model_path, true);
        stage_ptr = stage_base;
        slot_stride = stride;
        n_slots = slots;
        slot_key.assign(slots, -1);
        slot_lru.assign(slots, 0);
        std::fill(std::begin(slot_of), std::end(slot_of), -1);
    }

    ~ColdExpertCache() { if (fd >= 0) ::close(fd); }

    struct ExpLoc {
        uint64_t offset;
        uint32_t slab;
        uint32_t pad;
    };

    // Ensure all unique experts in `topk_ids[0..n_ids-1]` for `layer` are resident!
    // Static hot experts are untouched; cold experts are placed in `exp_stage` (slab=3)
    // and their ExpLoc entries in `layer_locs[256]` are updated in-place.
    void ensure_layer(int layer, const int* topk_ids, int n_ids, ExpLoc* layer_locs) {
        if (n_slots <= 0) return;
        uint8_t seen[q4iq::NUM_EXPERTS] = {};
        int cold_list[q4iq::NUM_EXPERTS];
        int n_cold = 0;

        for (int i = 0; i < n_ids; ++i) {
            int e = topk_ids[i];
            if (e < 0 || e >= q4iq::NUM_EXPERTS || seen[e]) continue;
            seen[e] = 1;
            if (is_static[layer][e]) {
                stat_static_hits++;
            } else {
                cold_list[n_cold++] = e;
            }
        }
        if (n_cold == 0) return;

        uint64_t pin_tick = ++tick;
        struct FetchJob { int exp_id; int slot; };
        FetchJob jobs[q4iq::NUM_EXPERTS];
        int n_jobs = 0;

        // Pass 1: hit existing LRU slots and pin them
        for (int i = 0; i < n_cold; ++i) {
            int e = cold_list[i];
            int key = layer * q4iq::NUM_EXPERTS + e;
            int s = slot_of[key];
            if (s >= 0) {
                slot_lru[s] = pin_tick;
                layer_locs[e].slab = 3;
                layer_locs[e].offset = (uint64_t)s * slot_stride;
                stat_lru_hits++;
            } else {
                jobs[n_jobs++] = {e, -1};
            }
        }
        if (n_jobs == 0) return;

        // Pass 2: assign free or LRU victim slots (never evicting pin_tick!)
        for (int j = 0; j < n_jobs; ++j) {
            int best_s = -1;
            uint64_t best_t = UINT64_MAX;
            for (int s = 0; s < n_slots; ++s) {
                if (slot_key[s] < 0) { best_s = s; break; }
                if (slot_lru[s] < pin_tick && slot_lru[s] < best_t) {
                    best_t = slot_lru[s];
                    best_s = s;
                }
            }
            if (best_s < 0) {
                std::fprintf(stderr, "[ColdExpertCache] Out of slots (n_slots=%d < n_cold=%d)\n", n_slots, n_cold);
                std::exit(1);
            }
            int old_key = slot_key[best_s];
            if (old_key >= 0) slot_of[old_key] = -1;
            int e = jobs[j].exp_id;
            int new_key = layer * q4iq::NUM_EXPERTS + e;
            slot_key[best_s] = new_key;
            slot_lru[best_s] = pin_tick;
            slot_of[new_key] = best_s;
            jobs[j].slot = best_s;
            layer_locs[e].slab = 3;
            layer_locs[e].offset = (uint64_t)best_s * slot_stride;
        }

        // Pass 3: parallel NVMe pread directly into MTLBuffer staging slots!
        size_t bsz = blob_bytes[layer];
        stat_ssd_misses += (uint64_t)n_jobs;
        stat_ssd_bytes  += (uint64_t)n_jobs * bsz;
        if (n_jobs >= 2) {
            const FetchJob* jobs_ptr = jobs;
            int fd_cap = fd;
            uint8_t* sp_cap = stage_ptr;
            size_t stride_cap = slot_stride;
            const uint64_t* foff_layer = file_off[layer];
            dispatch_apply((size_t)n_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t j) {
                int e = jobs_ptr[j].exp_id;
                int s = jobs_ptr[j].slot;
                pread_exact(fd_cap, sp_cap + (size_t)s * stride_cap, bsz, foff_layer[e]);
            });
        } else {
            int e = jobs[0].exp_id;
            int s = jobs[0].slot;
            pread_exact(fd, stage_ptr + (size_t)s * slot_stride, bsz, file_off[layer][e]);
        }
    }
};

} // namespace q4metal
