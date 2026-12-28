// src/poly/nemochonk.hpp - Mistral 5 Nano (NemoChonk 95B-A7B; llama.cpp architecture "nemochonk").
//
// Text and pictures, single-card implementation for NemoChonk GGUFs (MXFP4_MOE experts and other GGUF quantizations).
//   * 40 blocks: 32 Gated DeltaProduct mixers, 8 full-MQA attention layers, 28 MoE FFNs and 4 dense FFNs;
//   * three-stream wide residual with per-layer read/write/mix weights;
//   * latent (768-wide) ungated quantized MoE experts with shortcut routing and one shared expert;
//   * DSA-style top-2048 token-position indexer for the attention layers.
#pragma once

#include "basinkv.hpp"
#include "cpu_experts.hpp"
#include "engine.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::poly {

class Nemochonk final : public Engine {
public:
    ~Nemochonk() override;
    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    bool prepare_save_rows(int64_t end) override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    std::vector<int32_t> take_lost_blocks() override;
    int custom_burst_cap() const override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void on_loaded() override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    void alloc_caches() override;
    void assign_scratch() override;
    bool scratch_layouts() const override { return true; }
    size_t prompt_extra_bytes(bool lends) const override;
    void set_prompt_extra(void* p, size_t bytes) override;
    void on_prompt_mapped() override;
    void prepare_lm_head() override;
#if !defined(STRATA_GPU_METAL)
    bool try_bitplane_picks(const float* h, int rows, Likeliest* out) override;
#endif
    bool router_bf16() const override { return true; }
    int widest() const override;
    int streams() const override { return 3; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
#if defined(STRATA_GPU_METAL)
    const void* output_rows_q8(int first, int rows, float* h, void* xq_out) override {
        return metal_output_rows_q8(first, rows, h, xq_out);
    }
#endif
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override { (void) il, (void) n, (void) ids, (void) w; return false; }
    void moe_shared(const Layer& L, int il, int n) override { (void) L, (void) il, (void) n; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void save_extra_only(uint8_t* dst) override;
    bool burst_needs_extra(int t) const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    void on_after_keep(int64_t new_pos) override;
#if defined(STRATA_GPU_METAL)
    bool can_record(int n) const override { return metal_can_record(n); }
    int head_key(int il, int n) const override { return metal_head_key(il, n); }
    bool prepare_step_host_only(const int32_t*, int, const void** h_extra, void** d_extra, int* extra_words) override {
        if (h_extra) *h_extra = nullptr;
        if (d_extra) *d_extra = nullptr;
        if (extra_words) *extra_words = 0;
        return true;
    }
    bool bitplane_picks_ready() const override { return metal_bitplane_picks_ready(); }
    bool try_bitplane_picks(const float* h, int rows, Likeliest* out) override {
        return metal_try_bitplane_picks(h, rows, out);
    }
    bool mtp_chain_at_once() const override { return metal_mtp_chain_at_once(); }
    bool ro_verify_supported() const override { return metal_ro_verify_supported(); }
    bool ro_verify_active(int t) const override { return metal_ro_verify_active(t); }
    void alloc_ro_verify() override { metal_alloc_ro_verify(); }
    void commit_ro_verify(int n) override { metal_commit_ro_verify(n); }
    void on_keep_replay(bool active) override { metal_on_keep_replay(active); }
    void on_drop_recordings() override { metal_drop_recordings(); }
    bool try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) override {
        return metal_try_mtp_chain_draft(token, i, prob, out_tok);
    }
    bool pick_guess(Likeliest* out) override { return metal_pick_guess(out); }
#else
    bool can_record(int n) const override { (void) n; return false; }
#endif
    void on_before_capture() override;
    void on_end_capture() override;
    void on_graph_launch() override;
    void reserve_cold(const int* seqs, const int* tokens, int n) override;
    void check_draft_block() override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;
    void on_zero_draft_gap(int64_t from, int64_t to) override;
    bool custom_moe_in_head() const override { return true; }
#if !defined(STRATA_GPU_METAL)
    bool ro_verify_supported() const override;
    bool ro_verify_active(int t) const override;
    void alloc_ro_verify() override;
    void commit_ro_verify(int n) override;
#endif
    int max_draft_vram_experts() const override;

private:
    friend struct SaveExtraOnlyTestAccess;
    friend struct NemochonkTestAccess;
    enum class Mixer { kNone = 0, kGdp, kAttn };
    enum class Ffn { kNone = 0, kDense, kMoe };

    struct Block {
        Mixer mixer = Mixer::kNone;
        Ffn ffn = Ffn::kNone;
        // Three-stream wide-residual weights (host copies stay on the device as F32).
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        Dev hc_moe_read, ffn_pre_exp_norm;

        // GDP mixer
        Dev wq, wk, wv, wg, wo, conv1d, alpha, beta, ssm_a, ssm_dt, ssm_norm;
        float* conv_state = nullptr;   ///< 3 * gdp_channels in state_
        float* gdp_state = nullptr;    ///< heads * v_dim * dim in state_
        size_t state_off = 0;          ///< floats from state_
        size_t state_len = 0;          ///< conv_state + gdp_state floats
        int ro_idx = -1;               ///< index in ro_buf_ for zero-replay read-only verify

        // Full attention + indexer
        Dev wq_a, wk_a, wv_a, wo_a;
        Dev idx_k, idx_q_norm, idx_q_norm_b, idx_q_b, idx_k_norm, idx_k_norm_b, idx_proj;
        int basin_layer = -1;
        uint16_t* k_cache = nullptr;   ///< [max_context, 256] fp16 (--kv fp16)
        uint16_t* v_cache = nullptr;   ///< [max_context, 256] fp16
        int8_t* k_codes = nullptr;     ///< [max_context, 256] Q8_0 codes (--kv q8_0)
        uint16_t* k_scales = nullptr;  ///< [max_context, 8] Q8_0 scales
        int8_t* v_codes = nullptr;     ///< [max_context, 256] Q8_0 codes
        uint16_t* v_scales = nullptr;  ///< [max_context, 8] Q8_0 scales
        uint16_t* idx_keys = nullptr;  ///< [max_context, 128] fp16

        // Dense FFN
        Dev ffn_up, ffn_down;

        // MoE layer extras (router/shared/expert pointers live in Layer)
        Dev latent_down, latent_up, routed_norm, probs_b_dev;
        std::vector<float> probs_b;    ///< ffn_gate_inp bias in score/logit space
    };

    void gdp_layer(Block& B, int il, int n);
    void attn_layer(Block& B, int il, int n, int64_t pos);
    void attn_basinkv(Block& B, int il, int n, int64_t pos);
    void attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out);
    void attn_store_only(Block& B, int n, int64_t pos);
    bool basinkv_on() const { return opt_.basinkv; }
    BasinKvPool* basinkv_of(int seq) const noexcept {
        return (seq >= 0 && (size_t) seq < basinkvs_.size()) ? basinkvs_[(size_t) seq].get() : nullptr;
    }
    BasinKvPool* basinkv_cur() const noexcept { return basinkv_of(bound()); }
    void dense_ffn(const Block& B, int il, int n);
    void moe_ffn(const Block& B, int il, int n);
    void destroy_decode_graphs();
    int latent_dim() const { return latent_; }
    bool gqa_layer_ok(const Layer& L) const;

    // Host expert cache (adapted from PolyStrata PR #909's NC_HOST_CACHE_MIB host tier): when the GGUF does not fit
    // in the page cache, the cold experts the CPU and the prompt streaming ring read are locked in RAM (mlock) so
    // memory pressure cannot evict them; the remaining cold experts and the token embedding are prefetched into the
    // page cache.  Selection is by the expert profile (prior_ + use_), largest use first, up to a RAM budget.
    bool host_cache_requested() const;
    bool skips_cold_mapper() const override { return host_cache_requested(); }
    bool skips_engine_prefetch() const override { return host_cache_requested(); }
    void init_host_cache();
    size_t host_cache_bytes_ = 0, host_cache_experts_ = 0;
    struct HostLockedSpan {
        void* addr = nullptr;
        size_t len = 0;
    };
    std::vector<HostLockedSpan> host_cache_locked_spans_;
    // --ram-experts-mib on Linux: of the experts in VRAM only the least used quarter stays locked in RAM too.  Those
    // are the ones that trades send out; a thread lets go of the others' pages, and reads one back before its slot goes
    // to another (may_leave_vram()).
    int swap_half() const override { return swap_half_; }
    int swap_half_ = 128;   ///< tokens; 48 where missed experts stay on the card (give_slot())
    static constexpr size_t kRamCopies = 4;   ///< one in this many
    enum RamState : uint8_t { kRamOut, kRamHeld, kRamComing, kRamGoing };
    struct RamOp {
        int il, e;
        bool hold;
    };
    bool may_leave_vram(int il, int e) override;
    void on_upload_asked(int il, int e) override;
    void ram_ask(int il, int e, bool hold);
    void ram_sync();      ///< asks for what left VRAM and lets go of what needs no copy
    float ram_score(size_t i) const;   ///< how much an expert is used: lately, then in the profile
    void ram_loop();
    void ram_stop();
    // The RAM tier on CUDA: the engine's pinned mirror (mirror_of_), holding only as many experts as --ram-experts-mib
    // has room for.  A trade then uploads from it and copies the outgoing expert back into it, with no copy by the CPU
    // and no read of the file.  Experts that the mirror lacks are used through the mapping, and the ones used most
    // take the place of its least used (pin_sync(), pin_loop()).
    bool pin_build(const std::vector<std::pair<int, int>>& experts);
    void pin_sync();
    void pin_loop();
    void pin_rank();
    int64_t pin_ranked_ = 0;   ///< ram_tick_ then
    // What stays in RAM: what was used lately, and the profile only between experts not used for long.  Over a trace of
    // three answers, with room for 30% of the experts, the profile alone read 121 experts a token and this 14.
    float pin_score(size_t i) const { return recent_[i] + 1e-4f * pin_use_[i]; }
    uint8_t* mirror_make_room(int c) override;
    int busy_il_ = -1;   ///< mirror_make_room(): the CPU reads this layer's experts
    // An expert that neither the mirror nor the file cache has: several threads read it at once into the mirror, in
    // place of the one there not used for longest, while the CPU computes the layer's others.
    struct MissPiece {
        uint8_t* to;
        const uint8_t* from;
        size_t n;
        std::atomic<int>* left;
    };
    struct Miss {
        size_t k;
        uint8_t* at;
        bool keep;   ///< at is a slot of the mirror
        int left;    ///< in miss_left_: the pieces still being read
    };
    static constexpr size_t kMissMost = 24;
    static constexpr int kMissThreads = 12;
    bool miss_read(int il, std::vector<CpuExpert>& experts);   ///< starts the reads; false: none needed
    const Miss* miss_start(int il, int e);
    static bool miss_cached(const uint8_t* p, size_t n);
    void miss_wait(int j);   ///< for miss_read()'s experts[j]
    void miss_done();
    void miss_loop();
    std::vector<std::thread> miss_th_;
    std::vector<int> miss_fds_;
    std::mutex miss_m_;
    std::condition_variable miss_cv_;
    std::deque<MissPiece> miss_ops_;
    bool miss_quit_ = false;
    std::vector<Miss> miss_;
    uint64_t miss_used_ = 0;
    std::array<std::atomic<int>, kMissMost> miss_left_{};
    std::vector<const std::atomic<int>*> miss_of_;
    std::vector<uint8_t> miss_late_, miss_buf_;
    size_t miss_stride_ = 0;
    int default_swaps() const override { return 128; }   // before the PCIe probe scales it: 34 at 13 GB/s
    const uint8_t* expert_up(int il, size_t e) const {
        const Layer& L = layers_[(size_t) il];
        const uint8_t* m = mirror(il, (int) e);
        return m ? m : L.exp_gate + e * L.gu_stride;
    }
    const uint8_t* expert_down(int il, size_t e) const {
        const Layer& L = layers_[(size_t) il];
        const uint8_t* m = mirror(il, (int) e);
        return m ? m + L.gu2() : L.exp_down + e * L.d_bytes;
    }
    // A share of a decode layer's missed experts goes to the card, from the mirror into assist_buf_, and is computed
    // there while the CPU computes the others: PCIe is idle then, and the CPU is what the layer waits for.
    int assist_take(int missed) const { return std::min((int) ((float) missed * 0.45f + 0.4f), kAssistMax); }
    static constexpr int kAssistMax = 6;
    uint8_t* assist_buf_ = nullptr;
    size_t assist_stride_ = 0;
    void *assist_st_ = nullptr, *assist_ev_ = nullptr;
    void *exp_st_ = nullptr, *exp_ev_ = nullptr, *xq_exp_ = nullptr;   ///< one token's experts on the card
    // Such an expert stays on the card, in place of a cached one used less: the upload that computes it is the trade's.
    // The ones to give up (give_) got their copy in the mirror before, so the slot is free at once.
    void give_sync();
    uint8_t* give_slot(int il, int e, int running);   ///< the slot of a less used expert, now e's, or null
    const int32_t* picked_ = nullptr;   ///< the running layer's experts
    size_t n_picked_ = 0;
    // STRATA_NEMO_AHEAD=N, off by default: the next MoE layer's router on this layer's streams, before its mixer, and
    // N of the missing experts it names go to the card while PCIe is idle.  Only the uploads are guessed: the layer's
    // own router says which experts are computed.
    static int ahead_most() {
        static const int n = [] {
            const char* v = std::getenv("STRATA_NEMO_AHEAD");
            return v ? std::clamp(std::atoi(v), 0, 4) : 0;
        }();
        return n;
    }
    void ahead_route(int il);    ///< queues the next MoE layer's router
    void ahead_upload(int il);   ///< waits for it and starts the uploads
    void ahead_wait();
    struct Ahead {
        int e;
        uint8_t* at;
    };
    std::vector<Ahead> ahead_;   ///< the running layer's, then the next one's
    int ahead_il_ = -1, ahead_half_ = 0;
    bool ahead_mine_ = false, ahead_flying_ = false;
    uint8_t* ahead_buf_ = nullptr;
    float *ahead_x_ = nullptr, *h_ahead_ = nullptr;
    void *ahead_xq_ = nullptr, *ahead_ev_ = nullptr, *ahead_up_ev_ = nullptr;
    std::vector<std::vector<size_t>> give_;   ///< per trade class: cached experts with a copy, the least used last
    std::vector<size_t> give_want_;
    struct Copied {
        size_t k;
        const uint8_t* from;
        uint8_t* to;
    };
    std::vector<Copied> give_out_;   ///< on their way into the mirror, on out_st_
    static constexpr float kGiveMin = 0.3f;   ///< how much more e must have been used lately than the one it replaces
    static constexpr size_t kGiveMost = 64;   ///< experts kept ready to be given up
    struct PinFill {
        size_t k;
        uint8_t* slot;
    };
    std::vector<float> pin_use_;                 ///< per (layer, expert): its uses, halved every kPinHalf tokens
    std::vector<int64_t> pin_seen_;              ///< use_ as pin_rank() last saw it
    std::vector<uint8_t> pin_coming_;
    std::vector<std::vector<size_t>> pin_cold_;  ///< per trade class: the mirror's least used, the least last
    std::vector<size_t> pin_spares_;             ///< per trade class: the spare slots the trades need
    std::vector<PinFill> pin_done_;
    std::deque<PinFill> pin_ops_;
    void ram_want(int il, const std::vector<CpuExpert>& experts);   ///< starts the reads of those not held, all at once
    std::unique_ptr<std::atomic<uint8_t>[]> ram_state_;
    std::vector<uint32_t> ram_asked_;    ///< the ram_sync() at which a trade last asked for the expert
    std::vector<uint8_t> ram_was_vram_, ram_seen_;
    int ram_last_il_ = -1;
    std::atomic<int64_t> ram_held_bytes_{0};
    int64_t ram_cap_bytes_ = 0;
    uint32_t ram_tick_ = 0;
    std::deque<RamOp> ram_ops_;
    std::mutex ram_m_;
    std::condition_variable ram_cv_;
    bool ram_quit_ = false;
    std::thread ram_thread_;
    int64_t lock_mib_ = 0;   ///< --ram-experts-mib: the cold experts to lock in RAM, 0 = none

    Dev hc_head_read_;
    std::vector<Block> blocks_;
    std::vector<Mixer> mixer_of_;
    std::vector<Ffn> ffn_of_;
    std::vector<int> kv_of_;
    std::vector<int> ff_of_;
    std::vector<int> exp_ff_of_;

    int n_head_attn_ = 0, n_kv_attn_ = 0, head_dim_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    float idx_norm_eps_ = 1e-6f;
    int gdp_heads_ = 0, gdp_dim_ = 0, gdp_v_dim_ = 0, gdp_r_ = 3, gdp_channels_ = 0;
    int latent_ = 768, n_ff_dense_ = 12288, n_ff_expert_ = 4096;
    float w_scale_ = 3.16f;
    bool w_norm_ = true, router_bias_on_logits_ = false;
    bool has_attn_ = false;
    bool kv_q8_ = false;   ///< --kv q8_0: the K/V caches are Q8_0 (the indexer keys stay fp16)
    size_t rec_n_calc_ = 0;
    int n_gdp_ = 0, n_attn_ = 0;
    int score_rows_ = 1;

    // device scratch
    float* hc_cur_ = nullptr;
    float* shortcut_ = nullptr;
    float* tmp_embd_ = nullptr;
    float *gdp_q_ = nullptr, *gdp_k_ = nullptr, *gdp_v_ = nullptr, *gdp_gate_ = nullptr, *gdp_alpha_ = nullptr,
          *gdp_beta_ = nullptr, *gdp_o_ = nullptr, *gdp_out_ = nullptr, *gdp_conv_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *idx_k_ = nullptr, *idx_q_ = nullptr,
          *idx_w_ = nullptr, *score_ = nullptr;
    float* att_part_ = nullptr;   ///< split-K decode attention partials: heads * 32 * (head_dim + 2) floats
    int32_t* sel_ = nullptr;
    float *latent_in_ = nullptr, *latent_out_ = nullptr, *hid_ = nullptr, *expert_out_ = nullptr;
    float* dec_rl_lat_ = nullptr;   ///< decode: router logits | latent input, contiguous for one D2H copy
    void *xq_lat_ = nullptr, *xq_hid_ = nullptr, *xq_short_ = nullptr;
    bool decode_wrote_hc3_ = false;
    bool decode_shared_done_ = false;
    // Per-layer CUDA Graph decode cache (32 GDP layers, n == 1, bound_ == 0): cuts ~324 WDDM launches/token.
    std::vector<void*> dec_g_;
    const void* dec_g_scratch_ = nullptr;
    const void* dec_g_state_ = nullptr;
    bool dec_g_failed_ = false;
    // Decode's batched cached experts and CPU output staging (n == 1).
    float *dec_hid_ = nullptr, *dec_out_ = nullptr, *lat_cpu_dev_ = nullptr;
    void* dec_hid_q8_ = nullptr;
    void* moe_ev_ = nullptr;
    float *h_dec_log_ = nullptr, *h_dec_lat_ = nullptr, *h_dec_cpu_ = nullptr;   // pinned (hmalloc)
    std::vector<int32_t> dec_ids_;
    std::vector<float> dec_w_, dec_tmp_;
    std::vector<CpuExpert> dec_cpu_;

    // Multi-row verify/window MoE (1 < n < 64): pre-allocated scratch and pinned descriptors for batched
    // native_mmvq_slots + overlapped CPU experts with zero per-layer stream syncs.
    static constexpr int kWinMaxRows = 63;
    void* xq_lat_win_ = nullptr;
    float *win_hid_ = nullptr, *win_out_ = nullptr, *win_cpu_dev_ = nullptr;
    void* win_hid_q8_ = nullptr;
    int32_t *h_win_tok_off_ = nullptr, *d_win_tok_off_ = nullptr;
    float *h_win_w_ = nullptr, *d_win_w_ = nullptr;
    std::vector<const uint8_t*> win_cw_;   ///< the weights of a window's uses on the card
    std::vector<int32_t> win_ids_, win_cid_, win_crow_;
    std::vector<int> win_rank_;                  ///< --tail-skip: an expert's best place in the window
    std::vector<float> win_w_;

    // Prompt MoE: VRAM-resident experts run through gemm_iq_i8_grouped in chunks while the CPU runs the rest.
    int gqa_route_chunk_ = 512;
    struct PromptGroup {
        int e;
        int start;
        int count;
    };
    struct PromptChunk {
        uintptr_t base;
        int rows, mats, max_rows;
        bool streamed;
    };
    bool gqa_inited_ = false, gqa_on_ = false;
    size_t gqa_max_prompt_rows_ = 0;
    void *gqa_xq_in_ = nullptr, *gqa_xq_hid_ = nullptr;
    float *gqa_hid_ = nullptr, *gqa_delta_ = nullptr, *gqa_cpu_dev_ = nullptr;
    uint8_t *gqa_desc_ = nullptr, *gqa_desc_h_ = nullptr;   // device descriptor block and its pinned copy
    size_t gqa_off_bounds_ = 0, gqa_off_at_up_ = 0, gqa_off_at_down_ = 0, gqa_off_tok_ = 0, gqa_off_w_ = 0,
           gqa_off_tok_off_ = 0, gqa_off_pos_idx_ = 0, gqa_off_pos_w_ = 0;
    size_t gqa_desc_chunk_bytes_ = 0, gqa_desc_bytes_ = 0, gqa_max_chunks_ = 0;
    float *h_prompt_in_ = nullptr, *h_prompt_out_ = nullptr;   // pinned prompt input/output staging
    int32_t *d_route_ids_ = nullptr, *h_route_ids_ = nullptr;   // prompt router picks, on the card and pinned
    float *d_route_w_ = nullptr, *h_route_w_ = nullptr;
    float* h_prompt_log_ = nullptr;   // pinned prompt router logits, when the picks are made on the CPU
    bool route_gpu_ = false;         // STRATA_NEMO_ROUTE_GPU: the prompt chunk's top-k runs on the card
    std::vector<CpuExpert> prompt_ce_;
    std::vector<int> g_counts_, g_off_, g_cursor_, g_tok_count_, g_tok_cursor_, g_ch_exp_, g_ch_cnt_;
    std::vector<int32_t> g_all_exp_, g_all_tok_, g_grouped_tok_, g_all_w_;   // g_all_w_ bits of float
    std::vector<float> g_all_wf_, g_grouped_w_;
    std::vector<PromptGroup> g_groups_;
    std::vector<PromptChunk> g_chunks_;
    // Streamed cold experts: a device ring of expert slots filled asynchronously from host RAM while the CPU
    // computes the low-use experts; the card runs the streamed experts through the same grouped int8 GEMM.
    void* gqa_stage_ = nullptr;
    size_t gqa_stage_lent_bytes_ = 0, gqa_stage_static_bytes_ = 0;
    void* gqa_copy_st_ = nullptr;
    void* gqa_copy_bounce_ = nullptr;   ///< two pinned slots for staging heap-source streamed experts
    static constexpr int kCopyThreads = 4;   // of the streamed experts, two bounce buffers each
    void* gqa_copy_ev_[2 * kCopyThreads] = {};
    size_t gqa_stage_slots_ = 0, gqa_slot_stride_ = 0;
    int stage_layer_ = -1, stage_epoch_ = 0;
    std::vector<int> stage_slot_exp_, stage_slot_epoch_;
    bool stream_on_ = true;
    int stream_min_uses_ = 16;   // 4 on a card of 10 GiB or less
    std::vector<int> s_counts_, s_off_, s_cursor_, s_slot_, s_cpu_counts_;
    std::vector<int32_t> s_all_exp_, s_all_tok_, s_grouped_tok_;
    std::vector<float> s_all_wf_, s_grouped_w_;
    std::vector<PromptGroup> s_groups_;
    bool caches_ready_ = false;

    // Opt-in SM120 / SM80+ 4-bit bit-plane LM head (STRATA_POLY_LM_HEAD_SM120=1)
    struct Q4BitplaneHead* lm_head_sm120_ = nullptr;

    // Zero-replay read-only GDP verify stash: per-GDP-layer raw (q, k, v, alpha, beta) for up to ro_max_rows_ tokens.
    float* ro_buf_ = nullptr;
    size_t ro_layer_floats_ = 0;
    int ro_max_rows_ = 0;
    int ro_layers_ = 0;

    // BasinKV (opt_.basinkv): replaces flat FP16/Q8 K/V/idx caches with hot VRAM slab + compressed host pool.
    std::shared_ptr<BasinKvBlockStore> basin_store_;
    std::vector<std::unique_ptr<BasinKvPool>> basinkvs_;
    uint16_t *basin_stage_k_ = nullptr, *basin_stage_v_ = nullptr;
    float *part_out_ = nullptr, *part_ml_ = nullptr, *awork_ = nullptr, *basin_score_ = nullptr;
    size_t basin_score_floats_ = 0;
    int basin_stage_rows_ = 2048, basin_chunk_ = 256;
#if defined(STRATA_GPU_METAL)
    struct MetalState;
    MetalState* ms_ = nullptr;
    void metal_destroy();
    void metal_load_geometry();
    void metal_load_layer(int il);
    void metal_on_loaded();
    void metal_sync_layer_slots(int il);
    void metal_alloc_caches();
    void metal_assign_scratch();
    void metal_save_card_rows(int64_t first, int64_t n, uint8_t* dst);
    void metal_load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n);
    void metal_save_layer(int il, int64_t pos, uint8_t* dst);
    void metal_on_zero_draft_gap(int64_t from, int64_t to);
    bool metal_can_record(int n) const;
    int metal_head_key(int il, int n) const;
    bool metal_ro_verify_supported() const;
    bool metal_ro_verify_active(int t) const;
    void metal_alloc_ro_verify();
    void metal_commit_ro_verify(int n);
    void metal_on_keep_replay(bool active);
    void metal_drop_recordings();
    bool metal_bitplane_picks_ready() const noexcept;
    bool metal_try_bitplane_picks(const float* h, int rows, Likeliest* out);
    bool metal_mtp_chain_at_once() const noexcept;
    bool metal_try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok);
    bool metal_pick_guess(Likeliest* out);
    bool metal_group_needs_q8(const void* mats_ptr, int count, int ni, int n) const noexcept;
    void metal_lin_group(const void* mats_ptr, int count, int ni,
                         const float* x, const void* x_h, const void* xq, int n);
    void metal_gdp_layer(Block& B, int il, int n);
    void metal_attn_layer(Block& B, int il, int n, int64_t pos);
    void metal_attn_store_only(Block& B, int n, int64_t pos);
    void metal_dense_ffn(const Block& B, int il, int n);
    void metal_moe_ffn(const Block& B, int il, int n);
    void metal_layer_head(Layer& L, int il, int n);
    void metal_output_rows(int first, int rows, float* h);
    const void* metal_output_rows_q8(int first, int rows, float* h, void* xq_out);
    void metal_draft_step(int32_t token, int i);
#endif
};

}  // namespace strata::poly
