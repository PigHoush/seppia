#include "models/common/spec/mtp_ops.h"
#include "models/common/spec/pending_commits.h"
#include "models/common/spec/suffix_hybrid.h"
#include "models/common/spec/verify.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace seppia {
namespace {

using namespace seppia::models;
using namespace seppia::models::spec;

static_assert(!std::is_polymorphic_v<Target>);
static_assert(!std::is_polymorphic_v<MtpOps>);
static_assert(!std::is_polymorphic_v<PendingCommits>);
static_assert(!std::is_polymorphic_v<Verify>);
static_assert(!std::is_polymorphic_v<HybridConfig>);
static_assert(!std::is_polymorphic_v<TreeMetaEma>);
static_assert(!std::is_polymorphic_v<StateCommit>);
static_assert(!std::is_polymorphic_v<VerifyStepRequest>);
static_assert(!std::is_polymorphic_v<VerifyStepOutcome>);

class HostMockDrafter final : public draft::Drafter {
  public:
    bool tree_supported = false;
    int max_toks = 4;
    int max_verify = 16;
    draft::TreeConfig last_tree_cfg{};
    std::vector<int32_t> draft_seq{11, 12, 13};
    std::vector<int32_t> cascade_seq{21, 22, 23, 24};
    std::vector<float> cascade_confs{0.98f, 0.98f, 0.98f, 0.98f};
    int propose_calls = 0;
    int advance_calls = 0;
    int finish_calls = 0;
    int cascade_calls = 0;
    int override_calls = 0;
    std::vector<int32_t> last_override;
    int dummy_tree_spec = 1;
    draft::TreeDraftMeta dummy_tree_meta{};
    std::array<int32_t, 8> dummy_tok_buf{11, 12, 13, 14, 15, 16, 17, 18};

    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override { return "host_mock"; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return max_toks; }
    int max_verify_nodes() const noexcept override { return max_verify; }
    bool supports_tree_mode() const noexcept override { return tree_supported; }
    void set_tree_config(const draft::TreeConfig& cfg) noexcept override { last_tree_cfg = cfg; }
    std::size_t workspace_bytes() const noexcept override { return 0; }
    uint64_t fingerprint_hash() const noexcept override { return 0x12345678ULL; }
    draft::Proposal proposal_buffers() const noexcept override {
        return make_greedy_proposal(dummy_tok_buf.data(), max_toks);
    }

    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return false; }

    draft::Proposal make_prop() noexcept {
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = dummy_tok_buf.data();
        p.max_tokens = static_cast<int>(draft_seq.size());
        p.host_count = static_cast<int>(draft_seq.size());
        if (tree_supported && last_tree_cfg.enabled) {
            p.tree_spec_dev = &dummy_tree_spec;
            p.tree_meta_dev = &dummy_tree_meta;
        }
        return p;
    }

    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override {
        ++propose_calls;
        return make_prop();
    }

    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        ++advance_calls;
        return make_prop();
    }

    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {
        ++finish_calls;
    }

    int cascade_draft_tokens(int32_t, int, int, float, uint64_t, std::span<int32_t> out_tokens,
                             std::span<float> out_confs, Stream) override {
        ++cascade_calls;
        const int n = static_cast<int>(
            std::min({cascade_seq.size(), out_tokens.size(), out_confs.size()}));
        for (int i = 0; i < n; ++i) {
            out_tokens[static_cast<std::size_t>(i)] = cascade_seq[static_cast<std::size_t>(i)];
            out_confs[static_cast<std::size_t>(i)] = cascade_confs[static_cast<std::size_t>(i)];
        }
        return n;
    }

    draft::Proposal override_proposal(std::span<const int32_t> toks, Stream) {
        ++override_calls;
        last_override.assign(toks.begin(), toks.end());
        draft::Proposal p{};
        p.mode = draft::Mode::greedy_only;
        p.tokens_dev = last_override.data();
        p.max_tokens = static_cast<int>(last_override.size());
        p.host_count = static_cast<int>(last_override.size());
        return p;
    }
};

class HostMockConstraint final : public TokenConstraint {
  public:
    bool active = false;
    int32_t reject_token = -1;
    std::vector<int32_t> forced_queue;
    std::vector<int32_t> accepted_log;
    int saved_len = 0;

    bool is_active() const noexcept override { return active; }
    int remaining_before_forced_close() const noexcept override { return -1; }
    bool may_activate_within(int) const noexcept override { return false; }

    std::span<const int32_t> pending_forced_tokens() const noexcept override {
        return forced_queue;
    }

    bool fill_bitmask(uint32_t* dst, int words) override {
        for (int i = 0; i < words; ++i) dst[i] = 0xFFFFFFFFu;
        return true;
    }

    bool try_accept(int32_t tok) override {
        if (reject_token >= 0 && tok == reject_token) return false;
        accepted_log.push_back(tok);
        return true;
    }

    void accept(int32_t tok) override {
        accepted_log.push_back(tok);
        if (!forced_queue.empty() && forced_queue.front() == tok) {
            forced_queue.erase(forced_queue.begin());
        }
    }

    void commit() override { saved_len = static_cast<int>(accepted_log.size()); }
    int checkpoint() const noexcept override { return static_cast<int>(accepted_log.size()); }
    void rollback_to(int mark) override {
        if (mark >= 0 && static_cast<std::size_t>(mark) <= accepted_log.size()) {
            accepted_log.resize(static_cast<std::size_t>(mark));
        }
    }
};

struct HostTargetState {
    VerifyCaps caps = VerifyCaps::none;
    int32_t first_token = 5;
    int32_t next_token_seed = 20;
    int verify_accept_count = 2;
    bool fill_emitted = false;
    std::vector<int32_t> fixed_emitted;
    draft::TreeDraftMeta next_meta{};
    bool emit_meta = false;
    draft::DraftCostModel cost_model{false};

    int enter_calls = 0;
    int exit_calls = 0;
    int prefill_forced_calls = 0;
    int verify_calls = 0;
    int commit_calls = 0;
    int cascade_verify_calls = 0;
    std::vector<std::string> events;
    std::vector<int32_t> last_prefill_feed;
    std::vector<VerifyStepRequest> req_log;
    std::vector<StateCommit> commit_log;

    Target build_target() noexcept {
        Target t{};
        t.self = this;
        t.vocab_size = 1024;
        t.max_ctx_tokens = 256;
        t.max_decode_m = 8;
        t.max_wide_rows = 32;
        t.max_tree_nodes = 8;
        t.evict_tree_nodes = 5;
        t.has_taps = true;
        t.seal_wide_ready = true;
        t.verify_caps = [](void* self, const Sampling&, bool, const draft::Drafter&) noexcept {
            return static_cast<HostTargetState*>(self)->caps;
        };
        t.sample_single = [](const Target& tgt, const float*, const kernels::head::SamplingParams&,
                             kernels::head::SamplerRng&, TokenConstraint*, bool) -> int32_t {
            auto* st = static_cast<HostTargetState*>(tgt.self);
            return st->first_token;
        };
        t.decode_single_logits = [](void*, int32_t, int) -> const float* { return nullptr; };
        t.prefill_forced = [](void* self, std::span<const int32_t> feed, int, bool, bool,
                              CancelToken, draft::Drafter*) -> PrefillResult {
            auto* st = static_cast<HostTargetState*>(self);
            ++st->prefill_forced_calls;
            st->events.push_back("prefill_forced");
            st->last_prefill_feed.assign(feed.begin(), feed.end());
            return PrefillResult{.last_logits_dev = nullptr,
                                 .processed_tokens = static_cast<int>(feed.size()),
                                 .cancelled = false};
        };
        t.verify_step = [](void* self, const VerifyStepRequest& req,
                           draft::Drafter&) -> VerifyStepOutcome {
            auto* st = static_cast<HostTargetState*>(self);
            ++st->verify_calls;
            if (req.is_cascade) ++st->cascade_verify_calls;
            st->req_log.push_back(req);
            st->events.push_back("verify_step");

            VerifyStepOutcome out{};
            out.verified_rows = req.m;
            if (st->fill_emitted && !st->fixed_emitted.empty()) {
                const int raw = std::min(static_cast<int>(st->fixed_emitted.size()), req.m);
                out.accepted = std::max(0, raw - 1);
                out.next_token = st->fixed_emitted[static_cast<std::size_t>(out.accepted)];
                for (int i = 0; i < raw; ++i) {
                    out.emitted[static_cast<std::size_t>(i)] =
                        st->fixed_emitted[static_cast<std::size_t>(i)];
                }
                out.emitted_filled = true;
            } else {
                out.accepted = std::min(st->verify_accept_count, std::max(0, req.m - 1));
                out.next_token = st->next_token_seed++;
            }
            if (st->emit_meta) {
                out.tree_meta_ready = true;
                out.tree_meta = st->next_meta;
            }
            return out;
        };
        t.commit_or_rollback = [](void* self, const StateCommit& sc) {
            auto* st = static_cast<HostTargetState*>(self);
            ++st->commit_calls;
            st->commit_log.push_back(sc);
            st->events.push_back("commit_or_rollback");
        };
        t.download_draft = [](void*, const draft::Proposal& prop, int max_toks,
                              std::span<int32_t> out) -> int {
            const int n = std::min({prop.host_count, max_toks, static_cast<int>(out.size())});
            for (int i = 0; i < n; ++i) out[static_cast<std::size_t>(i)] = prop.tokens_dev[i];
            return n;
        };
        t.on_spec_enter = [](void* self, int, draft::Drafter&) {
            ++static_cast<HostTargetState*>(self)->enter_calls;
        };
        t.on_spec_exit = [](void* self) noexcept {
            ++static_cast<HostTargetState*>(self)->exit_calls;
        };
        t.sync_and_read_tree_meta = [](void* self, draft::TreeDraftMeta& out) -> bool {
            auto* st = static_cast<HostTargetState*>(self);
            if (!st->emit_meta) return false;
            out = st->next_meta;
            return true;
        };
        t.solo_draft_cost = [](void* self) noexcept -> draft::DraftCostModel* {
            return &static_cast<HostTargetState*>(self)->cost_model;
        };
        return t;
    }
};

void test_after_round_exact_once_per_non_terminal_round() {
    HostTargetState ts{};
    HostMockDrafter drafter{};
    Sampling sampling{};
    sampling.temperature = 0.0f;

    int after_round_calls = 0;
    int before_round_calls = 0;
    SpecRoundHook hook{};
    hook.before_round = [&](int, int) {
        ++before_round_calls;
        return true;
    };
    hook.after_round = [&](int, std::span<const int32_t>) {
        ++after_round_calls;
        return true;
    };

    std::vector<int32_t> emitted;
    const SpecStats st = Verify::run(
        ts.build_target(), nullptr, 4, 10, sampling, {}, drafter,
        [&](std::span<const int32_t> toks) {
            emitted.insert(emitted.end(), toks.begin(), toks.end());
            return true;
        },
        CancelToken{}, {}, &hook);

    SEPPIA_TEST_EQ(st.finish, FinishReason::length);
    SEPPIA_TEST_EQ(st.generated_tokens, 10);
    SEPPIA_TEST_EQ(static_cast<int>(emitted.size()), 10);
    SEPPIA_TEST_EQ(ts.enter_calls, 1);
    SEPPIA_TEST_EQ(ts.exit_calls, 1);
    SEPPIA_TEST_EQ(ts.verify_calls, ts.commit_calls);
    SEPPIA_TEST_EQ(st.rounds, 3);
    SEPPIA_TEST_EQ(after_round_calls, st.rounds - 1);
    SEPPIA_TEST_EQ(before_round_calls, st.rounds);
}

void test_forced_token_prefill_and_before_round_order() {
    HostTargetState ts{};
    HostMockDrafter drafter{};
    auto constraint = std::make_shared<HostMockConstraint>();
    constraint->forced_queue = {77, 78, 79};

    Sampling sampling{};
    sampling.temperature = 0.0f;
    sampling.constraint = constraint;

    SpecRoundHook hook{};
    hook.before_round = [&](int, int) {
        ts.events.push_back("before_round");
        return true;
    };
    hook.after_round = [&](int, std::span<const int32_t>) {
        ts.events.push_back("after_round");
        return true;
    };

    std::vector<int32_t> emitted;
    const SpecStats st = Verify::run(
        ts.build_target(), nullptr, 2, 7, sampling, {}, drafter,
        [&](std::span<const int32_t> toks) {
            emitted.insert(emitted.end(), toks.begin(), toks.end());
            return true;
        },
        CancelToken{}, {}, &hook);

    SEPPIA_TEST_EQ(st.finish, FinishReason::length);
    SEPPIA_TEST_EQ(ts.prefill_forced_calls, 1);
    SEPPIA_TEST_EQ(static_cast<int>(ts.last_prefill_feed.size()), 3);
    SEPPIA_TEST_EQ(ts.last_prefill_feed[0], 5);
    SEPPIA_TEST_EQ(ts.last_prefill_feed[1], 77);
    SEPPIA_TEST_EQ(ts.last_prefill_feed[2], 78);
    SEPPIA_TEST_CHECK(ts.events.size() >= 3u);
    SEPPIA_TEST_CHECK(ts.events[0] == "before_round");
    SEPPIA_TEST_CHECK(ts.events[1] == "prefill_forced");
    SEPPIA_TEST_CHECK(ts.events[2] == "after_round");
}

void test_snap_mega_rollback_and_truncation() {
    HostTargetState ts{};
    ts.caps = VerifyCaps::tree_greedy | VerifyCaps::solo_mega_graph;
    ts.fill_emitted = true;
    ts.fixed_emitted = {31, 32, 99, 34};

    HostMockDrafter drafter{};
    drafter.tree_supported = true;

    Sampling sampling{};
    sampling.temperature = 0.0f;
    const std::array<int32_t, 1> stops{99};

    const SpecStats st_stop = Verify::run(
        ts.build_target(), nullptr, 4, 16, sampling, stops, drafter,
        [](std::span<const int32_t>) { return true; }, CancelToken{});

    SEPPIA_TEST_EQ(st_stop.finish, FinishReason::stop);
    SEPPIA_TEST_EQ(static_cast<int>(ts.req_log.size()), 1);
    SEPPIA_TEST_CHECK(ts.req_log[0].is_mega);
    SEPPIA_TEST_CHECK(ts.req_log[0].snap_mega_rollback);
    SEPPIA_TEST_EQ(static_cast<int>(ts.commit_log.size()), 1);
    SEPPIA_TEST_EQ(ts.commit_log[0].raw_accepted_rows, 4);
    SEPPIA_TEST_EQ(ts.commit_log[0].keep_rows, 3);
    SEPPIA_TEST_CHECK(ts.commit_log[0].truncated);

    HostTargetState ts_c{};
    ts_c.caps = VerifyCaps::tree_greedy | VerifyCaps::solo_mega_graph;
    ts_c.fill_emitted = true;
    ts_c.fixed_emitted = {41, 42, 43, 44};

    auto constraint = std::make_shared<HostMockConstraint>();
    constraint->active = false;
    constraint->reject_token = 43;
    Sampling sampling_c{};
    sampling_c.temperature = 0.0f;
    sampling_c.constraint = constraint;

    HostMockDrafter drafter_c{};
    drafter_c.tree_supported = true;
    const SpecStats st_c = Verify::run(
        ts_c.build_target(), nullptr, 4, 16, sampling_c, {}, drafter_c,
        [](std::span<const int32_t>) { return true; }, CancelToken{});

    SEPPIA_TEST_EQ(st_c.finish, FinishReason::length);
    SEPPIA_TEST_CHECK(!ts_c.req_log.empty());
    SEPPIA_TEST_CHECK(ts_c.req_log[0].is_mega);
    SEPPIA_TEST_CHECK(ts_c.req_log[0].snap_mega_rollback);
    SEPPIA_TEST_CHECK(!ts_c.commit_log.empty());
    SEPPIA_TEST_EQ(ts_c.commit_log[0].raw_accepted_rows, 4);
    SEPPIA_TEST_EQ(ts_c.commit_log[0].keep_rows, 2);
    SEPPIA_TEST_CHECK(ts_c.commit_log[0].truncated);
}

void test_tree_meta_ema_and_two_pass_cascade() {
    TreeMetaEma ema{};
    SEPPIA_TEST_CHECK(!ema.has_meta);

    draft::TreeDraftMeta invalid{};
    invalid.probe_count = 0;
    ema.harvest(invalid);
    SEPPIA_TEST_CHECK(!ema.has_meta);

    draft::TreeDraftMeta m1{};
    m1.probe_count = 2;
    m1.probe_exp_tokens[0] = 3.0f;
    m1.probe_exp_tokens[1] = 5.0f;
    m1.deep_prob = 0.80f;
    ema.harvest(m1);
    SEPPIA_TEST_CHECK(ema.has_meta);
    SEPPIA_TEST_CHECK(std::fabs(ema.ema_exp_5 - 3.0f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(ema.ema_exp_8 - 5.0f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(ema.ema_depth7 - 0.80f) < 1e-5f);

    draft::TreeDraftMeta m2 = m1;
    m2.probe_exp_tokens[0] = 4.0f;
    m2.probe_exp_tokens[1] = 6.0f;
    m2.deep_prob = 0.90f;
    ema.harvest(m2);
    SEPPIA_TEST_CHECK(std::fabs(ema.ema_exp_5 - 3.35f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(ema.ema_exp_8 - 5.35f) < 1e-5f);
    SEPPIA_TEST_CHECK(std::fabs(ema.ema_depth7 - 0.835f) < 1e-5f);

    HostTargetState ts{};
    ts.caps = VerifyCaps::tree_greedy | VerifyCaps::cascade_two_pass;
    ts.verify_accept_count = 7;
    ts.emit_meta = true;
    ts.next_meta.probe_count = 2;
    ts.next_meta.probe_exp_tokens[0] = 4.5f;
    ts.next_meta.probe_exp_tokens[1] = 6.8f;
    ts.next_meta.exp_spine = 6.8f;
    ts.next_meta.deep_prob = 0.95f;
    ts.next_meta.spine_len = 8;
    for (int i = 0; i < 8; ++i) ts.next_meta.spine_tokens[i] = 100 + i;
    ts.cost_model.configure(false);
    for (int i = 0; i < 6; ++i) {
        ts.cost_model.observe_cost(8, 10.0);
        ts.cost_model.observe_cost(16, 10.2);
    }

    HostMockDrafter drafter{};
    drafter.tree_supported = true;
    drafter.max_verify = 16;

    Sampling sampling{};
    sampling.temperature = 0.0f;
    const SpecStats st = Verify::run(
        ts.build_target(), nullptr, 4, 40, sampling, {}, drafter,
        [](std::span<const int32_t>) { return true; }, CancelToken{});

    SEPPIA_TEST_EQ(st.finish, FinishReason::length);
    SEPPIA_TEST_CHECK(drafter.cascade_calls >= 1);
    SEPPIA_TEST_CHECK(ts.cascade_verify_calls >= 1);
}

void test_cancel_token_unwinds_cleanly() {
    HostTargetState ts{};
    HostMockDrafter drafter{};
    Sampling sampling{};
    sampling.temperature = 0.0f;

    std::atomic<uint8_t> cancel_flag{0};
    int chunks = 0;
    const SpecStats st = Verify::run(
        ts.build_target(), nullptr, 4, 50, sampling, {}, drafter,
        [&](std::span<const int32_t>) {
            if (++chunks == 2) cancel_flag.store(1, std::memory_order_release);
            return true;
        },
        CancelToken{&cancel_flag});

    SEPPIA_TEST_EQ(st.finish, FinishReason::cancelled);
    SEPPIA_TEST_EQ(ts.enter_calls, 1);
    SEPPIA_TEST_EQ(ts.exit_calls, 1);
    SEPPIA_TEST_EQ(ts.verify_calls, ts.commit_calls);
}

void test_pending_commits_two_bank_folding() {
    PendingCommits pc;
    SEPPIA_TEST_CHECK(!pc.has_pending());
    SEPPIA_TEST_EQ(pc.cur_bank(), 0);
    SEPPIA_TEST_EQ(pc.next_bank(), 1);

    std::array<kernels::SlotInput, 2> slots{};
    slots[0].slot_id = 0;
    slots[0].offset_rows = 0;
    slots[1].slot_id = 2;
    slots[1].offset_rows = 4;
    const std::array<int32_t, 2> acc{3, 2};
    pc.arm_batch(1, 2, 2, false, 8, slots, acc, {});
    SEPPIA_TEST_CHECK(pc.batch_active());
    SEPPIA_TEST_EQ(pc.cur_bank(), 1);
    SEPPIA_TEST_EQ(pc.next_bank(), 0);

    SEPPIA_TEST_CHECK(pc.can_fold_batch(slots, false, 8));

    std::array<kernels::SlotInput, 3> with_new = {slots[0], slots[1], kernels::SlotInput{}};
    with_new[2].slot_id = 5;
    SEPPIA_TEST_CHECK(!pc.can_fold_batch(with_new, false, 8));

    std::array<int32_t, k_max_active_slots> prev_off{};
    std::array<int32_t, k_max_active_slots> prev_acc{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> prev_commits{};
    pc.fill_folded_batch_inputs(prev_off.data(), prev_acc.data(), prev_commits.data(), 8);
    SEPPIA_TEST_EQ(prev_off[0], 0);
    SEPPIA_TEST_EQ(prev_acc[0], 3);
    SEPPIA_TEST_EQ(prev_commits[0].count, 3);
    SEPPIA_TEST_EQ(prev_off[2], 4);
    SEPPIA_TEST_EQ(prev_acc[2], 2);
    SEPPIA_TEST_EQ(prev_commits[2].count, 2);

    PendingCommits moved = std::move(pc);
    SEPPIA_TEST_CHECK(!pc.has_pending());
    SEPPIA_TEST_CHECK(moved.batch_active());
    moved.reset();
    SEPPIA_TEST_CHECK(!moved.has_pending());
}

void test_batch_step_plan_and_packed_draft_inputs() {
    BatchRequest req{};
    req.active_slots = 3;
    req.total_rows = 12;
    req.verify_bucket_rows = 12;
    kernels::TreeSpec dummy_tree{};
    req.dev_drafts.use_trees = true;
    req.dev_drafts.slot_trees_dev = &dummy_tree;
    const std::array<uint8_t, 5> buckets{1, 4, 8, 16, 32};

    const BatchStepPlan plan = plan_batch_step(req, 8, 32, true, true, buckets);
    SEPPIA_TEST_EQ(plan.exec_rows, 16);
    SEPPIA_TEST_EQ(plan.capture_slots, 4);
    SEPPIA_TEST_CHECK(plan.use_batch_tree);
    SEPPIA_TEST_CHECK(plan.use_device_trees);
    SEPPIA_TEST_CHECK(!plan.use_device_drafts);

    BatchRequest bucket_req{};
    bucket_req.bucket_slots = 4;
    bucket_req.active_slots = 2;
    bucket_req.total_rows = 2;
    const BatchStepPlan bucket_plan = plan_batch_step(bucket_req, 4, 8, false, false);
    SEPPIA_TEST_EQ(bucket_plan.capture_slots, 4);
    SEPPIA_TEST_EQ(bucket_plan.exec_rows, 4);

    std::array<SlotInput, 2> linear_slots{};
    linear_slots[0] = SlotInput{.slot_id = 0, .token_id = 100, .draft_tokens = 3, .offset_rows = 0};
    linear_slots[1] = SlotInput{.slot_id = 1, .token_id = 200, .draft_tokens = 2, .offset_rows = 4};
    const std::array<int32_t, 5> packed_drafts{101, 102, 103, 201, 202};
    BatchRequest lin_req{};
    lin_req.active_slots = 2;
    lin_req.total_rows = 7;
    lin_req.verify_bucket_rows = 8;
    lin_req.slots = linear_slots;
    lin_req.draft_token_ids = packed_drafts;

    const BatchStepPlan lin_plan = plan_batch_step(lin_req, 8, 32, false, false, buckets);
    std::array<int32_t, 16> host_tokens{};
    const bool uploaded_trees =
        fill_batch_step_host_inputs(lin_plan, host_tokens.data(), nullptr, 8);
    SEPPIA_TEST_CHECK(!uploaded_trees);
    SEPPIA_TEST_EQ(host_tokens[0], 100);
    SEPPIA_TEST_EQ(host_tokens[1], 101);
    SEPPIA_TEST_EQ(host_tokens[2], 102);
    SEPPIA_TEST_EQ(host_tokens[3], 103);
    SEPPIA_TEST_EQ(host_tokens[4], 200);
    SEPPIA_TEST_EQ(host_tokens[5], 201);
    SEPPIA_TEST_EQ(host_tokens[6], 202);
    SEPPIA_TEST_EQ(host_tokens[7], 0);

    kernels::TreeSpec host_tree0 = kernels::make_linear_tree_spec(4);
    host_tree0.tokens[0] = 999;
    host_tree0.tokens[1] = 111;
    host_tree0.tokens[2] = 112;
    host_tree0.tokens[3] = 113;
    std::array<kernels::TreeSpec, 1> slot_trees{host_tree0};
    BatchRequest tree_req = lin_req;
    tree_req.slot_trees = slot_trees;
    tree_req.dev_drafts.use_trees = true;
    tree_req.dev_drafts.slot_trees_dev = &dummy_tree;
    tree_req.dev_drafts.slot_src_idx.fill(-1);
    tree_req.dev_drafts.slot_src_idx[0] = 0;

    const BatchStepPlan tree_plan = plan_batch_step(tree_req, 8, 32, true, false, buckets);
    std::array<kernels::TreeSpec, 4> staged_trees{};
    const bool need_tree_upload =
        fill_batch_step_host_inputs(tree_plan, host_tokens.data(), staged_trees.data(), 8);
    SEPPIA_TEST_CHECK(need_tree_upload);
    SEPPIA_TEST_EQ(host_tokens[0], 100);
    SEPPIA_TEST_EQ(host_tokens[1], 111);
    SEPPIA_TEST_EQ(host_tokens[2], 112);
    SEPPIA_TEST_EQ(host_tokens[3], 113);
    SEPPIA_TEST_EQ(host_tokens[4], 200);
    SEPPIA_TEST_EQ(host_tokens[5], 201);
    SEPPIA_TEST_EQ(host_tokens[6], 202);
    SEPPIA_TEST_EQ(staged_trees[0].tokens[0], 100);
    SEPPIA_TEST_EQ(staged_trees[0].tokens[1], 111);
    SEPPIA_TEST_EQ(staged_trees[1].num_nodes, 3);
    SEPPIA_TEST_EQ(staged_trees[1].tokens[0], 200);
    SEPPIA_TEST_EQ(staged_trees[1].tokens[1], 201);
    SEPPIA_TEST_EQ(staged_trees[1].tokens[2], 202);
}

void test_mtp_kv_scratch_probe_tokens_complete() {
    for (int cap : {0, 1, 7, 16, 64, 128}) {
        std::vector<int> seen;
        for (int n : mtp_kv_scratch_probe_tokens(cap)) seen.push_back(n);
        SEPPIA_TEST_EQ(static_cast<int>(seen.size()), cap);
        for (int i = 0; i < cap; ++i) {
            SEPPIA_TEST_EQ(seen[static_cast<std::size_t>(i)], i + 1);
        }
    }
}

void test_suffix_hybrid_drafter_unified() {
    draft::Settings settings{};
    HybridConfig hcfg{};
    hcfg.use_cost_bypass = true;

    SuffixHybridDrafter<HostMockDrafter> hybrid("test hybrid", "seppia.test.hybrid.v1", hcfg,
                                                settings, 256, 0);
    SEPPIA_TEST_CHECK(hybrid.kind() == draft::Kind::hybrid);
    SEPPIA_TEST_CHECK(hybrid.display_name() == "test hybrid");

    const std::array<int32_t, 12> prompt{1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
    hybrid.note_prompt(prompt, nullptr, 0, nullptr);
    const draft::Proposal p = hybrid.propose(1, 12, 0.0f, 42ULL, nullptr);
    SEPPIA_TEST_CHECK(p.host_count > 0);
    SEPPIA_TEST_EQ(hybrid.inner().override_calls, 1);
}

void test_forced_mode_with_draft_tokens() {
    {
        const std::array<int32_t, 4> req_toks{10, 20, 30, 99};
        const std::array<int32_t, 5> forced{10, 20, 30, 40, 50};
        VerifyStepOutcome out{};
        SEPPIA_TEST_CHECK(match_forced_draft(req_toks, 3, forced, 1, out));
        SEPPIA_TEST_EQ(out.accepted, 2);
        SEPPIA_TEST_EQ(out.next_token, 40);
        SEPPIA_TEST_CHECK(out.emitted_filled);
        SEPPIA_TEST_EQ(out.emitted[0], 20);
        SEPPIA_TEST_EQ(out.emitted[1], 30);
        SEPPIA_TEST_EQ(out.emitted[2], 40);
    }
    {
        const std::array<int32_t, 4> req_toks{10, 20, 30, 40};
        const std::array<int32_t, 3> forced{10, 20, 30};
        VerifyStepOutcome out{};
        SEPPIA_TEST_CHECK(!match_forced_draft(req_toks, 3, forced, 1, out));
        SEPPIA_TEST_EQ(out.accepted, 2);
        SEPPIA_TEST_EQ(out.emitted[0], 20);
        SEPPIA_TEST_EQ(out.emitted[1], 30);
    }
}

}  // namespace
}  // namespace seppia

int main() {
    seppia::test_after_round_exact_once_per_non_terminal_round();
    seppia::test_forced_token_prefill_and_before_round_order();
    seppia::test_snap_mega_rollback_and_truncation();
    seppia::test_tree_meta_ema_and_two_pass_cascade();
    seppia::test_cancel_token_unwinds_cleanly();
    seppia::test_pending_commits_two_bank_folding();
    seppia::test_batch_step_plan_and_packed_draft_inputs();
    seppia::test_mtp_kv_scratch_probe_tokens_complete();
    seppia::test_suffix_hybrid_drafter_unified();
    seppia::test_forced_mode_with_draft_tokens();
    return 0;
}
