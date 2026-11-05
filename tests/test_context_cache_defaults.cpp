#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "runtime/engine/model_instance.h"

#include "core/paged_kv_cache.h"

#include <iostream>
#include <optional>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// Oracle for the Host RAM budget split. Every expectation below is computed by hand from the
// resolver's contract: one StateImage per retained position (2 + A per private owner plus one per
// shared entry), a state footprint capped at half the budget, extra anchors bought with the
// headroom under that cap at one image per private owner each, and a usefulness ceiling of
// pages(capacity) / pages(buyback tokens) - 2 where one image buys back
// state_image_bytes / host_kv_group_bytes page groups of re-prefill.
//
// The unit costs are round numbers on purpose: one image is 1 MiB and one Main page group is
// 256 KiB, so the image is exactly four page groups, buyback tokens are 4 * 64 = 256, and one page
// group is 4 logical pages. Nothing here mirrors the implementation's expression; the values are
// the arithmetic a reader can repeat.
constexpr std::uint64_t kImageBytes = 1ULL << 20; // 1 MiB per Host StateImage.
constexpr std::uint64_t kGroupBytes = 1ULL << 18; // 256 KiB per Main Host KV page group.
constexpr std::uint64_t kMiB        = 1ULL << 20;

ninfer::ContextCacheOptions budgeted(std::size_t budget_mib, std::uint32_t private_capacity,
                                     std::uint32_t shared_capacity, std::uint32_t configured,
                                     bool automatic_anchors = true) {
    ninfer::ContextCacheOptions cache;
    cache.automatic_long_anchors            = automatic_anchors;
    cache.host_cache_budget_bytes           = static_cast<std::size_t>(budget_mib * kMiB);
    cache.max_private_continuations         = private_capacity;
    cache.max_shared_prefixes               = shared_capacity;
    cache.max_long_anchors_per_continuation = configured;
    return cache;
}

void resolve(ninfer::ContextCacheOptions& cache, std::uint32_t capacity) {
    ninfer::models::qwen3_5::detail::resolve_host_cache_budget(
        cache, *cache.max_private_continuations, *cache.max_shared_prefixes, capacity, kImageBytes,
        kGroupBytes);
}

int check_split(const ninfer::ContextCacheOptions& cache, std::uint32_t anchors,
                std::uint32_t state_slots, std::uint64_t host_kv_mib, const char* message) {
    const std::uint64_t host_kv = cache.host_kv_capacity_bytes;
    if (*cache.max_long_anchors_per_continuation == anchors &&
        cache.host_state_slots == state_slots && host_kv == host_kv_mib * kMiB) {
        return 0;
    }
    std::cerr << message << ": anchors " << *cache.max_long_anchors_per_continuation << " (want "
              << anchors << "), state slots " << cache.host_state_slots << " (want " << state_slots
              << "), host KV " << host_kv << " B (want " << host_kv_mib << " MiB)\n";
    return 1;
}

} // namespace

int main() {
    using ninfer::EngineOptions;
    using ninfer::kMaximumPreparedPromptCacheCandidatesPerRequest;
    using ninfer::runtime::normalize_engine_options;

    int failures = 0;

    // A single request can materialize up to kMaximumPreparedPromptCacheCandidatesPerRequest
    // distinct shared-prefix candidates on its own: four explicit markers plus the engine's
    // tool/leading-instruction/full-prompt automatic candidates. The default
    // Engine-wide shared catalog must be able to hold at least one request's own candidates even
    // at the smallest concurrency, or ordinary DefaultAutomatic-evidence traffic starts losing
    // cache hits to its own prior turns as soon as the catalog fills.
    for (const std::uint32_t concurrency : {1U, 2U, 8U}) {
        EngineOptions options;
        options.max_concurrency = concurrency;
        const EngineOptions normalized = normalize_engine_options(options);
        const std::uint32_t default_shared_prefixes = *normalized.context_cache.max_shared_prefixes;
        failures += check(
            default_shared_prefixes >=
                static_cast<std::uint32_t>(kMaximumPreparedPromptCacheCandidatesPerRequest),
            "default shared-prefix catalog capacity is smaller than one request's own candidate ceiling");
        failures += check(default_shared_prefixes >= concurrency,
                          "default shared-prefix catalog capacity did not cover active concurrency");
    }

    // An explicit override is still respected verbatim, including a deliberately small value.
    {
        EngineOptions options;
        options.max_concurrency               = 1;
        options.context_cache.max_shared_prefixes = 1;
        const EngineOptions normalized = normalize_engine_options(options);
        failures += check(*normalized.context_cache.max_shared_prefixes == 1,
                          "explicit max_shared_prefixes override was not preserved");
    }

    // A scoring Engine keeps no context cache, and its sharing choice stays resolved: the
    // families that keep whole state images read it when they start.
    {
        EngineOptions options;
        options.purpose                          = ninfer::EnginePurpose::CausalScoring;
        options.context_cache.host_cache_sharing = true;
        const EngineOptions normalized           = normalize_engine_options(options);
        failures += check(!normalized.context_cache.enabled,
                          "a scoring Engine kept its context cache");
        failures += check(normalized.context_cache.host_cache_sharing.has_value() &&
                              !*normalized.context_cache.host_cache_sharing,
                          "a scoring Engine left host cache sharing unresolved");
    }

    // A disabled context cache still normalizes to a root-only zero capacity.
    {
        EngineOptions options;
        options.max_concurrency        = 1;
        options.context_cache.enabled  = false;
        const EngineOptions normalized = normalize_engine_options(options);
        failures += check(*normalized.context_cache.max_shared_prefixes == 0,
                          "disabled context cache did not normalize shared-prefix capacity to zero");
        failures += check(!normalized.context_cache.endpoint_anchors,
                          "disabled context cache kept endpoint anchors");
    }

    // Endpoint anchors are a default of the checkpoint catalog. They need long-anchor capacity,
    // and the hybrid prefix cache, which keeps no long anchors, turns them off rather than
    // refusing the default.
    {
        EngineOptions options;
        options.max_concurrency = 1;
        failures += check(normalize_engine_options(options).context_cache.endpoint_anchors,
                          "the default catalog did not keep endpoint anchors");
        options.context_cache.max_long_anchors_per_continuation = 0;
        failures += check(!normalize_engine_options(options).context_cache.endpoint_anchors,
                          "endpoint anchors stayed on without long-anchor capacity");
        EngineOptions hybrid;
        hybrid.max_concurrency    = 1;
        hybrid.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        failures += check(!normalize_engine_options(hybrid).context_cache.endpoint_anchors,
                          "the hybrid prefix cache kept endpoint anchors");
    }

    // A comfortable budget buys anchors. 64 MiB halves to a 32 MiB state cap; the mandatory
    // 2 + 4 per owner plus 7 shared is 19 images = 19 MiB, leaving 13 images of headroom = 6 extra
    // anchors per owner, so A = 4 + 6 = 10 and the pool holds (2 + 10) * 2 + 7 = 31 images. The
    // usefulness ceiling at 32768 tokens is 512 pages / 4 pages per 256 tokens - 2 = 126, far
    // above the budget's 10, so the budget binds.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 7, 4);
        resolve(cache, 32768);
        failures += check_split(cache, 10, 31, 33, "comfortable budget did not buy anchors");
    }

    // The half-budget cap is respected exactly when no shared entry competes with the per-owner
    // images: 64 MiB / 2 is exactly (2 + 14) * 2 images of 1 MiB.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 0, 4);
        resolve(cache, 32768);
        failures += check_split(cache, 14, 32, 32,
                                "budget-funded anchors did not fill the state cap exactly");
    }

    // A budget that exactly covers the mandatory inventory buys nothing extra and still starts.
    {
        ninfer::ContextCacheOptions cache = budgeted(38, 2, 7, 4);
        resolve(cache, 32768);
        failures += check_split(cache, 4, 19, 19,
                                "boundary budget did not keep the configured anchor count");
    }

    // A budget below the mandatory inventory falls back to the configured count and rejects, so
    // the caller reports the real shortfall instead of an inventory the budget never funded.
    {
        bool rejected                     = false;
        ninfer::ContextCacheOptions cache = budgeted(37, 2, 7, 4);
        try {
            resolve(cache, 32768);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an undersized budget did not reject the checkpoint inventory");
    }

    // An explicitly disabled anchor count stays disabled: the frontend anchors nothing, so extra
    // anchors would only pin images nothing creates. The 11 images of endpoint, rewrite and shared
    // inventory fit the 12 MiB half-budget and Host KV takes the rest.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 7, 0);
        resolve(cache, 32768);
        failures += check_split(cache, 0, 11, 53, "an explicitly disabled anchor count was grown");
    }

    // Without automatic anchoring only client markers create anchors, so the budget keeps the
    // configured count: (2 + 2) * 2 + 7 = 15 images, Host KV the other 49 MiB.
    {
        ninfer::ContextCacheOptions cache = budgeted(64, 2, 7, 2, false);
        resolve(cache, 32768);
        failures +=
            check_split(cache, 2, 15, 49, "the budget grew anchors that no automatic grid creates");
    }

    // The payoff ceiling binds before the budget: at 4096 tokens the logical space holds
    // 64 / 4 - 2 = 14 useful anchors, so a 256 MiB budget stops there and the rest stays Host KV.
    {
        ninfer::ContextCacheOptions cache = budgeted(256, 2, 7, 4);
        resolve(cache, 4096);
        failures +=
            check_split(cache, 14, 39, 217, "the anchor payoff ceiling did not bound the budget");
    }

    // The ceiling never lowers a count the caller configured, even one above it.
    {
        ninfer::ContextCacheOptions cache = budgeted(256, 2, 7, 20);
        resolve(cache, 4096);
        failures +=
            check_split(cache, 20, 51, 205, "the anchor payoff ceiling lowered a configured count");
    }

    // The production nvidia deployment shape: 52,000 MiB budget with the real int8 page-group
    // (2,162,688 B) and DFlash2 StateImage (195,897,344 B) unit costs, at --max-concurrency 2
    // (4 private continuations, 7 shared prefixes) and 240,000-token capacity. Hand oracle: the
    // half budget is 27,262,976,000 B; the mandatory inventory at 4 anchors is 31 images =
    // 6,072,817,664 B, leaving 108 images of headroom = 27 extra anchors, so A = 31. The payoff
    // ceiling is pages(240000) / pages(5760 buyback tokens) - 2 = 3750 / 90 - 2 = 39, so the
    // budget binds. The pool holds (2 + 31) * 4 + 7 = 139 images = 27,229,730,816 B of state,
    // and Host KV gets 52000 * 2^20 - that = 27,296,221,184 B.
    {
        ninfer::ContextCacheOptions cache;
        cache.host_cache_budget_bytes           = static_cast<std::size_t>(52000ULL * kMiB);
        cache.max_private_continuations         = 4;
        cache.max_shared_prefixes               = 7;
        cache.max_long_anchors_per_continuation = 4;
        cache.automatic_long_anchors            = true;
        ninfer::models::qwen3_5::detail::resolve_host_cache_budget(
            cache, *cache.max_private_continuations, *cache.max_shared_prefixes, 240000,
            195897344ULL, 2162688ULL);
        failures += check(
            *cache.max_long_anchors_per_continuation == 31 && cache.host_state_slots == 139 &&
                cache.host_kv_capacity_bytes == 27296221184ULL,
            "production budget did not resolve to the hand-computed 31 anchors / 139 images / "
            "27,296,221,184 B Host KV split");
    }

    // Hybrid mode derives every tuning value from the rest of the configuration. With the default
    // Host tier (8 GiB) at concurrency 2 and a 2048-token chunk: one resident snapshot per lane
    // plus a staging slot and a spare one = 4, which may yield to the KV capacity, 8 taps, ladder max(4096, 2 * 2048) = 4096 and
    // minimum gap max(1024, 2048) = 2048. The Legacy catalogs and Host pools are empty.
    {
        EngineOptions options;
        options.max_concurrency                = 2;
        options.prefill_chunk                  = 2048;
        options.context_cache.mode             = ninfer::ContextCacheMode::Hybrid;
        const EngineOptions normalized         = normalize_engine_options(options);
        const ninfer::ContextCacheOptions& out = normalized.context_cache;
        failures +=
            check(out.host_cache_budget_bytes == ninfer::kDefaultHybridHostCacheBytes &&
                      out.hybrid.device_snapshot_slots == 4U && out.device_state_slots == 4U &&
                      out.hybrid.fit_device_snapshot_slots &&
                      out.hybrid.max_new_taps == 8U && out.hybrid.tap_ladder_tokens == 4096U &&
                      out.hybrid.tap_min_gap_tokens == 2048U && out.host_state_slots == 0 &&
                      out.host_kv_capacity_bytes == 0 && out.max_private_continuations == 2U &&
                      out.max_shared_prefixes == 0U && out.max_long_anchors_per_continuation == 0U,
                  "hybrid defaults did not derive from concurrency, chunk and Host tier");
    }

    // Without a Host tier Device slots are the only snapshot storage: the same two spare slots and
    // a two-tap budget. A large chunk coarsens the ladder: max(4096, 2 * 8192) and
    // max(1024, 8192).
    {
        EngineOptions options;
        options.max_concurrency                       = 8;
        options.prefill_chunk                         = 8192;
        options.context_cache.mode                    = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.host_cache_budget_bytes = 0;
        const ninfer::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures +=
            check(out.host_cache_budget_bytes == 0U && out.hybrid.device_snapshot_slots == 10U &&
                      out.hybrid.max_new_taps == 2U && out.hybrid.tap_ladder_tokens == 16384U &&
                      out.hybrid.tap_min_gap_tokens == 8192U,
                  "Device-only hybrid defaults are wrong");
    }

    // Explicit hybrid overrides are kept verbatim, and a given slot count does not yield.
    {
        EngineOptions options;
        options.max_concurrency                            = 4;
        options.context_cache.mode                         = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.hybrid.device_snapshot_slots = 12;
        options.context_cache.hybrid.max_new_taps          = 3;
        options.context_cache.hybrid.tap_ladder_tokens     = 8192;
        options.context_cache.hybrid.tap_min_gap_tokens    = 512;
        const ninfer::ContextCacheOptions out = normalize_engine_options(options).context_cache;
        failures +=
            check(out.hybrid.device_snapshot_slots == 12U && out.device_state_slots == 12U &&
                      !out.hybrid.fit_device_snapshot_slots && out.hybrid.max_new_taps == 3U && out.hybrid.tap_ladder_tokens == 8192U &&
                      out.hybrid.tap_min_gap_tokens == 512U,
                  "explicit hybrid overrides were not preserved");
    }

    // Hybrid mode rejects Legacy capacities and out-of-range tuning.
    for (int variant = 0; variant < 4; ++variant) {
        EngineOptions options;
        options.context_cache.mode = ninfer::ContextCacheMode::Hybrid;
        if (variant == 0) { options.context_cache.device_state_slots = 2; }
        if (variant == 1) { options.context_cache.max_private_continuations = 4; }
        if (variant == 2) { options.context_cache.hybrid.device_snapshot_slots = 65; }
        if (variant == 3) { options.context_cache.hybrid.tap_min_gap_tokens = 16; }
        bool rejected = false;
        try {
            (void)normalize_engine_options(options);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "hybrid normalization accepted an invalid capacity");
    }

    // The hybrid Host budget buys whole slabs; it must hold one snapshot (image slabs + tail slab)
    // plus one block. A 2 MiB slab and a 7-slab image need 9 slabs = 18 MiB; 0 disables the tier.
    {
        ninfer::models::qwen3_5::detail::HybridHostLayout layout;
        layout.slab_bytes  = 2ULL << 20;
        layout.image_slabs = 7;
        using ninfer::models::qwen3_5::detail::hybrid_host_slabs;
        failures += check(hybrid_host_slabs(layout, 0) == 0, "a zero Host budget must disable");
        failures += check(hybrid_host_slabs(layout, 18ULL << 20) == 9U,
                          "the minimum Host budget did not buy exactly one snapshot and a block");
        failures += check(hybrid_host_slabs(layout, (21ULL << 20) - 1U) == 10U,
                          "a Host budget must buy whole slabs");
        bool rejected = false;
        try {
            (void)hybrid_host_slabs(layout, (18ULL << 20) - 1U);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "a Host budget below one snapshot was accepted");
    }

    // --- resolve_checkpoint_space ---
    {
        using ninfer::models::qwen3_5::detail::resolve_checkpoint_space;
        using ninfer::models::qwen3_5::detail::mandatory_images;

        // Synthetic values: 4 sessions, 128 tokens each, page stride 256 KiB, state image 1 MiB.
        // pages_per_session = ceil(128/64) = 2
        // total_pages = 4 * 2 = 8
        // host_kv_bytes = 8 * 256 KiB = 2 MiB
        // continuations = max(4, 2*4) = 8
        // state_slots = (2+0)*8 + 7 = 23  (A=0, S=7 default)
        // device_state_slots = active-owner-only: max_concurrency * (1 + P_owner), P_owner = 2 + anchors
        // = 4 * (1 + 2) = 12 (independent of N; checkpoints live in the host tier, not device)
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            cache.checkpoint_context  = 128;
            resolve_checkpoint_space(cache, 2048, 4,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.checkpoint_sessions && *cache.checkpoint_sessions == 4,
                              "checkpoint_sessions intent field must survive (expected 4)");
            failures += check(cache.checkpoint_context && *cache.checkpoint_context == 128,
                              "checkpoint_context intent field must survive (expected 128)");
            failures += check(cache.host_kv_capacity_bytes == (8ULL << 18),
                              "host_kv_capacity_bytes wrong (expected 2 MiB)");
            failures += check(cache.host_state_slots == 23,
                              "host_state_slots wrong (expected 23)");
            failures += check(cache.max_private_continuations == 8,
                              "max_private_continuations wrong (expected 8)");
            // New: device_state_slots = active-owner-only = max_concurrency * (1 + P_owner) = 4 * 3 = 12
            failures += check(cache.device_state_slots && *cache.device_state_slots == 12,
                              "device_state_slots not derived (expected 12)");
        }
        
        // Ceil rounding: M=129 is not a multiple of 64, so pages_per_session = ceil(129/64) = 3.
        // total_pages = 2 * 3 = 6, host_kv_bytes = 6 * 256 KiB = 1.5 MiB.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 2;
            cache.checkpoint_context  = 129;
            resolve_checkpoint_space(cache, 2048, 4,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.host_kv_capacity_bytes == (6ULL << 18),
                              "ceil rounding: 129 tokens should produce 3 pages per session");
        }
        
        // Overflow: N=64, M=120000, stride=256 KiB → pages=1875, total=120000 pages,
        // bytes = 120000 * 256 KiB = 30 GiB (fits in uint64 but not in size_t on 32-bit).
        // On 64-bit this succeeds; the checked_mul guard catches 32-bit overflow.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 64;
            cache.checkpoint_context  = 120000;
            bool threw = false;
            try {
                resolve_checkpoint_space(cache, 120000, 4,
                                         /*host_kv_group_bytes=*/1ULL << 18,
                                         /*state_image_bytes=*/1ULL << 20);
            } catch (const std::overflow_error&) { threw = true; }
            // On 64-bit the product fits, so no throw is expected; on 32-bit it would throw.
            (void)threw;
        }

        // Derived path: checkpoint_context unset → defaults to the full max_context window
        // (capacity), since checkpoints stay full-size in the host (RAM) tier. Each row is
        // {sessions, capacity, expected_ctx, expected_host_kv}; context = capacity and
        // host KV = total_pages * 256 KiB.
        struct DerivedCase {
            std::uint32_t sessions;
            std::uint32_t capacity;
            std::uint32_t expected_ctx;
            std::uint64_t expected_host_kv;
        };
        const DerivedCase derived_cases[] = {
            {4, 2048, 2048, 32ULL << 20},     // 4 sessions * 32 pages * 256 KiB = 32 MiB
            {2, 130, 130, 6ULL << 18},        // 2 sessions * 3 pages * 256 KiB = 768 KiB
            {64, 120000, 120000, 30000ULL << 20},  // 64 * 1875 pages * 256 KiB = 30000 MiB
        };
        for (const auto& c : derived_cases) {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = c.sessions;
            resolve_checkpoint_space(cache, c.capacity, 4,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.checkpoint_context && *cache.checkpoint_context == c.expected_ctx,
                              "derived checkpoint_context mismatch");
            failures += check(cache.host_kv_capacity_bytes == c.expected_host_kv,
                              "derived host_kv_capacity_bytes mismatch");
        }
        // The primary case (sessions=4) additionally pins the full host-tier invariants.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            resolve_checkpoint_space(cache, 2048, 4,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.host_state_slots == 23,
                              "derived host_state_slots wrong (expected 23)");
            failures += check(cache.max_private_continuations == 8,
                              "derived max_private_continuations wrong (expected 8)");
            failures += check(cache.device_state_slots && *cache.device_state_slots == 12,
                              "derived device_state_slots wrong (expected 12)");
        }

        // Explicit override: --host-kv-mib wins for host_kv_capacity_bytes.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            cache.checkpoint_context  = 128;
            cache.host_kv_capacity_explicit = true;
            cache.host_kv_capacity_bytes    = 4ULL << 30;
            resolve_checkpoint_space(cache, 2048, 4,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.host_kv_capacity_bytes == (4ULL << 30),
                              "explicit host_kv_capacity_bytes was overwritten");
        }

        // device_state_slots explicit: an existing value is not overwritten.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            cache.checkpoint_context  = 128;
            cache.device_state_slots  = 99;
            resolve_checkpoint_space(cache, 2048, 4,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(*cache.device_state_slots == 99,
                              "explicit device_state_slots was overwritten by derivation");
        }
        
        // N-independence: device_state_slots depends only on the ACTIVE working set
        // (max_concurrency * (1 + P_owner)), NOT on the checkpoint count N. With C=1, anchors=2,
        // P_owner = 4, active_demand = 1 * (1 + 4) = 5 for both N=4 and N=8.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            cache.max_long_anchors_per_continuation = 2;
            resolve_checkpoint_space(cache, 2048, 1,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.device_state_slots && *cache.device_state_slots == 5,
                              "device_state_slots must be N-independent (C=1, N=4, anchors=2 -> 5)");
        }
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 8;
            cache.max_long_anchors_per_continuation = 2;
            resolve_checkpoint_space(cache, 2048, 1,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.device_state_slots && *cache.device_state_slots == 5,
                              "device_state_slots must be N-independent (C=1, N=8, anchors=2 -> 5)");
        }
        // Explicit smaller --device-state-slots wins over the derived value: the explicit flag
        // guards the derivation (mirroring host_state_slots_explicit), so a smaller value is not
        // silently raised to the derived active_demand (here 1 * (1+2) = 3).
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            cache.device_state_slots  = 2;
            cache.device_state_slots_explicit = true;
            resolve_checkpoint_space(cache, 2048, 1,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            failures += check(cache.device_state_slots && *cache.device_state_slots == 2,
                              "explicit smaller device_state_slots must win (expected 2)");
        }
        // Physical-pool invariant: the device StateImage pool is max_concurrency + device_state_slots
        // (startup.cpp state_image_slots). With C=1 and the derived device_state_slots = 5, pool = 6.
        {
            ninfer::ContextCacheOptions cache;
            cache.checkpoint_sessions = 4;
            cache.max_long_anchors_per_continuation = 2;
            resolve_checkpoint_space(cache, 2048, 1,
                                     /*host_kv_group_bytes=*/1ULL << 18,
                                     /*state_image_bytes=*/1ULL << 20);
            const std::uint32_t physical_pool =
                1 + (cache.device_state_slots ? *cache.device_state_slots : 0);
            failures += check(physical_pool == 6,
                              "physical device StateImage pool must be max_concurrency + device_state_slots (expected 6)");
        }

        // mandatory_images sanity: (2 + A) * C + S
        failures += check(mandatory_images(4, 7, 0) == 15, "mandatory_images(4,7,0) != 15");
        failures += check(mandatory_images(4, 7, 2) == 23, "mandatory_images(4,7,2) != 23");
        // --- maximum_main_page_groups: the device ceiling stays C×L ---
        {
            using ninfer::models::qwen3_5::detail::maximum_main_page_groups;
            const std::uint32_t lanes = 4;
            const std::uint32_t window = 2048;
            const std::uint32_t logical_pages =
                1 + (window - 1) / static_cast<std::uint32_t>(ninfer::kPagedKVPageSize); // 32
            const std::uint64_t ceiling = lanes * logical_pages; // C×L = 128
            // (a) N > C: the ceiling is not raised to N×L (checkpoints live in the host tier).
            {
                ninfer::ContextCacheOptions cache;
                cache.checkpoint_sessions = 8;
                failures += check(maximum_main_page_groups(lanes, logical_pages, cache) == ceiling,
                                  "device ceiling must stay C×L with N > C");
            }
            // (b) N < C.
            {
                ninfer::ContextCacheOptions cache;
                cache.checkpoint_sessions = 2;
                failures += check(maximum_main_page_groups(lanes, logical_pages, cache) == ceiling,
                                  "device ceiling must stay C×L with N < C");
            }
            // (c) checkpoint_sessions unset.
            {
                ninfer::ContextCacheOptions cache;
                failures += check(maximum_main_page_groups(lanes, logical_pages, cache) == ceiling,
                                  "device ceiling must stay C×L with no checkpoint sessions");
            }
            // Hybrid mode: the derivation still fills the host fields (4 × 32 pages × 256 KiB =
            // 32 MiB); the Hybrid call site zeroes them before/after the call, which is what the
            // RAM warning's mode gate relies on.
            {
                ninfer::ContextCacheOptions cache;
                cache.mode = ninfer::ContextCacheMode::Hybrid;
                cache.checkpoint_sessions = 4;
                resolve_checkpoint_space(cache, 2048, 4,
                                         /*host_kv_group_bytes=*/1ULL << 18,
                                         /*state_image_bytes=*/1ULL << 20);
                failures += check(cache.checkpoint_context && *cache.checkpoint_context == 2048,
                                  "Hybrid derivation must set the full-window checkpoint context");
                failures += check(cache.host_kv_capacity_bytes == (32ULL << 20),
                                  "Hybrid derivation fills host KV (the call site zeroes it)");
            }

            // Regression boundary: with N > C, an explicit --kv-capacity just above C×L×64 used to
            // fit the old N×L ceiling. The ceiling is now C×L, so that capacity's page count
            // exceeds it — the exact condition under which validate_target_options throws
            // "kv_capacity is outside the usable range" (the throw needs a DeviceContext and is
            // not unit-reachable here, so the boundary it keys on is pinned directly).
            {
                ninfer::ContextCacheOptions cache;
                cache.checkpoint_sessions = 8;
                const std::uint32_t capacity =
                    lanes * window + static_cast<std::uint32_t>(ninfer::kPagedKVPageSize);
                const std::uint32_t pages =
                    1 + (capacity - 1) / static_cast<std::uint32_t>(ninfer::kPagedKVPageSize);
                failures += check(
                    pages > maximum_main_page_groups(lanes, logical_pages, cache),
                    "kv_capacity just above C×L×64 must be outside the usable range");
            }
        }
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
    }