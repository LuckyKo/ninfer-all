// A model split into pipeline stages must generate exactly what the same model does on one device.
//
// The layers run the same kernels on the same data whichever device holds them, so greedy output is
// an exact oracle: any difference is a wrong-stage weight, a stale control tensor, a KV plane read
// from the wrong copy of the block table, a boundary transfer that lost or reordered bytes, or a
// forward pass that raced its own staging. Each configuration below is compared byte for byte with
// the single-device run.
//
// By default every stage shares device 0, so a pointer into "another stage's" memory still works and
// that cannot see a wrong-device access. What it does cover is everything else about the stage path,
// including the pinned-host protocol (forced, since same-device stages would otherwise take a
// device-to-device shortcut), CUDA graph capture across stages, and prefill that spans several
// chunks, which the stages run overlapped: the next chunk starts on the first stage while the later
// stages still run the ones before it.
//
// On a machine with several GPUs, NINFER_TEST_DEVICE_IDS=0,1 puts stage i on the i-th listed device
// (wrapping around), which is the check the aliased run cannot make. Two settings adapt it to a
// pair of cards that cannot hold the model alone:
//   NINFER_TEST_SPLIT_INVARIANCE=1  compare every row with the first row instead of one device
//   NINFER_TEST_MAX_STAGES=2        skip rows with more stages than that
//
// NINFER_TEST_GRAFT=<container.bin> also loads that prompt graft and compares a grafted chat request
// across the rows. A direct_kv graft's K/V and Gated DeltaNet state are written at startup onto the
// rank that owns each layer, so a wrong shard, local layer index or block-table replica shows here.
//
// Speculative rows run for each backend the artifact carries: MTP, and the DFlash or DFlash2
// drafter, whose feature taps sit on several stages and cross to rank 0 after each pass. The uneven
// split is NINFER_TEST_STAGE_LAYERS (20,44 by default, for a 64-layer model; 8,32 suits the
// 40-layer 35B-A3B).
//
// With a Vision artifact, the Vision rows (plain and MTP) also generate from an image prompt whose
// merged tokens span two prefill chunks: the tower and the embedding scatter run on the first device
// and each stage's attention reads the three-row multimodal RoPE positions it received.

#include "guarded_main.h"
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Configuration {
    std::string label;
    std::vector<int> devices;
    std::vector<std::uint32_t> stage_layers;
    bool cuda_graph   = true;
    bool force_staged = false;
    // Speculative decoding. Its output is not the same as ordinary decoding's (verification
    // evaluates several columns at once), so it is compared with the same backend on one device,
    // not with the plain reference.
    ninfer::SpeculativeBackend speculative = ninfer::SpeculativeBackend::None;
    // Vision on: an image prompt runs too, its tower on the first device and its multimodal RoPE
    // positions crossing every stage boundary.
    bool vision = false;
    // Prefill chunk width, and optional micro-chunking of each chunk into passes of that many
    // columns so the two pipeline stages overlap (0 = off). The defaults keep every existing run
    // at a 512-column chunk with no micro-chunking.
    std::uint32_t prefill_chunk             = 512;
    std::uint32_t prefill_microchunk_tokens = 0;
};

const char* backend_name(ninfer::SpeculativeBackend backend) {
    switch (backend) {
    case ninfer::SpeculativeBackend::None:
        return "plain";
    case ninfer::SpeculativeBackend::Mtp:
        return "MTP";
    case ninfer::SpeculativeBackend::DFlash:
        return "DFlash";
    case ninfer::SpeculativeBackend::DFlash2:
        return "DFlash2";
    }
    return "unknown";
}

// A comma-separated list of integers.
std::vector<std::uint32_t> parse_list(const std::string& text) {
    std::vector<std::uint32_t> out;
    std::istringstream list{text};
    for (std::string item; std::getline(list, item, ',');) {
        out.push_back(static_cast<std::uint32_t>(std::stoul(item)));
    }
    return out;
}

// Stage i of a configuration sits on the i-th id of NINFER_TEST_DEVICE_IDS, wrapping around; without
// the variable every stage is on device 0.
std::vector<int> stage_devices(const std::vector<int>& requested) {
    const char* ids = std::getenv("NINFER_TEST_DEVICE_IDS");
    if (ids == nullptr || *ids == '\0' || requested.empty()) { return requested; }
    std::vector<int> available;
    for (const std::uint32_t id : parse_list(ids)) { available.push_back(static_cast<int>(id)); }
    if (available.empty()) { return requested; }
    std::vector<int> out;
    for (std::size_t stage = 0; stage < requested.size(); ++stage) {
        out.push_back(available[stage % available.size()]);
    }
    return out;
}

bool flag(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

constexpr std::uint32_t kContext = 4608;

ninfer::EngineOptions engine_options(const char* artifact, const Configuration& configuration) {
    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.max_context     = kContext;
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(2 * kContext);
    options.prefill_chunk             = configuration.prefill_chunk;
    options.prefill_microchunk_tokens = configuration.prefill_microchunk_tokens;
    options.max_concurrency = 2;
    options.kv_cache      = ninfer::KvCacheStorage::Int8Group64;
    options.cuda_graph_mode =
        configuration.cuda_graph ? ninfer::CudaGraphMode::On : ninfer::CudaGraphMode::Off;
    options.speculative.backend = configuration.speculative;
    if (configuration.speculative == ninfer::SpeculativeBackend::Mtp) {
        options.speculative.draft_tokens = 3;
    } else if (configuration.speculative != ninfer::SpeculativeBackend::None) {
        options.speculative.draft_tokens = 7;
    }
    options.devices               = stage_devices(configuration.devices);
    options.enable_vision         = configuration.vision;
    options.stage_layers          = configuration.stage_layers;
    if (const char* graft = std::getenv("NINFER_TEST_GRAFT"); graft != nullptr && *graft != '\0') {
        options.grafts.push_back(ninfer::GraftSource{.name = "g", .path = graft});
    }
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t outputs, bool reuse = false, bool with_logprobs = false) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.logprobs                = with_logprobs;
    options.stop.include_model_defaults       = false;
    return options;
}

// Token ids inside the vocabulary and not special. 4,000 of them is eight prefill chunks of 512
// with a partial last one: more than the chunks that overlap over three stages, so each stage's
// buffers are used again, the stage loop runs for every chunk shape and the KV grows across them.
std::vector<ninfer::TokenId> long_prompt(std::uint32_t step = 37) {
    std::vector<ninfer::TokenId> prompt;
    prompt.push_back(248045);
    for (std::uint32_t index = 0; index < 4000; ++index) {
        prompt.push_back(static_cast<ninfer::TokenId>(1000 + (index * step) % 5000U));
    }
    return prompt;
}

std::vector<ninfer::TokenId> short_prompt() { return {248045, 846, 198, 5834, 248046, 198}; }

// A 768 x 768 gradient: its merged Vision tokens outnumber a 512-column prefill chunk, so the image
// spans a chunk boundary.
std::vector<std::uint8_t> gradient_ppm() {
    constexpr int kSide = 768;
    std::vector<std::uint8_t> ppm;
    const std::string header = "P6\n768 768\n255\n";
    ppm.insert(ppm.end(), header.begin(), header.end());
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            ppm.push_back(static_cast<std::uint8_t>(x / 3));
            ppm.push_back(static_cast<std::uint8_t>(y / 3));
            ppm.push_back(static_cast<std::uint8_t>((x + y) / 6));
        }
    }
    return ppm;
}

ninfer::PromptInput image_prompt() {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "gradient.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "Describe the image.", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

struct Outputs {
    std::vector<ninfer::TokenId> short_run;
    std::vector<ninfer::TokenId> long_run;
    // A continuation of the long prompt, which the context cache serves in part from the first run:
    // its state and KV come back from the cache, on whichever devices hold them.
    std::vector<ninfer::TokenId> continued_run;
    std::uint32_t reused_tokens = 0;
    // The first token and its log probability of two other long prompts that enter together, whose
    // chunks take turns over the stages.
    std::vector<ninfer::TokenId> pair_run;
    std::vector<float> pair_logprobs;
    // A chat request selecting NINFER_TEST_GRAFT; empty without it.
    std::vector<ninfer::TokenId> graft_run;
    // The image prompt's tokens, with Vision on; empty otherwise.
    std::vector<ninfer::TokenId> vision_run;
    std::uint32_t vision_prompt_tokens = 0;
    // The long run's per-token log probabilities and the ids they belong to, on the rows that asked
    // for them. Sampling is unaffected by asking; these are the same distribution read as numbers
    // instead of as argmax. Records exist per content token, so the ids are what aligns two runs.
    std::vector<float> long_logprobs;
    std::vector<ninfer::TokenId> long_record_ids;
    // The head's top-k distribution at the first generated token, i.e. over the last prompt pass. A
    // one-token run never decodes, so this is the prefill's output read directly.
    std::vector<float> head_values;
    std::vector<ninfer::TokenId> head_ids;
};

// Where a run first diverges from the reference it was compared against. Every mismatch report in
// this test prints the same line, only with a different label.
void report_first_diff(const std::vector<ninfer::TokenId>& want, const std::vector<ninfer::TokenId>& got,
                       const char* label = "") {
    std::size_t first = 0;
    while (first < want.size() && first < got.size() && want[first] == got[first]) { ++first; }
    std::cerr << "  " << label << "first difference at token " << first << '\n';
}

// Where two runs first disagree in the numbers the sampler chose from, rather than in the tokens it
// chose from them. Only records that name the same token are compared; past the point where the two
// runs generate different text there is nothing left to compare.
void report_logprob_drift(const Outputs& want, const Outputs& got, const char* label) {
    const std::size_t count = want.long_logprobs.size() < got.long_logprobs.size()
                                  ? want.long_logprobs.size()
                                  : got.long_logprobs.size();
    if (count == 0) {
        std::cout << "  " << label << " logprobs unavailable\n";
        return;
    }
    std::size_t aligned = 0;
    std::size_t first   = count;
    while (aligned < count && want.long_record_ids[aligned] == got.long_record_ids[aligned]) {
        if (first == count && want.long_logprobs[aligned] != got.long_logprobs[aligned]) {
            first = aligned;
        }
        ++aligned;
    }
    std::cout << "  " << label << " " << aligned << " records name the same token; ";
    if (first == count) {
        std::cout << "their log probabilities are bit-identical\n";
        return;
    }
    std::cout << "first numeric drift at record " << first << " (" << want.long_logprobs[first]
              << " vs " << got.long_logprobs[first] << ")\n";
}

// The head's top-k distribution at the first generated token, compared bit for bit. That token is
// sampled from the last prompt pass, so two runs that processed the prompt to the same state print
// the same numbers here, and a difference localizes the drift to the prompt pass, not to decoding.
void report_head(const Outputs& want, const Outputs& got, const char* label) {
    if (want.head_values.empty() || got.head_values.empty()) {
        std::cout << "  " << label << " head distribution unavailable\n";
        return;
    }
    const std::size_t count =
        want.head_values.size() < got.head_values.size() ? want.head_values.size() : got.head_values.size();
    std::size_t first = 0;
    while (first < count && want.head_ids[first] == got.head_ids[first] &&
           want.head_values[first] == got.head_values[first]) {
        ++first;
    }
    if (first == count) {
        std::cout << "  " << label << " head distribution bit-identical over " << count
                  << " ranks\n";
        return;
    }
    std::cout << "  " << label << " head distribution DIFFERS at rank " << first << " (id "
              << want.head_ids[first] << " " << want.head_values[first] << " vs id "
              << got.head_ids[first] << " " << got.head_values[first] << ")\n";
}

Outputs generate(const char* artifact, const Configuration& configuration, bool logprobs = false) {
#ifdef _WIN32
    _putenv_s("NINFER_FORCE_STAGED_LINKS", configuration.force_staged ? "1" : "0");
#else
    setenv("NINFER_FORCE_STAGED_LINKS", configuration.force_staged ? "1" : "0", 1);
#endif
    std::cout << "running: " << configuration.label << std::endl;
    ninfer::Engine engine(engine_options(artifact, configuration));
    Outputs out;
    out.short_run = engine.generate(engine.prepare_tokens(short_prompt()), greedy(24)).generated_token_ids;
    const ninfer::GenerationResult long_result =
        engine.generate(engine.prepare_tokens(long_prompt()), greedy(24, true, logprobs));
    out.long_run = long_result.generated_token_ids;
    for (const ninfer::TokenLogprob& record : long_result.content_logprobs) {
        out.long_logprobs.push_back(record.logprob);
        out.long_record_ids.push_back(record.id);
    }

    std::vector<ninfer::TokenId> continuation = long_prompt();
    continuation.insert(continuation.end(), out.long_run.begin(), out.long_run.end());
    continuation.push_back(198);
    const ninfer::GenerationResult continued =
        engine.generate(engine.prepare_tokens(std::move(continuation)), greedy(8, true));
    out.continued_run = continued.generated_token_ids;
    out.reused_tokens = continued.reused_prompt_tokens;

    std::vector<ninfer::GenerationSubmission> pair;
    for (const std::uint32_t step : {41U, 43U}) {
        ninfer::RequestOptions options = greedy(1);
        options.execution.logprobs     = true;
        // A log probability comes with every token of the output text: a special token is one only
        // with these.
        options.output.raw                     = true;
        options.output.preserve_special_tokens = true;
        pair.push_back({.prompt = engine.prepare_tokens(long_prompt(step)), .options = options});
    }
    for (ninfer::GenerationHandle& handle : engine.submit_group(std::move(pair))) {
        const ninfer::GenerationResult result = handle.wait();
        out.pair_run.push_back(result.generated_token_ids.at(0));
        out.pair_logprobs.push_back(result.content_logprobs.at(0).logprob);
    }

    if (configuration.vision) {
        const ninfer::GenerationResult image =
            engine.generate(engine.prepare(image_prompt()), greedy(24));
        if (!image.prompt.has_media) {
            throw std::runtime_error("the image prompt carried no media");
        }
        out.vision_run           = image.generated_token_ids;
        out.vision_prompt_tokens = image.prompt.prompt_tokens;
    }

    const char* graft = std::getenv("NINFER_TEST_GRAFT");
    if (graft != nullptr && *graft != '\0') {
        ninfer::PromptInput input;
        input.messages.push_back(ninfer::ChatMessage{
            .role = ninfer::ChatRole::User, .parts = {ninfer::MessagePart{.text = "Who are you?"}}});
        input.options.graft = "g";
        out.graft_run =
            engine.generate(engine.prepare(std::move(input)), greedy(24)).generated_token_ids;
    }
    // Last, so this extra prompt pass cannot perturb anything above it. One token, no prefix reuse,
    // no decode step: whatever the head prints here is the prompt pass's own output.
    if (logprobs) {
        const ninfer::GenerationResult head =
            engine.generate(engine.prepare_tokens(long_prompt()), greedy(1, false, true));
        for (const ninfer::TokenLogprob& record : head.content_logprobs) {
            out.head_values.assign(record.top_values.begin(), record.top_values.end());
            out.head_ids.assign(record.top_ids.begin(), record.top_ids.end());
            break;
        }
    }
    return out;
}

int run() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }

    const bool split_invariance = flag("NINFER_TEST_SPLIT_INVARIANCE");
    const char* max_stages_text = std::getenv("NINFER_TEST_MAX_STAGES");
    const std::size_t max_stages =
        max_stages_text != nullptr ? static_cast<std::size_t>(std::atoi(max_stages_text)) : 64;
    // One card cannot always hold the model. Then the first row is the reference, and what is
    // checked is that where the layers are cut does not change the output.
    const Outputs reference =
        generate(artifact, split_invariance
                               ? Configuration{.label = "two stages, graphs", .devices = {0, 0}}
                               : Configuration{.label = "single device", .devices = {}});
    if (reference.short_run.size() != 24 || reference.long_run.size() != 24 ||
        reference.continued_run.size() != 8 || reference.reused_tokens == 0) {
        std::cerr << "the single-device reference did not generate its tokens or reuse its prefix\n";
        return 1;
    }
    const char* graft = std::getenv("NINFER_TEST_GRAFT");
    if (graft != nullptr && *graft != '\0' && reference.graft_run.size() != 24) {
        std::cerr << "the reference did not generate the grafted request's tokens\n";
        return 1;
    }
    // A speculative backend needs a model that carries its weights; the rows of a backend the
    // artifact lacks are skipped.
    using ninfer::SpeculativeBackend;
    std::map<std::pair<SpeculativeBackend, bool>, Outputs> references;
    references.emplace(std::pair{SpeculativeBackend::None, false}, reference);
    // A row of a backend the artifact lacks, or of Vision without a tower, is skipped.
    const auto add_reference = [&](SpeculativeBackend backend, bool vision) {
        const std::string name =
            std::string(backend_name(backend)) + (vision ? ", Vision" : "");
        try {
            references.emplace(
                std::pair{backend, vision},
                generate(artifact, split_invariance
                                       ? Configuration{.label       = "two stages, " + name,
                                                       .devices     = {0, 0},
                                                       .speculative = backend,
                                                       .vision      = vision}
                                       : Configuration{.label       = "single device, " + name,
                                                       .devices     = {},
                                                       .speculative = backend,
                                                       .vision      = vision}));
        } catch (const std::exception& error) {
            std::cout << name << " rows skipped: " << error.what() << '\n';
        }
    };
    for (const SpeculativeBackend backend :
         {SpeculativeBackend::Mtp, SpeculativeBackend::DFlash, SpeculativeBackend::DFlash2}) {
        add_reference(backend, false);
    }
    add_reference(SpeculativeBackend::None, true);
    add_reference(SpeculativeBackend::Mtp, true);

    const char* uneven_text = std::getenv("NINFER_TEST_STAGE_LAYERS");
    const std::vector<std::uint32_t> uneven =
        parse_list(uneven_text != nullptr && *uneven_text != '\0' ? uneven_text : "20,44");
    std::vector<Configuration> configurations = {
        {.label = "two stages, graphs", .devices = {0, 0}},
        {.label = "two stages, eager", .devices = {0, 0}, .cuda_graph = false},
        {.label = "two stages, staged transport", .devices = {0, 0}, .force_staged = true},
        {.label = "three stages", .devices = {0, 0, 0}},
        // Uneven counts: the split must not change what the model computes.
        {.label = "two stages, uneven layers", .devices = {0, 0}, .stage_layers = uneven},
        {.label = "two stages, MTP", .devices = {0, 0}, .speculative = SpeculativeBackend::Mtp},
        {.label       = "three stages, MTP, eager",
         .devices     = {0, 0, 0},
         .cuda_graph  = false,
         .speculative = SpeculativeBackend::Mtp},
    };
    // The drafter's taps fall on more than one stage of these splits, so a pass sends features from
    // the later stages while stage 0's are captured on rank 0 directly.
    for (const SpeculativeBackend backend :
         {SpeculativeBackend::DFlash, SpeculativeBackend::DFlash2}) {
        const std::string name = backend_name(backend);
        configurations.push_back(
            {.label = "two stages, " + name, .devices = {0, 0}, .speculative = backend});
        configurations.push_back({.label        = "two stages, " + name + ", staged transport",
                                  .devices      = {0, 0},
                                  .force_staged = true,
                                  .speculative  = backend});
        configurations.push_back({.label       = "three stages, " + name + ", eager",
                                  .devices     = {0, 0, 0},
                                  .cuda_graph  = false,
                                  .speculative = backend});
        configurations.push_back({.label        = "two stages, " + name + ", uneven layers",
                                  .devices      = {0, 0},
                                  .stage_layers = uneven,
                                  .speculative  = backend});
    }
    // Vision: the tower and the image's embedding scatter stay on the first device; every stage's
    // attention reads the three-row multimodal RoPE positions from the control block.
    configurations.push_back({.label = "two stages, Vision", .devices = {0, 0}, .vision = true});
    configurations.push_back({.label        = "two stages, Vision, staged transport",
                              .devices      = {0, 0},
                              .force_staged = true,
                              .vision       = true});
    configurations.push_back({.label      = "three stages, Vision, eager",
                              .devices    = {0, 0, 0},
                              .cuda_graph = false,
                              .vision     = true});
    configurations.push_back({.label        = "two stages, Vision, uneven layers",
                              .devices      = {0, 0},
                              .stage_layers = uneven,
                              .vision       = true});
    configurations.push_back({.label       = "two stages, Vision, MTP",
                              .devices     = {0, 0},
                              .speculative = SpeculativeBackend::Mtp,
                              .vision      = true});

    int failures = 0;
    for (const Configuration& configuration : configurations) {
        const auto found = references.find({configuration.speculative, configuration.vision});
        if (found == references.end()) { continue; }
        if (configuration.devices.size() > max_stages) { continue; }
        const Outputs& expected = found->second;
        const Outputs outputs   = generate(artifact, configuration);
        const bool short_ok     = outputs.short_run == expected.short_run;
        const bool long_ok      = outputs.long_run == expected.long_run;
        const bool cache_ok     = outputs.continued_run == expected.continued_run &&
                              outputs.reused_tokens == expected.reused_tokens;
        const bool pair_ok = outputs.pair_run == expected.pair_run &&
                             outputs.pair_logprobs == expected.pair_logprobs;
        const bool graft_ok     = outputs.graft_run == expected.graft_run;
        const bool vision_ok    = outputs.vision_run == expected.vision_run &&
                               outputs.vision_prompt_tokens == expected.vision_prompt_tokens;
        std::cout << configuration.label << ": short " << (short_ok ? "identical" : "DIFFERS")
                  << ", long " << (long_ok ? "identical" : "DIFFERS") << ", prefix reuse ("
                  << outputs.reused_tokens << " tokens) " << (cache_ok ? "identical" : "DIFFERS")
                  << ", two at once " << (pair_ok ? "identical" : "DIFFERS");
        if (!expected.graft_run.empty()) {
            std::cout << ", graft " << (graft_ok ? "identical" : "DIFFERS");
        }
        if (!expected.vision_run.empty()) {
            std::cout << ", image (" << outputs.vision_prompt_tokens << " prompt tokens) "
                      << (vision_ok ? "identical" : "DIFFERS");
        }
        std::cout << '\n';
        if (!pair_ok) { ++failures; }
        if (!vision_ok) {
            ++failures;
            report_first_diff(expected.vision_run, outputs.vision_run, "image: ");
            continue;
        }
        if (!graft_ok && short_ok && long_ok && cache_ok) {
            ++failures;
            report_first_diff(expected.graft_run, outputs.graft_run, "graft: ");
        } else if (!short_ok || !long_ok || !cache_ok) {
            ++failures;
            const auto& want = short_ok ? expected.long_run : expected.short_run;
            const auto& got  = short_ok ? outputs.long_run : outputs.short_run;
            report_first_diff(want, got);
        }
    }
    // Micro-chunking a prefill chunk into passes of prefill_microchunk_tokens columns overlaps the
    // two pipeline stages. It must not change a single byte, so the same two-stage split at a 1024
    // column chunk is run twice, with micro-chunking off and on (512 is the smallest value that
    // keeps the linear kernels' column schedule; smaller values change it deliberately and are not
    // byte-identical), and the two greedy runs are compared byte for byte. The speculative backends
    // are included because they are the paths the deferral touches: the MTP residual is delivered
    // once per chunk instead of per pass, and the drafter's taps accumulate across passes.
    for (const SpeculativeBackend backend :
         {SpeculativeBackend::None, SpeculativeBackend::Mtp, SpeculativeBackend::DFlash2}) {
        const Configuration off{.label        = "micro-chunk off, " + std::string(backend_name(backend)),
                                .devices      = {0, 0},
                                .stage_layers = uneven,
                                .speculative  = backend,
                                .prefill_chunk = 1024};
        const Configuration on{.label        = "micro-chunk 512, " + std::string(backend_name(backend)),
                               .devices      = {0, 0},
                               .stage_layers = uneven,
                               .speculative  = backend,
                               .prefill_chunk = 1024,
                               .prefill_microchunk_tokens = 512};
        const bool plain = backend == SpeculativeBackend::None;
        Outputs baseline;
        Outputs micro;
        try {
            baseline = generate(artifact, off, true);
            micro    = generate(artifact, on, true);
        } catch (const std::exception& error) {
            // A row that throws is a failure, not a skip: the exception is the defect the row exists
            // to catch, and a green exit that never ran it is worse than a red one that did.
            ++failures;
            std::cout << on.label << " row FAILED: " << error.what() << '\n';
            continue;
        }
        const bool short_ok = micro.short_run == baseline.short_run;
        const bool long_ok  = micro.long_run == baseline.long_run;
        std::cout << on.label << ": short " << (short_ok ? "identical" : "DIFFERS")
                  << ", long " << (long_ok ? "identical" : "DIFFERS") << '\n';
        if (!short_ok || !long_ok) {
            ++failures;
            const auto& want = short_ok ? baseline.long_run : baseline.short_run;
            const auto& got  = short_ok ? micro.long_run : micro.short_run;
            report_first_diff(want, got, "micro-chunk: ");
        }
        // A row whose tokens match but whose head numbers do not has not preserved the prompt pass;
        // it has only been lucky about which argmaxes the drift was large enough to flip.
        report_logprob_drift(baseline, micro, "micro-chunk 512 vs micro-chunk off:");
        report_head(baseline, micro, "micro-chunk 512 vs micro-chunk off:");
        if (!plain) { continue; }
        // Separates a defect in the pass machinery from the width the passes run at. A 1301 token
        // prompt at chunk 1024 with 512-column micro-chunks runs the pass widths 512, 512, 277; at
        // chunk 512 with micro-chunking off it runs exactly those widths as three native chunks. If
        // the two agree, the passes compute what the engine already computes at that width, and the
        // difference against the 1024-column baseline is the width the kernels were asked for.
        const Configuration narrow{.label         = "chunk 512, plain",
                                   .devices       = {0, 0},
                                   .stage_layers  = uneven,
                                   .prefill_chunk = 512};
        // The same units and the same plan as the row above, only split: the pass width is the one
        // variable left, so a difference here is the width and nothing else.
        const Configuration halved{.label         = "chunk 512 + micro 256, plain",
                                   .devices       = {0, 0},
                                   .stage_layers  = uneven,
                                   .prefill_chunk = 512,
                                   .prefill_microchunk_tokens = 256};
        Outputs native;
        Outputs split;
        try {
            native = generate(artifact, narrow, true);
            split  = generate(artifact, halved, true);
        } catch (const std::exception& error) {
            ++failures;
            std::cout << "chunk 512 rows FAILED: " << error.what() << '\n';
            continue;
        }
        std::cout << "micro-chunk 512 vs chunk 512 (identical pass widths): "
                  << (micro.long_run == native.long_run ? "identical" : "DIFFERS") << '\n';
        std::cout << "chunk 512 vs chunk 1024, both unsplit: "
                  << (native.long_run == baseline.long_run ? "identical" : "DIFFERS") << '\n';
        std::cout << "chunk 512 vs chunk 512 split at 256 (same units, narrower passes): "
                  << (split.long_run == native.long_run ? "identical" : "DIFFERS") << '\n';
        report_first_diff(baseline.long_run, native.long_run, "chunk 512 vs chunk 1024: ");
        report_first_diff(micro.long_run, native.long_run, "micro-chunk 512 vs chunk 512: ");
        report_first_diff(native.long_run, split.long_run, "chunk 512 vs chunk 512 split 256: ");
        report_logprob_drift(baseline, native, "chunk 512 vs chunk 1024:");
        report_logprob_drift(micro, native, "micro-chunk 512 vs chunk 512:");
        report_logprob_drift(native, split, "chunk 512 vs chunk 512 split 256:");
        report_head(baseline, micro, "head, chunk 1024 unsplit vs split 512:");
        report_head(baseline, native, "head, chunk 1024 vs chunk 512, both unsplit:");
        report_head(native, split, "head, chunk 512 unsplit vs split 256:");
    }
    return failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
