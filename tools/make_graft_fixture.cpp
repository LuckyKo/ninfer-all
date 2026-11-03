// Writes a direct_kv graft container (container.bin + container.json) so the
// slot-drain-insufficient test scenario can run against a real artifact.
//
//   ninfer-make-graft-fixture <artifact.ninfer> <output_container.bin> [n_slots]
//
// The container is a safetensors file (u64-LE header length + JSON header +
// zero-filled payload) with a .json sidecar next to it carrying the graft
// geometry. Values are all zero: only shapes and KV accounting matter.

#include "artifact/reader.h"
#include "models/load_options.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::qwen3_5;
using Json = nlohmann::json;

std::string mixer_kind_name(MixerKind kind) {
    return kind == MixerKind::FullAttention ? "full_attention" : "linear_attention";
}

std::uint64_t tensor_bytes(const std::vector<std::uint64_t>& shape, std::uint32_t elem_size) {
    std::uint64_t bytes = 1;
    for (const auto dim : shape) { bytes *= dim; }
    return bytes * elem_size;
}

void write_u64_le(std::ofstream& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) { out.put(static_cast<char>((value >> (i * 8)) & 0xFF)); }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <artifact.ninfer> <output_container.bin> [n_slots]\n", argv[0]);
        return 2;
    }

    const std::string artifact_path = argv[1];
    const std::string output_bin    = argv[2];
    const std::uint64_t n_slots    = argc > 3 ? std::stoull(argv[3]) : 256;

    try {
        artifact::Reader reader(artifact_path);
        const models::LoadOptions options{};
        const Config config = parse_config(reader.directory(), options);
        const TextConfig& text = config.text;

        if (!text.attention || !text.gdn) {
            std::fprintf(stderr, "model is not a hybrid attention/GDN model\n");
            return 1;
        }
        const AttentionConfig& attn = *text.attention;
        const GdnConfig& gdn        = *text.gdn;
        const std::uint64_t full_layers   = text.full_attention_layers;
        const std::uint64_t linear_layers = text.linear_attention_layers;

        const std::vector<std::uint64_t> kv_shape{full_layers, n_slots,
                                                  attn.num_key_value_heads, attn.head_dim};
        const std::vector<std::uint64_t> conv_shape{linear_layers, gdn.conv_channels(),
                                                    gdn.linear_conv_kernel_dim};
        const std::vector<std::uint64_t> rec_shape{linear_layers, gdn.linear_num_value_heads,
                                                   gdn.linear_key_head_dim, gdn.linear_value_head_dim};

        const std::uint64_t k_bytes    = tensor_bytes(kv_shape, 2);
        const std::uint64_t v_bytes    = tensor_bytes(kv_shape, 2);
        const std::uint64_t conv_bytes = tensor_bytes(conv_shape, 2);
        const std::uint64_t rec_bytes  = tensor_bytes(rec_shape, 4);
        const std::uint64_t total_bytes = k_bytes + v_bytes + conv_bytes + rec_bytes;

        std::vector<std::uint8_t> payload(total_bytes, 0);

        const std::uint64_t k_off    = 0;
        const std::uint64_t v_off    = k_bytes;
        const std::uint64_t conv_off = k_bytes + v_bytes;
        const std::uint64_t rec_off  = k_bytes + v_bytes + conv_bytes;

        Json header;
        header["k"]    = {{"dtype", "BF16"}, {"shape", kv_shape},
                          {"data_offsets", {k_off, k_off + k_bytes}}};
        header["v"]    = {{"dtype", "BF16"}, {"shape", kv_shape},
                          {"data_offsets", {v_off, v_off + v_bytes}}};
        header["conv"] = {{"dtype", "BF16"}, {"shape", conv_shape},
                          {"data_offsets", {conv_off, conv_off + conv_bytes}}};
        header["rec"]  = {{"dtype", "F32"}, {"shape", rec_shape},
                          {"data_offsets", {rec_off, rec_off + rec_bytes}}};

        const std::string header_json = header.dump();

        const auto out_dir = std::filesystem::path(output_bin).parent_path();
        if (!out_dir.empty()) { std::filesystem::create_directories(out_dir); }

        {
            std::ofstream bin(output_bin, std::ios::binary);
            if (!bin) {
                std::fprintf(stderr, "cannot open %s for writing\n", output_bin.c_str());
                return 1;
            }
            write_u64_le(bin, static_cast<std::uint64_t>(header_json.size()));
            bin.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
            bin.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(total_bytes));
        }

        const std::string sha256 = frontend::sha256_hex(frontend::sha256(payload));

        Json sidecar;
        sidecar["format_version"] = 1;
        Json layer_types_json = Json::array();
        for (const auto kind : text.layer_types) { layer_types_json.push_back(mixer_kind_name(kind)); }
        sidecar["layer_types"]   = std::move(layer_types_json);
        sidecar["n_layers"]      = text.layer_types.size();
        sidecar["n_attn_layers"] = text.full_attention_layers;
        sidecar["kind"]          = "direct_kv";
        sidecar["n_slots"]       = n_slots;
        sidecar["n_kv_heads"]    = attn.num_key_value_heads;
        sidecar["head_dim"]      = attn.head_dim;
        sidecar["conv_dim"]      = gdn.conv_channels();
        sidecar["conv_k"]        = gdn.linear_conv_kernel_dim;
        sidecar["rec_shape"]     = {gdn.linear_num_value_heads, gdn.linear_key_head_dim,
                                    gdn.linear_value_head_dim};
        sidecar["sha256"]        = sha256;

        const auto sidecar_path = std::filesystem::path(output_bin).replace_extension(".json");
        {
            std::ofstream out(sidecar_path, std::ios::binary);
            if (!out) {
                std::fprintf(stderr, "cannot open %s for writing\n",
                             sidecar_path.string().c_str());
                return 1;
            }
            out << sidecar.dump(2) << "\n";
        }

        std::printf("wrote %s (%llu bytes)\n", output_bin.c_str(),
                    static_cast<unsigned long long>(8 + header_json.size() + total_bytes));
        std::printf("wrote %s\n", sidecar_path.string().c_str());
        std::printf("sha256: %s\n", sha256.c_str());

        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
