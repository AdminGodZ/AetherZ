#include "engine/nnue/network.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace aetherz::nnue {
namespace {

void assign_error(std::string* error, std::string message)
{
    if (error != nullptr) {
        *error = std::move(message);
    }
}

// sum of clamp(x, 0, QA)^2 * w over the hidden layer. One product is at most
// 255^2 * 2^15 < 2^31, so it fits int32; the sum is kept unsigned so that it
// wraps like Bullet's i32 reference instead of overflowing.
std::uint32_t screlu_dot(const std::int16_t* accumulator, const std::int16_t* weights)
{
    std::uint32_t sum = 0;
    for (int index = 0; index < hidden_size; ++index) {
        const std::int32_t value = std::clamp<std::int32_t>(accumulator[index], 0, qa);
        sum += static_cast<std::uint32_t>(value * value * weights[index]);
    }
    return sum;
}

// Same result with fewer widening multiplies: value * weight stays within
// int16 when |weight| <= 128, which holds for nets trained with Bullet's
// default weight clipping (1.98 * QB).
std::uint32_t screlu_dot_small_weights(const std::int16_t* accumulator, const std::int16_t* weights)
{
    constexpr std::int16_t low = 0;
    constexpr std::int16_t high = qa;
    std::uint32_t sum = 0;
    for (int index = 0; index < hidden_size; ++index) {
        const std::int16_t value = std::clamp(accumulator[index], low, high);
        const auto product = static_cast<std::int16_t>(value * weights[index]);
        sum += static_cast<std::uint32_t>(product * value);
    }
    return sum;
}

// Decode explicitly so the little-endian file also loads on big-endian hosts.
std::unique_ptr<Network> decode(std::span<const unsigned char> bytes, bool bucketed)
{
    std::size_t offset = bucketed ? bucketed_header.size() : 0;
    const auto next = [&] {
        const auto value = static_cast<std::uint16_t>(bytes[offset] | (bytes[offset + 1] << 8));
        offset += 2;
        return static_cast<std::int16_t>(value);
    };

    auto network = std::make_unique<Network>();
    network->bucketed = bucketed;
    network->feature_weights.resize(bucketed ? input_size * king_buckets : input_size);
    for (Accumulator& column : network->feature_weights) {
        for (std::int16_t& weight : column.values) {
            weight = next();
        }
    }
    for (std::int16_t& bias : network->feature_bias.values) {
        bias = next();
    }
    const int outputs = bucketed ? output_buckets : 1;
    network->small_output_weights = true;
    for (int bucket = 0; bucket < outputs; ++bucket) {
        for (auto& weight : network->output_weights[bucket]) {
            weight = next();
            if (std::abs(weight) > 128) {
                network->small_output_weights = false;
            }
        }
    }
    for (int bucket = 0; bucket < outputs; ++bucket) {
        network->output_bias[bucket] = next();
    }
    return network;
}

} // namespace

int Network::evaluate(const Accumulator& us, const Accumulator& them, int bucket) const
{
    const std::int16_t* us_weights = output_weights[bucket].data();
    const std::int16_t* them_weights = output_weights[bucket].data() + hidden_size;
    const std::uint32_t sum = small_output_weights
        ? screlu_dot_small_weights(us.values.data(), us_weights) + screlu_dot_small_weights(them.values.data(), them_weights)
        : screlu_dot(us.values.data(), us_weights) + screlu_dot(them.values.data(), them_weights);

    // Integer division truncates towards zero, as in Bullet's reference.
    std::int64_t output = static_cast<std::int32_t>(sum) / qa;
    output += output_bias[bucket];
    output *= eval_scale;
    output /= qa * qb;
    return static_cast<int>(output);
}

std::unique_ptr<Network> load_network(std::string_view path_view, std::string* error)
{
    const std::string path{path_view};
    std::ifstream input{path, std::ios::binary | std::ios::ate};
    if (!input) {
        assign_error(error, "could not open " + path);
        return nullptr;
    }

    const auto end = input.tellg();
    if (end < 0) {
        assign_error(error, "could not read " + path);
        return nullptr;
    }
    const auto size = static_cast<std::size_t>(end);
    if (size > bucketed_file_size + max_file_padding) {
        assign_error(error, path + " is too large for a network with " + std::to_string(hidden_size) + " hidden neurons");
        return nullptr;
    }

    std::vector<unsigned char> bytes(size);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        assign_error(error, "could not read " + path);
        return nullptr;
    }
    return parse_network(bytes, path, error);
}

std::unique_ptr<Network> parse_network(std::span<const unsigned char> bytes, std::string_view name, std::string* error)
{
    const bool bucketed = bytes.size() >= bucketed_header.size()
        && std::ranges::equal(bytes.first(bucketed_header.size()), bucketed_header);
    const auto expected = bucketed ? bucketed_file_size : network_file_size;
    if (bytes.size() < expected || bytes.size() - expected > max_file_padding) {
        std::string message = std::string{name} + " is " + std::to_string(bytes.size()) + " bytes, but "
            + (bucketed ? "AZNNUE01" : "Chess768") + " with " + std::to_string(hidden_size)
            + " hidden neurons needs " + std::to_string(expected) + " bytes plus at most 63 bytes of padding";
        const std::size_t fixed = bucketed ? bucketed_header.size() + 2 * output_buckets : 2;
        const std::size_t stride = (expected - fixed) / hidden_size;
        if (bytes.size() > fixed) {
            const std::size_t width = (bytes.size() - fixed) / stride;
            if (width > 0 && width % 16 == 0 && (bytes.size() - fixed) % stride <= max_file_padding) {
                message += ". This file looks like a network with " + std::to_string(width) + " hidden neurons";
            }
        }
        assign_error(error, std::move(message));
        return nullptr;
    }
    return decode(bytes, bucketed);
}

} // namespace aetherz::nnue
