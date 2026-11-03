#pragma once

#include <stdexcept>
#include <string>

namespace ninfer::runtime {

// Thrown by a model's restore_continuation when the session snapshot does not fit the
// free device-KV pool (KV pages, continuation catalog, or state images). The Engine's
// restore path catches this to trigger a full drain and retry.
class CapacityShortfall final : public std::invalid_argument {
public:
    explicit CapacityShortfall(std::string message)
        : std::invalid_argument(std::move(message)) {}
};

} // namespace ninfer::runtime
