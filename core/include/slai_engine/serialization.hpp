#pragma once
#include "world.hpp"
namespace se {
// Versioned little-endian observation stream for render/asset consumers.
// Contains no native addresses, solver state or executable input.
std::vector<std::uint8_t> encode_frame(const Snapshot &);
} // namespace se
