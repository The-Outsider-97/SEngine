#pragma once
#include "world.hpp"
namespace se {
// Read-only interpolation of uniformly scaled world transforms, in slot order.
std::vector<Matrix> interpolate(const Snapshot &, const Snapshot &,
                                double alpha);
} // namespace se
