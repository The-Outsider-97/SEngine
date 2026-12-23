#include "slai_engine/serialization.hpp"
#include <bit>
#include <limits>
namespace se {
std::vector<std::uint8_t> encode_frame(const Snapshot &s) {
  static_assert(std::numeric_limits<double>::is_iec559);
  std::vector<std::uint8_t> out{'S', 'E', 'F', 1};
  auto integer = [&](Id n) {
    for (int i = 0; i < 8; i++) {
      out.push_back(static_cast<std::uint8_t>(n));
      n >>= 8;
    }
  };
  auto real = [&](double n) { integer(std::bit_cast<Id>(n)); };
  for (auto n : {s.stamp.world, s.stamp.run, s.stamp.tick, s.stamp.revision})
    integer(n);
  integer(s.poses.size());
  for (auto &p : s.poses) {
    integer(p.id.slot);
    integer(p.id.generation);
    auto &e = *p.component;
    for (auto *str :
         {&e.source, &e.object, &e.instance, &e.asset, &e.material}) {
      integer(str->size());
      out.insert(out.end(), str->begin(), str->end());
    }
    for (auto x : p.world)
      real(x);
    for (auto x : p.velocity)
      real(x);
    real(p.angle);
    real(e.camera_fov);
    real(e.light_lumens);
  }
  return out;
}
} // namespace se
