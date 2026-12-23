#pragma once
#include "world.hpp"
#include <memory>
#include <mujoco/mujoco.h>
#include <set>
#include <tuple>
namespace se {
using Pairs = std::set<std::tuple<bool, Handle, Handle>>;
class Physics {
  std::shared_ptr<const mjModel> model; // never changes, so copies share it
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data{nullptr,
                                                         mj_deleteData};
  std::vector<int> bodies;
  std::vector<Handle> geoms;
  Pairs active;
  Config cfg;

public:
  Physics(const Scene &, Id, Config);
  // The complete solver state of another world, under a new world id. The solids are
  // not compiled again.
  Physics(const Physics &, Id);
  Snapshot observe(const Scene &, Stamp);
  void advance(const Scene &, Id, const std::vector<Force> &,
               const std::vector<Motion> &, const std::vector<Drive> &);
  std::optional<Hit> ray(Vec, Vec) const;
  std::vector<Contact> contacts() const;
  int render_probe() const;
};
} // namespace se
