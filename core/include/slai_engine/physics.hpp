#pragma once
#include "world.hpp"
#include <memory>
#include <mujoco/mujoco.h>
#include <set>
#include <tuple>
namespace se {
using Pairs = std::set<std::tuple<bool, Handle, Handle>>;
class Physics {
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model{nullptr,
                                                            mj_deleteModel};
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data{nullptr,
                                                         mj_deleteData};
  std::vector<int> bodies;
  std::vector<Handle> geoms;
  Pairs active;
  Config cfg;

public:
  Physics(const Scene &, Id, Config);
  // The complete solver state of another world, under a new world id.
  Physics(const Physics &, Id);
  Snapshot observe(const Scene &, Stamp);
  void advance(const Scene &, Id, const std::vector<Force> &,
               const std::vector<Motion> &, const std::vector<Drive> &);
  std::optional<Hit> ray(Vec, Vec) const;
  int render_probe() const;
};
} // namespace se
