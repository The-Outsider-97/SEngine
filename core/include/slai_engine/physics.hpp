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
  std::vector<int> triggers; // geoms that only notice
  std::vector<std::pair<int, double>> wings; // geoms and the factor of their force
  std::vector<Pose> frames;  // one for each live slot, those that stand still are final
  std::vector<int> movers;   // rows of `frames` that change
  Pairs active;
  Config cfg;
  bool ready = false; // positions and velocities are evaluated for the present state
  void prepare(const Scene &, Id);
  void blow();

public:
  Physics(const Scene &, Id, Config);
  // The complete solver state of another world, under a new world id with its scene. The
  // solids are not compiled again.
  Physics(const Physics &, const Scene &, Id);
  void rename(Snapshot &) const; // the same poses, in this world
  Snapshot observe(const Scene &, Stamp);
  void advance(const Scene &, Id, const std::vector<Force> &,
               const std::vector<Motion> &, const std::vector<Drive> &);
  std::optional<Hit> ray(Vec, Vec) const;
  std::vector<Contact> contacts() const;
  int render_probe() const;
};
} // namespace se
