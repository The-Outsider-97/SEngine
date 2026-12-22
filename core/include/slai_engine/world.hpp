#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace se {
using Id = std::uint64_t;
using Vec = std::array<double, 3>;
using Matrix = std::array<double, 16>;
struct Error : std::runtime_error {
  using runtime_error::runtime_error;
};
struct Conflict : Error {
  using Error::Error;
};
struct Handle {
  Id world = 0, slot = 0, generation = 0;
  auto operator<=>(const Handle &) const = default;
};
struct Stamp {
  Id world, run, tick, revision;
  bool operator==(const Stamp &) const = default;
};
// Shared across scene edits, snapshots and cloned worlds. No mutable Python views.
struct StaticMesh {
  std::vector<Vec> positions, face_normals;
  std::vector<std::array<std::uint32_t, 3>> triangles;
  std::vector<std::array<double, 2>> uv;
  std::string material_json;
};
struct Entity {
  std::shared_ptr<const StaticMesh> mesh;
  std::string source, asset, instance, object, material;
  std::optional<Handle> parent;
  Vec position{}, rotation{};
  double scale = 1;
  double camera_fov = 0, light_lumens = 0;
  std::string shape = "none";
  std::vector<Vec> hull;
  Vec size{.1, .1, .1};
  double mass = 0, friction = .8, restitution = 0;
  // A slide moves along `axis`, a hinge turns about it. A weld is a rigid part of
  // its parent. A joint without a collider carries its welded children.
  bool trigger = false, hinge = false, slide = false, weld = false,
       kinematic = false;
  Vec anchor{}, axis{0, 1, 0};
  // Joint range in radians or metres. Without `lower` it is plus or minus `limit`.
  // `angle` is the joint value at tick 0.
  double limit = 1, angle = 0;
  std::optional<double> lower;
  double damping = 0; // passive, N m s/rad or N s/m
  // A spring pulls the joint to `rest`, in N m/rad or N/m. `armature` is the inertia of
  // the drive itself, in kg m^2 or kg. It keeps strong servos on light parts stable.
  double stiffness = 0, rest = 0, armature = 0;
  // A wing: moving air gives it drag and lift as an ellipsoid, times this factor. Other
  // solids get the drag of their box when the world has air.
  double wing = 0;
  std::vector<std::string> exclude; // instances that this body never touches
  bool joint() const { return hinge || slide; }
  bool moves() const { return mass || kinematic || joint(); }
  double low() const { return lower ? *lower : -limit; }
};
struct Slot {
  Id generation = 1;
  std::optional<Entity> entity;
};
using Scene = std::vector<Slot>;
struct Edit {
  std::optional<Handle> target;
  std::optional<Entity> value;
};
struct Pose {
  Handle id;
  std::shared_ptr<const Entity> component; // shared by all snapshots of a world
  Matrix local, world;
  Vec velocity{}, spin{}; // m/s and rad/s in world axes
  // Joint value, its rate and the drive effort of the last substep, in rad and N m
  // for a hinge, in m and N for a slide. `inertia` is what the joint moves at this pose.
  double angle = 0, rate = 0, effort = 0, inertia = 0; // read as one row by Python
};
struct Event {
  std::string kind;
  Handle a, b;
  Id tick;
};
// Measured at the tick boundary. Depth is the deepest contact overlap in metres.
struct Stats {
  int contacts = 0;
  double depth = 0, kinetic = 0, potential = 0;
};
struct Snapshot {
  Stamp stamp;
  std::vector<Pose> poses;
  std::vector<Event> events;
  Stats stats{};
};
struct Config {
  double dt = 1. / 60;
  int substeps = 4;
  Id seed = 0;
  Vec gravity{0, 0, -9.81};
  // Air in kg/m^3 and Pa s, and its motion in m/s. No air by default.
  double density = 0, viscosity = 0;
  Vec wind{};
  // Exact friction cones, stiffer against sliding, and implicit damping. Bodies at rest
  // on a slope stay there. Off by default: earlier recordings repeat only without it.
  bool grip = false;
};
// Constant during a tick, at the centre of mass. With `own` in the axes of the body,
// which turn with it, otherwise in world axes.
struct Force {
  Handle body;
  Vec newtons;
  Vec torque{};
  bool own = false;
};
// Rigid world pose for a kinematic body at the end of the next tick.
struct Motion {
  Handle body;
  Matrix world;
};
// Servo on a joint, evaluated every substep. The effort cancels bias forces,
// follows the target and never exceeds `torque`.
struct Drive {
  Handle body;
  double target = 0, stiffness = 0, damping = 0, torque = 0;
};
inline constexpr Id slot_budget = 512;
struct Hit {
  Handle body;
  double distance;
};
// One contact point at the tick boundary. `normal` points from `a` to `b`, `force` is
// what `a` exerts on `b`, in world axes and newtons.
struct Contact {
  Vec point, normal, force; // read as one row by Python
  Handle a, b;
};
const Entity &lookup(const Scene &, Id, Handle);
void validate(const Scene &, Id);
Matrix local(const Entity &);
Matrix compose(const Matrix &, const Matrix &);
} // namespace se
