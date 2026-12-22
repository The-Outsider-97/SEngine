#pragma once
#include "world.hpp"
#include <map>
namespace se {
// Stateless evaluation of the SGEO v1/v2 joint and keyframe subset.
// Transforms compose after each node's static local matrix, in SGEO order.
enum class Property { translation, angle, quaternion, scale, visibility, joint };
enum class Blend { step, linear, cubic, slerp };
enum class Playback { once, reverse, loop, pingpong };
enum class JointKind { fixed, revolute, prismatic };
using Value = std::array<double, 4>;
struct Key {
  double time = 0;
  Value value{}, in{}, out{};
};
struct Track {
  int node = -1;
  Property property = Property::translation;
  Blend blend = Blend::linear;
  Vec axis{0, 0, 1};
  std::vector<Key> keys;
  // A zero span clamps to the end keys. Otherwise the track only writes
  // inside [start, start + repeat * span / speed].
  double start = 0, speed = 1, span = 0;
  int repeat = 1;
  Playback playback = Playback::once;
};
struct Joint {
  int node = -1;
  JointKind kind = JointKind::fixed;
  Vec axis{0, 0, 1};
  double lower = 0, upper = 0, value = 0;
};
struct Node {
  int parent = -1;
  Matrix local{};
};
struct RigPose {
  std::vector<Matrix> world;
  std::vector<bool> visible;
  std::vector<double> joints;
};
class Rig {
  std::vector<Node> nodes;
  std::vector<Joint> joints;
  std::vector<Track> tracks;
  std::vector<int> order, joint_of;

public:
  Rig(std::vector<Node>, std::vector<Joint>, std::vector<Track>);
  // Overrides replace a joint's sampled value, keyed by node index.
  RigPose evaluate(double time, const std::map<int, double> &overrides = {}) const;
};
} // namespace se
