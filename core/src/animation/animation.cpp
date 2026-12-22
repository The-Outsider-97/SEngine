#include "slai_engine/animation.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
namespace se {
namespace {
constexpr size_t node_budget = 512, joint_budget = 256, key_budget = 100000;
int width(Property p) {
  switch (p) {
  case Property::translation:
  case Property::scale:
    return 3;
  case Property::quaternion:
    return 4;
  default:
    return 1;
  }
}
Matrix identity() {
  Matrix m{};
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}
double norm(const double *v, int n) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += v[i] * v[i];
  return std::sqrt(s);
}
Matrix rotation(const Vec &axis, double angle) {
  double n = norm(axis.data(), 3);
  double x = axis[0] / n, y = axis[1] / n, z = axis[2] / n;
  double c = std::cos(angle), s = std::sin(angle), k = 1 - c;
  return {c + x * x * k, x * y * k - z * s, x * z * k + y * s, 0,
          y * x * k + z * s, c + y * y * k, y * z * k - x * s, 0,
          z * x * k - y * s, z * y * k + x * s, c + z * z * k, 0,
          0, 0, 0, 1};
}
Value unit(Value q) {
  double n = norm(q.data(), 4);
  if (n < 1e-15)
    throw Error("zero quaternion");
  for (auto &x : q)
    x /= n;
  return q;
}
Matrix rotation(const Value &value) {
  auto [w, x, y, z] = unit(value);
  return {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0,
          2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0,
          2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0,
          0, 0, 0, 1};
}
Value slerp(Value a, Value b, double t) {
  a = unit(a);
  b = unit(b);
  double dot = 0;
  for (int i = 0; i < 4; i++)
    dot += a[i] * b[i];
  if (dot < 0) {
    dot = -dot;
    for (auto &x : b)
      x = -x;
  }
  double u = 1 - t, v = t;
  if (dot <= .9995) {
    double theta = std::acos(std::min(1., dot));
    u = std::sin(u * theta) / std::sin(theta);
    v = std::sin(v * theta) / std::sin(theta);
  }
  for (int i = 0; i < 4; i++)
    a[i] = u * a[i] + v * b[i];
  return unit(a);
}
Value sample(const Track &track, double time) {
  auto &keys = track.keys;
  if (time <= keys.front().time)
    return keys.front().value;
  if (time >= keys.back().time)
    return keys.back().value;
  auto next = std::upper_bound(keys.begin(), keys.end(), time,
                               [](double t, const Key &k) { return t < k.time; });
  auto &b = *next, &a = *(next - 1);
  if (track.blend == Blend::step)
    return a.value;
  double dt = b.time - a.time, t = (time - a.time) / dt;
  if (track.blend == Blend::slerp)
    return slerp(a.value, b.value, t);
  Value out{};
  for (int i = 0; i < width(track.property); i++) {
    if (track.blend == Blend::linear) {
      out[i] = a.value[i] + (b.value[i] - a.value[i]) * t;
      continue;
    }
    double t2 = t * t, t3 = t2 * t;
    out[i] = (2 * t3 - 3 * t2 + 1) * a.value[i] + (t3 - 2 * t2 + t) * dt * a.out[i] +
             (-2 * t3 + 3 * t2) * b.value[i] + (t3 - t2) * dt * b.in[i];
  }
  return out;
}
std::optional<double> local_time(const Track &track, double time) {
  if (!track.span)
    return time;
  double t = (time - track.start) * track.speed;
  if (t < 0 || t > track.span * track.repeat)
    return {};
  if (track.playback == Playback::reverse)
    return track.span - t;
  if (track.playback == Playback::once)
    return t;
  int cycle = std::min(int(t / track.span), track.repeat - 1);
  t -= cycle * track.span;
  return track.playback == Playback::pingpong && cycle % 2 ? track.span - t : t;
}
} // namespace
Rig::Rig(std::vector<Node> n, std::vector<Joint> j, std::vector<Track> t)
    : nodes(std::move(n)), joints(std::move(j)), tracks(std::move(t)),
      joint_of(nodes.size(), -1) {
  int count = int(nodes.size());
  if (nodes.size() > node_budget || joints.size() > joint_budget ||
      tracks.size() > 4096)
    throw Error("rig budget");
  auto target = [&](int node) {
    if (node < 0 || node >= count)
      throw Error("invalid rig target");
  };
  std::vector<int> state(count, 0);
  for (int i = 0; i < count; i++) {
    for (double x : nodes[i].local)
      if (!(std::abs(x) <= 1e6))
        throw Error("invalid rig transform");
    std::vector<int> chain;
    for (int k = i; k >= 0 && state[k] != 2; k = nodes[k].parent) {
      if (state[k] == 1 || chain.size() > 64)
        throw Error("cycle or hierarchy depth");
      state[k] = 1;
      chain.push_back(k);
      if (nodes[k].parent >= count)
        throw Error("invalid rig target");
    }
    for (auto k = chain.rbegin(); k != chain.rend(); ++k) {
      state[*k] = 2;
      order.push_back(*k);
    }
  }
  for (size_t i = 0; i < joints.size(); i++) {
    auto &v = joints[i];
    target(v.node);
    if (joint_of[v.node] >= 0)
      throw Error("duplicate joint");
    joint_of[v.node] = int(i);
    if (v.kind != JointKind::fixed &&
        !(norm(v.axis.data(), 3) >= 1e-12 && v.lower <= v.value &&
          v.value <= v.upper && std::abs(v.lower) <= 1e9 &&
          std::abs(v.upper) <= 1e9))
      throw Error("invalid joint limits or axis");
  }
  size_t total = 0;
  for (auto &v : tracks) {
    target(v.node);
    total += v.keys.size();
    bool typed = v.property == Property::quaternion
                     ? v.blend == Blend::step || v.blend == Blend::slerp
                 : v.property == Property::visibility ? v.blend == Blend::step
                                                      : v.blend != Blend::slerp;
    if (v.keys.empty() || total > key_budget || !typed || !(v.speed > 0) ||
        !(v.span >= 0) || v.repeat < 1 || v.repeat > 1024 || !(v.start >= 0) ||
        norm(v.axis.data(), 3) < 1e-12)
      throw Error("invalid animation track");
    if (v.property == Property::joint &&
        (joint_of[v.node] < 0 || joints[joint_of[v.node]].kind == JointKind::fixed))
      throw Error("track requires a movable joint");
    double previous = -1;
    for (auto &k : v.keys) {
      if (!(k.time > previous && k.time <= 1e9))
        throw Error("keys must increase in time");
      previous = k.time;
      for (auto &a : {k.value, k.in, k.out})
        for (double x : a)
          if (!(std::abs(x) <= 1e9))
            throw Error("invalid key value");
    }
  }
}
RigPose Rig::evaluate(double time, const std::map<int, double> &overrides) const {
  if (!(time >= 0 && time <= 1e9))
    throw Error("invalid evaluation time");
  struct Channels {
    std::optional<Value> value[6];
    Vec axis{};
  };
  std::vector<Channels> channels(nodes.size());
  for (auto &track : tracks)
    if (auto t = local_time(track, time)) {
      auto &c = channels[track.node];
      c.value[int(track.property)] = sample(track, *t);
      if (track.property == Property::angle)
        c.axis = track.axis;
    }
  RigPose out;
  out.world.resize(nodes.size());
  out.visible.resize(nodes.size());
  out.joints.resize(joints.size());
  for (auto &[node, value] : overrides)
    if (node < 0 || node >= int(nodes.size()) || joint_of[node] < 0 ||
        joints[joint_of[node]].kind == JointKind::fixed)
      throw Error("invalid joint override");
  for (int i : order) {
    auto &c = channels[i];
    auto at = [&](Property p) -> const std::optional<Value> & { return c.value[int(p)]; };
    Matrix m = nodes[i].local;
    auto shift = [](double x, double y, double z) {
      Matrix t = identity();
      t[3] = x;
      t[7] = y;
      t[11] = z;
      return t;
    };
    if (auto &v = at(Property::translation))
      m = compose(m, shift((*v)[0], (*v)[1], (*v)[2]));
    if (auto &v = at(Property::angle))
      m = compose(m, rotation(c.axis, (*v)[0]));
    if (auto &v = at(Property::quaternion))
      m = compose(m, rotation(*v));
    if (auto &v = at(Property::scale)) {
      Matrix s = identity();
      for (int k = 0; k < 3; k++) {
        if (std::abs((*v)[k]) < 1e-9)
          throw Error("interpolated scale is singular");
        s[5 * k] = (*v)[k];
      }
      m = compose(m, s);
    }
    if (int k = joint_of[i]; k >= 0) {
      auto &j = joints[k];
      double value = j.value;
      if (auto &v = at(Property::joint))
        value = (*v)[0];
      if (auto v = overrides.find(i); v != overrides.end())
        value = v->second;
      if (j.kind != JointKind::fixed) {
        if (!(value >= j.lower - 1e-9 && value <= j.upper + 1e-9))
          throw Error("joint value violates its limits");
        out.joints[k] = value;
        if (j.kind == JointKind::revolute)
          m = compose(m, rotation(j.axis, value));
        else {
          double n = value / norm(j.axis.data(), 3);
          m = compose(m, shift(j.axis[0] * n, j.axis[1] * n, j.axis[2] * n));
        }
      }
    }
    int parent = nodes[i].parent;
    bool shown = !at(Property::visibility) || (*at(Property::visibility))[0] != 0;
    out.world[i] = parent < 0 ? m : compose(out.world[parent], m);
    out.visible[i] = shown && (parent < 0 || out.visible[parent]);
  }
  return out;
}
} // namespace se
