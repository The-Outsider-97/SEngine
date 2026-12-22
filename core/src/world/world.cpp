#include "slai_engine/world.hpp"
#include <cmath>
#include <mujoco/mujoco.h>
#include <set>
namespace se {
const Entity &lookup(const Scene &scene, Id world, Handle h) {
  if (h.world != world || h.slot >= scene.size() ||
      scene[h.slot].generation != h.generation || !scene[h.slot].entity)
    throw Conflict("foreign or stale handle");
  return *scene[h.slot].entity;
}
void validate(const Scene &scene, Id world) {
  std::set<std::string> ids;
  for (auto &slot : scene)
    if (slot.entity) {
      auto &e = *slot.entity;
      for (auto &s : {e.source, e.asset, e.instance, e.object, e.material})
        if (s.size() > 256 || s.find('\0') != s.npos)
          throw Error("invalid asset identifier");
      if (e.instance.empty() || !ids.insert(e.instance).second)
        throw Error("missing or duplicate instance");
      for (auto v : {e.position, e.rotation, e.axis, e.anchor, e.size})
        for (double x : v)
          if (!(std::abs(x) <= 1e5))
            throw Error("invalid vector");
      if (!(e.scale >= .001 && e.scale <= 1000 && e.mass >= 0 &&
            e.mass <= 1e5 && e.friction >= 0 && e.friction <= 10 &&
            e.restitution >= 0 && e.restitution <= 1 && e.camera_fov >= 0 &&
            e.camera_fov < 3.141593 && e.light_lumens >= 0 &&
            e.light_lumens <= 1e9 && e.limit <= (e.slide ? 1000 : 12.566371) &&
            e.low() >= (e.slide ? -1000 : -12.566371) && e.low() < e.limit &&
            e.angle >= e.low() && e.angle <= e.limit && e.damping >= 0 &&
            e.damping <= 1e6))
        throw Error("component out of range");
      if (e.shape != "none" && e.shape != "box" && e.shape != "sphere" &&
          e.shape != "convex")
        throw Error("unsupported shape");
      if (e.shape == "convex") {
        if (e.hull.size() < 4 || e.hull.size() > 256)
          throw Error("convex vertex budget");
        for (auto v : e.hull)
          for (auto x : v)
            if (!(std::abs(x) <= 1000))
              throw Error("invalid vertex");
      } else if (!e.hull.empty())
        throw Error("unexpected vertices");
      if (e.kinematic && (e.mass || e.joint() || e.weld || e.parent))
        throw Error("kinematic body requires a massless root");
      if (e.shape == "none" && (e.mass || e.trigger || e.kinematic))
        throw Error("body requires collider");
      if (e.shape != "none") {
        for (auto x : e.size)
          if (!(x >= .001 && x <= 1000))
            throw Error("invalid half extent");
        if (e.shape == "sphere" &&
            (e.size[0] != e.size[1] || e.size[0] != e.size[2]))
          throw Error("nonuniform sphere");
        if (e.scale != 1 || (e.trigger && e.mass) ||
            (e.mass > 0 && e.mass < .001))
          throw Error("unsupported body");
      }
      if (e.joint() && ((e.hinge && e.slide) || (e.shape != "none" && !e.mass) ||
                        std::abs(mju_norm3(e.axis.data()) - 1) > 1e-8))
        throw Error("invalid joint");
      if (!(e.stiffness >= 0 && e.stiffness <= 1e6 && std::abs(e.rest) <= 1000 &&
            e.armature >= 0 && e.armature <= 1e5 && e.wing >= 0 && e.wing <= 100))
        throw Error("component out of range");
      if (e.wing && (!e.mass || e.shape == "sphere"))
        throw Error("a wing is a thin solid with a mass");
      if ((e.angle || e.damping || e.lower || e.stiffness || e.rest || e.armature) && !e.joint())
        throw Error("joint values require a joint");
      if (e.weld && (!e.parent || !e.mass || e.joint()))
        throw Error("invalid weld");
      if (e.mass && e.parent && !e.joint() && !e.weld)
        throw Error("free body requires root");
      int depth = 0;
      for (auto p = e.parent; p;) {
        auto &a = lookup(scene, world, *p);
        if (++depth > 32)
          throw Error("cycle or hierarchy depth");
        if (e.shape != "none" && (a.scale != 1 || (!e.mass && a.moves()) || a.kinematic))
          throw Error("invalid collider ancestry");
        p = a.parent;
      }
    }
  for (auto &slot : scene)
    if (slot.entity) {
      if (slot.entity->exclude.size() > 512)
        throw Error("exclusion budget");
      for (auto &other : slot.entity->exclude)
        if (!ids.contains(other) || other == slot.entity->instance)
          throw Error("invalid exclusion");
    }
}
Matrix local(const Entity &e) {
  double q[4], r[9];
  mju_euler2Quat(q, e.rotation.data(), "xyz");
  mju_quat2Mat(r, q);
  Matrix m{};
  m[15] = 1;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++)
      m[i * 4 + j] = r[i * 3 + j] * e.scale;
    m[i * 4 + 3] = e.position[i];
  }
  return m;
}
Matrix compose(const Matrix &a, const Matrix &b) {
  Matrix out{};
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < 4; k++)
        out[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
  return out;
}
} // namespace se
