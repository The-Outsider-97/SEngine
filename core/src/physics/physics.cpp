#include "slai_engine/physics.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <sstream>
namespace se {
namespace {
std::ostream &operator<<(std::ostream &out, const Vec &v) {
  return out << v[0] << ' ' << v[1] << ' ' << v[2];
}
std::string name(Id i) { return "b" + std::to_string(i); }
} // namespace
Physics::Physics(const Scene &s, Id world, Config c)
    : bodies(s.size()), cfg(c) {
  if (mj_version() != mjVERSION_HEADER)
    throw Error("MuJoCo ABI mismatch");
  std::ostringstream xml;
  xml.imbue(std::locale::classic());
  xml.precision(17);
  xml << "<mujoco><compiler angle='radian' usethread='false'/><size "
         "memory='32M'/><option solver='Newton' iterations='50' timestep='"
      << c.dt / c.substeps << "' gravity='" << c.gravity
      << "' density='" << c.density << "' viscosity='" << c.viscosity << "' wind='"
      << c.wind
      << (c.grip ? "' cone='elliptic' impratio='10' integrator='implicitfast" : "")
      << "'><flag energy='enable'/></option><asset>";
  for (Id i = 0; i < s.size(); i++)
    if (s[i].entity && s[i].entity->shape == "convex") {
      xml << "<mesh name='" << name(i) << "' vertex='";
      for (auto &v : s[i].entity->hull)
        xml << v << " ";
      xml << "'/>";
    }
  xml << "</asset><worldbody>";
  // Only generated slot names and validated numbers enter the compiler.
  std::function<void(std::optional<Handle>)> emit = [&](auto parent) {
    for (Id i = 0; i < s.size(); ++i)
      if (s[i].entity && s[i].entity->parent == parent) {
        auto &e = *s[i].entity;
        xml << "<body name='" << name(i) << "' pos='" << e.position
            << "' euler='" << e.rotation
            << (e.kinematic ? "' mocap='true'>" : "'>");
        if (e.joint())
          xml << "<joint type='" << (e.hinge ? "hinge" : "slide") << "' pos='"
              << e.anchor << "' axis='" << e.axis << "' damping='" << e.damping
              << "' limited='true' range='" << e.low() << " " << e.limit
              << "' stiffness='" << e.stiffness << "' springref='" << e.rest
              << "' armature='" << e.armature << "'/>";
        else if (e.mass && !e.weld)
          xml << "<freejoint/>";
        if (e.joint() && !e.mass) {
          auto carries = [&](auto kind) {
            return std::any_of(s.begin(), s.end(), [&](auto &other) {
              return other.entity && kind(*other.entity) &&
                     other.entity->parent == Handle{world, i, s[i].generation};
            });
          };
          if (!carries([](const Entity &other) { return other.weld; })) {
            if (!carries([](const Entity &other) { return other.joint(); }))
              throw Error("a joint without mass carries nothing");
            // A joint that only carries other joints weighs a gram, because the solver needs a mass.
            xml << "<inertial pos='0 0 0' mass='.001' diaginertia='1e-6 1e-6 1e-6'/>";
          }
        }
        if (e.shape != "none") {
          xml << "<geom name='" << name(i) << "' ";
          if (e.shape == "convex")
            xml << "type='mesh' mesh='" << name(i);
          else
            xml << "type='" << e.shape << "' size='" << e.size;
          xml << "' mass='" << e.mass << "' friction='" << e.friction
              << "' solref='0.02 " << 1 - .95 * e.restitution << "'";
          if (e.wing) // takes the wing out of the solver's own drag, see blow
            xml << " fluidshape='ellipsoid' fluidcoef='0 0 0 0 0'";
          if (e.trigger)
            xml << " contype='0' conaffinity='0'";
          xml << "/>";
        }
        emit(Handle{world, i, s[i].generation});
        xml << "</body>";
      }
  };
  emit({});
  xml << "</worldbody>";
  std::map<std::string, Id> named;
  for (Id i = 0; i < s.size(); i++)
    if (s[i].entity)
      named[s[i].entity->instance] = i;
  std::set<std::pair<Id, Id>> apart;
  for (Id i = 0; i < s.size(); i++)
    if (s[i].entity)
      for (auto &other : s[i].entity->exclude) {
        Id j = named.at(other);
        apart.emplace(std::min(i, j), std::max(i, j));
      }
  if (!apart.empty()) {
    xml << "<contact>";
    for (auto [a, b] : apart)
      xml << "<exclude body1='" << name(a) << "' body2='" << name(b) << "'/>";
    xml << "</contact>";
  }
  xml << "</mujoco>";
  char err[1024] = {};
  std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec(
      mj_parseXMLString(xml.str().c_str(), nullptr, err, sizeof err),
      mj_deleteSpec);
  if (!spec)
    throw Error(err);
  mjModel *made = mj_compile(spec.get(), nullptr);
  model.reset(made,
              [](const mjModel *m) { mj_deleteModel(const_cast<mjModel *>(m)); });
  if (!model)
    throw Error(mjs_getError(spec.get()));
  for (int g = 0; g < made->ngeom; g++) // and out of its added mass
    mju_zero(made->geom_fluid + mjNFLUID * g + 1, mjNFLUID - 1);
  data.reset(mj_makeData(model.get()));
  if (!data)
    throw Error("physics allocation");
  geoms.resize(model->ngeom);
  for (Id i = 0; i < s.size(); i++)
    if (s[i].entity) {
      bodies[i] = mj_name2id(model.get(), mjOBJ_BODY, name(i).c_str());
      if (bodies[i] < 1)
        throw Error("body mapping");
      if (s[i].entity->shape != "none") {
        int g = mj_name2id(model.get(), mjOBJ_GEOM, name(i).c_str());
        if (g < 0)
          throw Error("geometry mapping");
        geoms.at(g) = {world, i, s[i].generation};
      }
    }
  for (Id i = 0; i < s.size(); i++)
    if (s[i].entity && s[i].entity->joint())
      data->qpos[model->jnt_qposadr[model->body_jntadr[bodies[i]]]] =
          s[i].entity->angle;
  for (int g = 0; g < model->ngeom; g++) {
    auto &e = *s[geoms[g].slot].entity;
    if (e.trigger)
      triggers.push_back(g);
    if (e.wing && c.density)
      wings.push_back({g, e.wing});
  }
  mj_forward(model.get(), data.get());
  ready = true;
  prepare(s, world);
}
// What never changes is placed once. Only the rest is read back from the solver.
void Physics::prepare(const Scene &s, Id world) {
  for (Id i = 0; i < s.size(); i++)
    if (s[i].entity) {
      auto component = std::make_shared<const Entity>(*s[i].entity);
      auto &e = *component;
      Pose p{{world, i, s[i].generation}, component, local(e), {}};
      p.world = p.local;
      bool still = !e.moves();
      for (auto parent = e.parent; parent && still;) {
        auto &a = *s[parent->slot].entity;
        still = !a.moves();
        p.world = compose(local(a), p.world);
        parent = a.parent;
      }
      if (!still)
        movers.push_back(static_cast<int>(frames.size()));
      frames.push_back(std::move(p));
    }
}
void Physics::rename(Snapshot &out) const {
  for (size_t i = 0; i < out.poses.size(); i++) {
    out.poses[i].id = frames[i].id;
    out.poses[i].component = frames[i].component;
  }
}
Physics::Physics(const Physics &other, const Scene &s, Id world)
    : model(other.model), bodies(other.bodies), geoms(other.geoms),
      triggers(other.triggers), wings(other.wings), frames(other.frames), movers(other.movers),
      cfg(other.cfg), ready(other.ready) {
  for (auto &p : frames)
    if (p.id.world != world) {
      p.id.world = world;
      if (p.component->parent)
        p.component = std::make_shared<const Entity>(*s[p.id.slot].entity);
    }
  data.reset(mj_makeData(model.get()));
  if (!data)
    throw Error("physics allocation");
  mj_copyData(data.get(), model.get(), other.data.get());
  for (auto &g : geoms)
    g.world = world;
  for (auto [trigger, a, b] : other.active) {
    a.world = b.world = world;
    active.emplace(trigger, a, b);
  }
}
// Air on thin plates. Each panel feels the pressure of a flat plate at its own angle and
// speed, with a normal force coefficient of 2 sin(angle) as Cory and Tedrake measured on
// gliders (AIAA 2008-7256), and a little friction along the plate. A flapping or turning
// wing gets its forces from this, since every panel moves at its own speed.
void Physics::blow() {
  constexpr int LONG = 6, WIDE = 3;
  constexpr double FRICTION = .02;
  auto m = model.get();
  auto d = data.get();
  for (auto [g, gain] : wings) {
    const double *half = m->geom_size + 3 * g, *r = d->geom_xmat + 9 * g;
    int n = int(std::min_element(half, half + 3) - half), u = (n + 1) % 3, v = (n + 2) % 3;
    if (half[u] < half[v])
      std::swap(u, v);
    int b = m->geom_bodyid[g];
    double vel[6], area = 4 * half[u] * half[v] / (LONG * WIDE);
    mj_objectVelocity(m, d, mjOBJ_GEOM, g, vel, 0); // turning, then moving
    double normal[3] = {r[n], r[3 + n], r[6 + n]}, *out = d->xfrc_applied + 6 * b;
    for (int i = 0; i < LONG; i++)
      for (int j = 0; j < WIDE; j++) {
        double a = half[u] * ((2 * i + 1.) / LONG - 1), c = half[v] * ((2 * j + 1.) / WIDE - 1);
        double at[3], flow[3], force[3], arm[3], torque[3];
        for (int k = 0; k < 3; k++)
          at[k] = a * r[3 * k + u] + c * r[3 * k + v];
        mju_cross(flow, vel, at);
        for (int k = 0; k < 3; k++)
          flow[k] += vel[3 + k] - cfg.wind[k];
        double speed = mju_norm3(flow), across = mju_dot3(flow, normal);
        double push = -.5 * cfg.density * area * gain * speed;
        for (int k = 0; k < 3; k++) {
          force[k] = push * (2 * across * normal[k] + FRICTION * (flow[k] - across * normal[k]));
          arm[k] = d->geom_xpos[3 * g + k] + at[k] - d->xipos[3 * b + k];
        }
        mju_cross(torque, arm, force);
        mju_addTo3(out, force);
        mju_addTo3(out + 3, torque);
      }
  }
}
void Physics::advance(const Scene &s, Id world,
                      const std::vector<Force> &forces,
                      const std::vector<Motion> &motions,
                      const std::vector<Drive> &drives) {
  auto m = model.get();
  auto d = data.get();
  std::set<Handle> seen;
  for (auto &f : forces) {
    if (!lookup(s, world, f.body).mass || !seen.insert(f.body).second)
      throw Error("invalid force target");
    for (auto &v : {f.newtons, f.torque})
      for (double x : v)
        if (!(std::abs(x) <= 10000))
          throw Error("invalid force");
  }
  for (auto &v : motions) {
    if (!lookup(s, world, v.body).kinematic || !seen.insert(v.body).second)
      throw Error("invalid motion target");
    double r[9], gram[9], q[4];
    for (int i = 0; i < 3; i++) {
      if (!(std::abs(v.world[4 * i + 3]) <= 1e5))
        throw Error("invalid motion");
      std::copy_n(&v.world[4 * i], 3, r + 3 * i);
    }
    mju_mulMatMatT(gram, r, r, 3, 3, 3);
    double det = r[0] * (r[4] * r[8] - r[5] * r[7]) -
                 r[1] * (r[3] * r[8] - r[5] * r[6]) +
                 r[2] * (r[3] * r[7] - r[4] * r[6]);
    for (int i = 0; i < 9; i++)
      if (!(std::abs(gram[i] - (i % 4 == 0)) <= 1e-6) || det < 0)
        throw Error("motion must be rigid");
    int k = m->body_mocapid[bodies[v.body.slot]];
    mju_mat2Quat(q, r);
    mju_copy4(d->mocap_quat + 4 * k, q);
    for (int i = 0; i < 3; i++)
      d->mocap_pos[3 * k + i] = v.world[4 * i + 3];
  }
  std::vector<int> joints;
  for (auto &v : drives) {
    auto &e = lookup(s, world, v.body);
    int j = m->body_jntadr[bodies[v.body.slot]];
    if (!e.joint() || std::find(joints.begin(), joints.end(), j) != joints.end())
      throw Error("invalid drive target");
    if (!(v.target >= e.low() && v.target <= e.limit && v.stiffness >= 0 &&
          v.stiffness <= 1e6 && v.damping >= 0 && v.damping <= 1e6 &&
          v.torque >= 0 && v.torque <= 1e5))
      throw Error("invalid drive");
    joints.push_back(j);
  }
  mju_zero(d->qfrc_applied, m->nv);
  mju_zero(d->xfrc_applied, 6 * m->nbody);
  auto push = [&] {
    for (auto &w : wings)
      mju_zero(d->xfrc_applied + 6 * m->geom_bodyid[w.first], 6);
    for (auto &f : forces) {
      int b = bodies[f.body.slot];
      double *out = d->xfrc_applied + 6 * b;
      if (f.own) {
        mju_mulMatVec3(out, d->xmat + 9 * b, f.newtons.data());
        mju_mulMatVec3(out + 3, d->xmat + 9 * b, f.torque.data());
      } else {
        mju_copy3(out, f.newtons.data());
        mju_copy3(out + 3, f.torque.data());
      }
    }
    blow();
  };
  for (int i = 0; i < cfg.substeps; i++) {
    // The evaluation at the end of the last tick holds as long as nothing was moved by hand.
    if (!ready || !motions.empty())
      mj_step1(m, d);
    ready = false;
    push();
    for (size_t k = 0; k < drives.size(); k++) {
      auto &v = drives[k];
      int dof = m->jnt_dofadr[joints[k]];
      double wanted = d->qfrc_bias[dof] +
                      v.stiffness * (v.target - d->qpos[m->jnt_qposadr[joints[k]]]) -
                      v.damping * d->qvel[dof];
      d->qfrc_applied[dof] = std::clamp(wanted, -v.torque, v.torque);
    }
    mj_step2(m, d);
  }
  mj_forward(m, d);
  ready = true;
  for (auto &w : d->warning)
    if (w.number)
      throw Error("solver warning: reset required");
}
Snapshot Physics::observe(const Scene &s, Stamp stamp) {
  auto m = model.get();
  auto d = data.get();
  Snapshot out{stamp, {}, {}, {}};
  out.stats.contacts = d->ncon;
  for (int i = 0; i < d->ncon; i++)
    out.stats.depth = std::max(out.stats.depth, -d->contact[i].dist);
  out.stats.potential = d->energy[0];
  out.stats.kinetic = d->energy[1];
  out.poses = frames;
  for (int row : movers) {
    auto &p = out.poses[row];
    auto &e = *p.component;
    int b = bodies[p.id.slot];
    if (e.moves()) {
      double vel[6];
      mj_objectVelocity(m, d, mjOBJ_BODY, b, vel, 0);
      mju_copy3(p.spin.data(), vel);
      mju_copy3(p.velocity.data(), vel + 3);
      if (e.joint()) {
        int j = m->body_jntadr[b], dof = m->jnt_dofadr[j];
        p.angle = d->qpos[m->jnt_qposadr[j]];
        p.rate = d->qvel[dof];
        p.effort = d->qfrc_applied[dof];
        p.inertia = d->qM[m->dof_Madr[dof]];
      }
      int parent = m->body_parentid[b];
      double ip[3], iq[4], pos[3], q[4], r[9];
      mju_negPose(ip, iq, d->xpos + 3 * parent, d->xquat + 4 * parent);
      mju_mulPose(pos, q, ip, iq, d->xpos + 3 * b, d->xquat + 4 * b);
      mju_quat2Mat(r, q);
      for (int j = 0; j < 3; j++) {
        std::copy_n(r + 3 * j, 3, &p.local[4 * j]);
        p.local[4 * j + 3] = pos[j];
      }
    }
    p.world = p.local;
    for (auto parent = e.parent; parent;) {
      auto &a = *s[parent->slot].entity;
      if (a.moves()) {
        int k = bodies[parent->slot];
        Matrix mat{};
        mat[15] = 1;
        for (int j = 0; j < 3; j++) {
          std::copy_n(d->xmat + 9 * k + 3 * j, 3, &mat[4 * j]);
          mat[4 * j + 3] = d->xpos[3 * k + j];
        }
        p.world = compose(mat, p.world);
        break;
      }
      p.world = compose(local(a), p.world);
      parent = a.parent;
    }
  }
  Pairs now;
  auto add = [&](bool trigger, int i, int j) {
    auto a = geoms.at(i), b = geoms.at(j);
    now.emplace(trigger, std::min(a, b), std::max(a, b));
  };
  for (int i = 0; i < d->ncon; i++)
    add(false, d->contact[i].geom[0], d->contact[i].geom[1]);
  for (int i : triggers)
    for (int j = 0; j < m->ngeom; j++)
      if (i != j && mj_geomDistance(m, d, std::min(i, j), std::max(i, j), 1, nullptr) <= 0)
        add(true, i, j);
  for (auto &pair : active)
    if (!now.contains(pair)) {
      auto [trigger, a, b] = pair;
      out.events.push_back(
          {trigger ? "trigger.exit" : "contact.exit", a, b, stamp.tick});
    }
  for (auto &pair : now)
    if (!active.contains(pair)) {
      auto [trigger, a, b] = pair;
      out.events.push_back(
          {trigger ? "trigger.enter" : "contact.enter", a, b, stamp.tick});
    }
  active = std::move(now);
  return out;
}
std::vector<Contact> Physics::contacts() const {
  auto m = model.get();
  auto d = data.get();
  std::vector<Contact> out;
  for (int i = 0; i < d->ncon; i++) {
    auto &c = d->contact[i];
    double wrench[6]; // force, then torque, in the frame of the contact
    mj_contactForce(m, d, i, wrench);
    Contact v{{}, {}, {}, geoms.at(c.geom[0]), geoms.at(c.geom[1])};
    std::copy_n(c.pos, 3, v.point.data());
    std::copy_n(c.frame, 3, v.normal.data());
    mju_mulMatTVec3(v.force.data(), c.frame, wrench);
    out.push_back(v);
  }
  return out;
}
std::optional<Hit> Physics::ray(Vec o, Vec dir) const {
  for (auto v : {o, dir})
    for (double x : v)
      if (!(std::abs(x) <= 1e6))
        throw Error("invalid ray");
  if (mju_normalize3(dir.data()) < 1e-10)
    throw Error("zero ray");
  int id = -1;
  double distance = mj_ray(model.get(), data.get(), o.data(), dir.data(),
                           nullptr, 1, -1, &id);
  if (id < 0)
    return {};
  return Hit{geoms.at(id), distance};
}
} // namespace se
