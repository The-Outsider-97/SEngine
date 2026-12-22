#include "slai_engine/animation.hpp"
#include "slai_engine/rendering.hpp"
#include "slai_engine/runtime.hpp"
#include "slai_engine/serialization.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cmath>
namespace py = pybind11;
using namespace se;
template <class T, size_t N>
void copy_buffer(std::vector<std::array<T, N>> &out,
                 py::array_t<T, py::array::c_style> a) {
  if (a.ndim() != 2 || a.shape(1) != N || a.shape(0) > 500000)
    throw Error("invalid mesh buffer");
  out.resize(a.shape(0));
  auto view = a.template unchecked<2>();
  for (py::ssize_t i = 0; i < a.shape(0); ++i)
    for (size_t j = 0; j < N; ++j) {
      auto x = view(i,j);
      if (!std::isfinite(static_cast<double>(x))) throw Error("non-finite mesh");
      out[i][j] = x;
    }
}
// One owned copy per call. Callers never see solver or snapshot memory.
template <class Get>
py::array_t<double> table(size_t rows, size_t columns, Get get) {
  py::array_t<double> out({rows, columns});
  auto view = out.mutable_unchecked<2>();
  for (size_t i = 0; i < rows; i++) {
    const double *row = get(i);
    for (size_t j = 0; j < columns; j++)
      view(i, j) = row[j];
  }
  return out;
}
using Reals = py::array_t<double, py::array::c_style>;
using Indices = py::array_t<std::uint32_t, py::array::c_style>;
PYBIND11_MODULE(_native, m) {
  m.def("encode_frame", [](const Snapshot &s) {
    auto v = encode_frame(s);
    return py::bytes(reinterpret_cast<const char *>(v.data()), v.size());
  });
  m.def("interpolate", &interpolate);
  auto error = py::register_exception<Error>(m, "NativeError");
  py::register_exception<Conflict>(m, "Conflict", error.ptr());
  py::class_<Config>(m, "Config")
      .def(py::init<>())
      .def_readwrite("dt", &Config::dt)
      .def_readwrite("substeps", &Config::substeps)
      .def_readwrite("seed", &Config::seed)
      .def_readwrite("gravity", &Config::gravity)
      .def_readwrite("density", &Config::density)
      .def_readwrite("viscosity", &Config::viscosity)
      .def_readwrite("wind", &Config::wind)
      .def_readwrite("grip", &Config::grip);
  py::class_<StaticMesh, std::shared_ptr<StaticMesh>>(m, "StaticMesh")
      .def(py::init([](Reals positions, Indices faces, Reals normals, Reals uv,
                       std::string material) {
        auto mesh = std::make_shared<StaticMesh>();
        copy_buffer(mesh->positions, positions);
        copy_buffer(mesh->triangles, faces);
        copy_buffer(mesh->face_normals, normals);
        copy_buffer(mesh->uv, uv);
        if (mesh->triangles.empty() || mesh->triangles.size() != mesh->face_normals.size()
            || (!mesh->uv.empty() && mesh->uv.size() != mesh->positions.size())
            || material.size() > 65536)
          throw Error("inconsistent mesh");
        for (const auto &face : mesh->triangles)
          for (auto index : face)
            if (index >= mesh->positions.size()) throw Error("invalid mesh index");
        mesh->material_json = std::move(material);
        return mesh;
      }))
      .def_readonly("positions", &StaticMesh::positions)
      .def_readonly("triangles", &StaticMesh::triangles)
      .def_readonly("normals", &StaticMesh::face_normals)
      .def_readonly("uv", &StaticMesh::uv)
      .def_readonly("material_json", &StaticMesh::material_json);
  py::class_<Entity>(m, "Entity")
      .def(py::init<>())
      .def_readwrite("mesh", &Entity::mesh)
      .def_readwrite("source", &Entity::source)
      .def_readwrite("asset", &Entity::asset)
      .def_readwrite("instance", &Entity::instance)
      .def_readwrite("object", &Entity::object)
      .def_readwrite("material", &Entity::material)
      .def_readwrite("parent", &Entity::parent)
      .def_readwrite("position", &Entity::position)
      .def_readwrite("rotation", &Entity::rotation)
      .def_readwrite("scale", &Entity::scale)
      .def_readwrite("camera_fov", &Entity::camera_fov)
      .def_readwrite("light_lumens", &Entity::light_lumens)
      .def_readwrite("shape", &Entity::shape)
      .def_readwrite("hull", &Entity::hull)
      .def_readwrite("size", &Entity::size)
      .def_readwrite("mass", &Entity::mass)
      .def_readwrite("friction", &Entity::friction)
      .def_readwrite("restitution", &Entity::restitution)
      .def_readwrite("trigger", &Entity::trigger)
      .def_readwrite("hinge", &Entity::hinge)
      .def_readwrite("slide", &Entity::slide)
      .def_readwrite("weld", &Entity::weld)
      .def_readwrite("lower", &Entity::lower)
      .def_readwrite("damping", &Entity::damping)
      .def_readwrite("stiffness", &Entity::stiffness)
      .def_readwrite("rest", &Entity::rest)
      .def_readwrite("armature", &Entity::armature)
      .def_readwrite("wing", &Entity::wing)
      .def_readwrite("exclude", &Entity::exclude)
      .def_readwrite("kinematic", &Entity::kinematic)
      .def_readwrite("anchor", &Entity::anchor)
      .def_readwrite("axis", &Entity::axis)
      .def_readwrite("limit", &Entity::limit)
      .def_readwrite("angle", &Entity::angle);
  py::class_<Handle>(m, "Handle")
      .def("__eq__", [](Handle a, Handle b) { return a == b; })
      .def_property_readonly("world", [](const Handle &v) { return v.world; })
      .def_property_readonly("slot", [](const Handle &v) { return v.slot; })
      .def_property_readonly("generation",
                             [](const Handle &v) { return v.generation; });
  py::class_<Stamp>(m, "Stamp")
      .def("__eq__", [](Stamp a, Stamp b) { return a == b; })
      .def_property_readonly("world", [](const Stamp &v) { return v.world; })
      .def_property_readonly("run", [](const Stamp &v) { return v.run; })
      .def_property_readonly("tick", [](const Stamp &v) { return v.tick; })
      .def_property_readonly("revision",
                             [](const Stamp &v) { return v.revision; });
  py::class_<Pose>(m, "Pose")
      .def_property_readonly("id", [](const Pose &v) { return v.id; })
      .def_property_readonly("component",
                             [](const Pose &v) { return *v.component; })
      .def_property_readonly("local", [](const Pose &v) { return v.local; })
      .def_property_readonly("world", [](const Pose &v) { return v.world; })
      .def_property_readonly("velocity",
                             [](const Pose &v) { return v.velocity; })
      .def_property_readonly("spin", [](const Pose &v) { return v.spin; })
      .def_property_readonly("angle", [](const Pose &v) { return v.angle; })
      .def_property_readonly("rate", [](const Pose &v) { return v.rate; })
      .def_property_readonly("effort", [](const Pose &v) { return v.effort; })
      .def_property_readonly("inertia", [](const Pose &v) { return v.inertia; });
  py::class_<Event>(m, "Event")
      .def_property_readonly("tick", [](const Event &v) { return v.tick; })
      .def_property_readonly("kind", [](const Event &v) { return v.kind; })
      .def_property_readonly("a", [](const Event &v) { return v.a; })
      .def_property_readonly("b", [](const Event &v) { return v.b; });
  py::class_<Stats>(m, "Stats")
      .def_readonly("contacts", &Stats::contacts)
      .def_readonly("depth", &Stats::depth)
      .def_readonly("kinetic", &Stats::kinetic)
      .def_readonly("potential", &Stats::potential);
  py::class_<Snapshot>(m, "Snapshot")
      .def_property_readonly("stats", [](const Snapshot &v) { return v.stats; })
      .def("ids", [](const Snapshot &v) {
        std::vector<Handle> ids;
        for (auto &p : v.poses)
          ids.push_back(p.id);
        return ids;
      })
      .def("matrices", [](const Snapshot &v) {
        return table(v.poses.size(), 16, [&](size_t i) { return v.poses[i].world.data(); });
      })
      .def("velocities", [](const Snapshot &v) {
        return table(v.poses.size(), 3, [&](size_t i) { return v.poses[i].velocity.data(); });
      })
      .def("spins", [](const Snapshot &v) { // rad/s in world axes
        return table(v.poses.size(), 3, [&](size_t i) { return v.poses[i].spin.data(); });
      })
      .def("joints", [](const Snapshot &v) { // angle, rate, effort, inertia
        return table(v.poses.size(), 4, [&](size_t i) { return &v.poses[i].angle; });
      })
      .def_property_readonly("stamp", [](const Snapshot &v) { return v.stamp; })
      .def_property_readonly("poses", [](const Snapshot &v) { return v.poses; })
      .def_property_readonly("events",
                             [](const Snapshot &v) { return v.events; });
  py::class_<Hit>(m, "Hit")
      .def_property_readonly("body", [](const Hit &v) { return v.body; })
      .def_property_readonly("distance",
                             [](const Hit &v) { return v.distance; });
  py::class_<Edit>(m, "Edit")
      .def(py::init<std::optional<Handle>, std::optional<Entity>>())
      .def_property_readonly("target", [](const Edit &v) { return v.target; })
      .def_property_readonly("value", [](const Edit &v) { return v.value; });
  py::class_<Force>(m, "Force")
      .def(py::init<Handle, Vec, Vec, bool>(), py::arg("body"), py::arg("newtons"),
           py::arg("torque") = Vec{}, py::arg("own") = false)
      .def_property_readonly("torque", [](const Force &v) { return v.torque; })
      .def_property_readonly("own", [](const Force &v) { return v.own; })
      .def_property_readonly("body", [](const Force &v) { return v.body; })
      .def_property_readonly("newtons",
                             [](const Force &v) { return v.newtons; });
  m.attr("SLOT_BUDGET") = slot_budget;
  py::class_<Motion>(m, "Motion")
      .def(py::init<Handle, Matrix>())
      .def_property_readonly("body", [](const Motion &v) { return v.body; })
      .def_property_readonly("world", [](const Motion &v) { return v.world; });
  py::class_<Drive>(m, "Drive")
      .def(py::init<Handle, double, double, double, double>(), py::arg("body"),
           py::arg("target"), py::arg("stiffness"), py::arg("damping"), py::arg("torque"))
      .def_readonly("body", &Drive::body)
      .def_readonly("target", &Drive::target)
      .def_readonly("stiffness", &Drive::stiffness)
      .def_readonly("damping", &Drive::damping)
      .def_readonly("torque", &Drive::torque);
  py::enum_<Property>(m, "Property")
      .value("translation", Property::translation)
      .value("rotation_angle", Property::angle)
      .value("rotation_quaternion", Property::quaternion)
      .value("scale", Property::scale)
      .value("visibility", Property::visibility)
      .value("joint", Property::joint);
  py::enum_<Blend>(m, "Blend")
      .value("step", Blend::step)
      .value("linear", Blend::linear)
      .value("cubic", Blend::cubic)
      .value("slerp", Blend::slerp);
  py::enum_<Playback>(m, "Playback")
      .value("once", Playback::once)
      .value("reverse", Playback::reverse)
      .value("loop", Playback::loop)
      .value("pingpong", Playback::pingpong);
  py::enum_<JointKind>(m, "JointKind")
      .value("fixed", JointKind::fixed)
      .value("revolute", JointKind::revolute)
      .value("prismatic", JointKind::prismatic);
  py::class_<Key>(m, "Key")
      .def(py::init<double, Value, Value, Value>(), py::arg("time"), py::arg("value"),
           py::arg("in_tangent") = Value{}, py::arg("out_tangent") = Value{});
  py::class_<Track>(m, "Track")
      .def(py::init<>())
      .def_readwrite("node", &Track::node)
      .def_readwrite("property", &Track::property)
      .def_readwrite("blend", &Track::blend)
      .def_readwrite("axis", &Track::axis)
      .def_readwrite("keys", &Track::keys)
      .def_readwrite("start", &Track::start)
      .def_readwrite("speed", &Track::speed)
      .def_readwrite("span", &Track::span)
      .def_readwrite("repeat", &Track::repeat)
      .def_readwrite("playback", &Track::playback);
  py::class_<Joint>(m, "Joint")
      .def(py::init<int, JointKind, Vec, double, double, double>(), py::arg("node"),
           py::arg("kind"), py::arg("axis") = Vec{0, 0, 1}, py::arg("lower") = 0,
           py::arg("upper") = 0, py::arg("value") = 0);
  py::class_<Node>(m, "Node").def(py::init<int, Matrix>());
  py::class_<Rig>(m, "Rig")
      .def(py::init<std::vector<Node>, std::vector<Joint>, std::vector<Track>>())
      .def("evaluate", [](const Rig &rig, double time, const std::map<int, double> &overrides) {
        auto pose = rig.evaluate(time, overrides);
        return py::make_tuple(
            table(pose.world.size(), 16, [&](size_t i) { return pose.world[i].data(); }),
            pose.visible, pose.joints);
      }, py::arg("time"), py::arg("overrides") = std::map<int, double>{});
  py::class_<Runtime>(m, "Runtime")
      .def(py::init<Config>(), py::arg("config") = Config{})
      .def("apply", &Runtime::apply)
      .def("start", &Runtime::start)
      .def("clone", &Runtime::clone)
      .def("fork", &Runtime::fork)
      .def("reset", &Runtime::reset)
      .def("stop", &Runtime::stop)
      .def("resume", &Runtime::resume)
      .def("pause", &Runtime::pause)
      .def("cancel", &Runtime::cancel)
      .def("snapshot", &Runtime::snapshot)
      .def("pump", &Runtime::pump)
      .def("ray", &Runtime::ray)
      .def("contacts", [](const Runtime &v) { // rows of point, normal, force, then both bodies
        auto found = v.contacts();
        std::vector<std::pair<Handle, Handle>> bodies;
        for (auto &c : found)
          bodies.emplace_back(c.a, c.b);
        return py::make_tuple(
            table(found.size(), 9, [&](size_t i) { return found[i].point.data(); }), bodies);
      })
      .def("render_probe", &Runtime::render_probe)
      .def("step", &Runtime::step, py::arg("stamp"), py::arg("count") = 1,
           py::arg("actions") = std::vector<Force>{},
           py::arg("motions") = std::vector<Motion>{},
           py::arg("drives") = std::vector<Drive>{},
           py::call_guard<py::gil_scoped_release>());
}
