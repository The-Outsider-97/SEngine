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
      .def_readwrite("seed", &Config::seed);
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
      .def_readwrite("anchor", &Entity::anchor)
      .def_readwrite("axis", &Entity::axis)
      .def_readwrite("limit", &Entity::limit);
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
                             [](const Pose &v) { return v.component; })
      .def_property_readonly("local", [](const Pose &v) { return v.local; })
      .def_property_readonly("world", [](const Pose &v) { return v.world; })
      .def_property_readonly("velocity",
                             [](const Pose &v) { return v.velocity; })
      .def_property_readonly("angle", [](const Pose &v) { return v.angle; });
  py::class_<Event>(m, "Event")
      .def_property_readonly("tick", [](const Event &v) { return v.tick; })
      .def_property_readonly("kind", [](const Event &v) { return v.kind; })
      .def_property_readonly("a", [](const Event &v) { return v.a; })
      .def_property_readonly("b", [](const Event &v) { return v.b; });
  py::class_<Snapshot>(m, "Snapshot")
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
      .def(py::init<Handle, Vec>())
      .def_property_readonly("body", [](const Force &v) { return v.body; })
      .def_property_readonly("newtons",
                             [](const Force &v) { return v.newtons; });
  py::class_<Runtime>(m, "Runtime")
      .def(py::init<Config>(), py::arg("config") = Config{})
      .def("apply", &Runtime::apply)
      .def("start", &Runtime::start)
      .def("clone", &Runtime::clone)
      .def("reset", &Runtime::reset)
      .def("stop", &Runtime::stop)
      .def("resume", &Runtime::resume)
      .def("pause", &Runtime::pause)
      .def("cancel", &Runtime::cancel)
      .def("snapshot", &Runtime::snapshot)
      .def("pump", &Runtime::pump)
      .def("ray", &Runtime::ray)
      .def("render_probe", &Runtime::render_probe)
      .def("step", &Runtime::step, py::arg("stamp"), py::arg("count") = 1,
           py::arg("actions") = std::vector<Force>{},
           py::call_guard<py::gil_scoped_release>());
}
