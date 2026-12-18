#include "slai_engine/physics.hpp"
namespace se {
int Physics::render_probe() const {
  mjvScene scene;
  mjv_defaultScene(&scene);
  mjvCamera camera;
  mjv_defaultCamera(&camera);
  mjvOption opts;
  mjv_defaultOption(&opts);
  mjv_makeScene(model.get(), &scene, 1024);
  mjv_updateScene(model.get(), data.get(), &opts, nullptr, &camera, mjCAT_ALL,
                  &scene);
  int count = scene.ngeom;
  mjv_freeScene(&scene);
  return count;
}
} // namespace se

#include "slai_engine/rendering.hpp"
#include <cmath>
namespace se {
std::vector<Matrix> interpolate(const Snapshot &a, const Snapshot &b,
                                double alpha) {
  auto v = a.stamp;
  ++v.tick;
  if (!(alpha >= 0 && alpha <= 1) || v != b.stamp ||
      a.poses.size() != b.poses.size())
    throw Conflict("incompatible frames");
  std::vector<Matrix> result;
  for (size_t i = 0; i < a.poses.size(); i++) {
    if (a.poses[i].id != b.poses[i].id)
      throw Conflict("changed topology");
    const auto &x = a.poses[i].world;
    const auto &y = b.poses[i].world;
    double scale = mju_norm3(x.data());
    double rx[9], ry[9], q[4], next[4], delta[3];
    for (int j = 0; j < 9; j++) {
      rx[j] = x[j + j / 3] / scale;
      ry[j] = y[j + j / 3] / scale;
    }
    mju_mat2Quat(q, rx);
    mju_mat2Quat(next, ry);
    mju_subQuat(delta, next, q);
    mju_quatIntegrate(q, delta, alpha);
    mju_quat2Mat(rx, q);
    Matrix mat = x;
    for (int j = 0; j < 9; j++)
      mat[j + j / 3] = rx[j] * scale;
    for (int j : {3, 7, 11})
      mat[j] = std::lerp(x[j], y[j], alpha);
    result.push_back(mat);
  }
  return result;
}
} // namespace se
