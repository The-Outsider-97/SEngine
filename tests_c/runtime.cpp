#include "slai_engine/animation.hpp"
#include "slai_engine/runtime.hpp"
#include "slai_engine/serialization.hpp"
#include <cmath>
#include <iostream>
using namespace se;
void expect(bool ok) {
  if (!ok)
    throw std::runtime_error("invariant failed");
}
template <class F> void reject(F f) {
  try {
    f();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error("accepted invalid input");
}
bool near(double a, double b, double tolerance = 1e-9) {
  return std::abs(a - b) < tolerance;
}
Matrix at(double x, double y, double z) {
  return {1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1};
}
void rigs() {
  const double quarter = std::acos(-1.) / 2;
  std::vector<Node> nodes{{-1, at(0, 0, 1)}, {0, at(1, 0, 0)}, {1, at(1, 0, 0)}};
  std::vector<Joint> joints{{0, JointKind::revolute, {0, 0, 2}, -2, 2, 0},
                            {1, JointKind::prismatic, {1, 0, 0}, 0, 1, .5}};
  Track swing;
  swing.node = 0;
  swing.property = Property::joint;
  swing.keys = {{0, {0}}, {2, {quarter}}};
  Rig rig(nodes, joints, {swing});
  auto pose = rig.evaluate(0);
  expect(near(pose.world[2][3], 2.5) && near(pose.world[2][11], 1));
  pose = rig.evaluate(5);
  expect(near(pose.world[2][3], 0) && near(pose.world[2][7], 2.5));
  pose = rig.evaluate(1, {{1, 1}});
  expect(near(pose.world[2][3], 3 * std::cos(quarter / 2)) && near(pose.joints[1], 1));
  reject([&] { rig.evaluate(0, {{1, 2}}); });
  reject([&] { rig.evaluate(0, {{2, 0}}); });
  reject([&] { rig.evaluate(-1); });
  auto window = swing;
  window.start = 1;
  window.span = 2;
  window.repeat = 2;
  window.playback = Playback::pingpong;
  Rig looped(nodes, joints, {window});
  expect(near(looped.evaluate(.5).joints[0], 0));
  expect(near(looped.evaluate(4).joints[0], quarter / 2));
  expect(near(looped.evaluate(5).joints[0], 0));
  auto bad = swing;
  bad.keys = {{1, {0}}, {1, {1}}};
  reject([&] { Rig(nodes, joints, {bad}); });
  bad = swing;
  bad.node = 2;
  reject([&] { Rig(nodes, joints, {bad}); });
  auto cycle = nodes;
  cycle[0].parent = 2;
  reject([&] { Rig(cycle, joints, {}); });
}
void kinematics() {
  Config config;
  config.gravity = {0, 0, 0};
  Runtime world(config);
  Entity pusher, ball;
  pusher.instance = "pusher";
  pusher.shape = ball.shape = "box";
  pusher.kinematic = true;
  pusher.position = {-1, 0, 0};
  ball.instance = "ball";
  ball.mass = 1;
  auto ids = world.apply(world.snapshot().stamp, {{{}, pusher}, {{}, ball}});
  world.start();
  auto still = world.step(world.snapshot().stamp, 30);
  expect(near(still.poses[1].world[3], 0) && still.stats.contacts == 0);
  reject([&] { world.step(still.stamp, 1, {}, {{ids[1], at(0, 0, 0)}}); });
  auto skew = at(0, 0, 0);
  skew[1] = .5;
  reject([&] { world.step(still.stamp, 1, {}, {{ids[0], skew}}); });
  expect(world.snapshot().stamp == still.stamp);
  bool touched = false;
  for (int i = 1; i <= 60; i++) {
    auto s = world.step(world.snapshot().stamp, 1, {}, {{ids[0], at(-1 + i / 60., 0, 0)}});
    touched |= s.stats.contacts > 0 && s.stats.kinetic > 0;
    expect(near(s.poses[0].world[3], -1 + i / 60.));
  }
  expect(touched && world.snapshot().poses[1].world[3] > .1);
  world.reset();
  expect(near(world.snapshot().poses[0].world[3], -1));
  pusher.instance = "heavy";
  pusher.mass = 1;
  world.stop();
  reject([&] { world.apply(world.snapshot().stamp, {{{}, pusher}}); });
  config.gravity = {0, 0, NAN};
  reject([&] { Runtime bad(config); });
}
int main() try {
  rigs();
  kinematics();
  reject([] { Runtime bad({0, 0}); });
  Runtime r;
  Entity a;
  a.instance = "base";
  a.position = {1, 0, 2};
  a.rotation = {0, 0, 1.5707963267948966};
  auto initial = r.snapshot().stamp;
  auto h = r.apply(initial, {{{}, a}})[0];
  reject([&] { r.apply(initial, {{h, {}}}); });
  Entity b;
  b.instance = "arm";
  b.parent = h;
  b.position = {1, 0, 0};
  b.shape = "box";
  b.mass = 1;
  b.hinge = true;
  b.anchor = {-1, 0, 0};
  b.limit = .5;
  auto arm = r.apply(r.snapshot().stamp, {{{}, b}})[0];
  auto snap = r.snapshot();
  expect(std::abs(snap.poses[1].world[7] - 1) < 1e-10);
  a.parent = arm;
  reject([&] { r.apply(snap.stamp, {{h, a}}); });
  reject([&] { r.apply(snap.stamp, {{h, {}}}); });
  expect(r.snapshot().stamp == snap.stamp);
  auto copy = r.clone();
  reject([&] { copy->apply(copy->snapshot().stamp, {{h, {}}}); });
  r.start();
  r.start();
  r.resume();
  r.pause();
  expect(!r.pump());
  reject([&] { r.step(r.snapshot().stamp, 1, {{h, {1, 0, 0}}}); });
  std::thread other([&] {
    reject([&] { r.snapshot(); });
    r.cancel();
  });
  other.join();
  reject([&] { r.step(r.snapshot().stamp, 2); });
  for (int i = 0; i < 5; i++) {
    r.reset();
    auto live = r.step(r.snapshot().stamp, 180);
    double angle = live.poses[1].angle;
    std::cout << "hinge " << angle << '\n';
    expect(angle > .48 && angle < .53);
    expect(copy->snapshot().poses[1].angle == 0);
  }
  r.stop();
  r.stop();
  expect(r.snapshot().poses[1].angle == 0);
  b.parent.reset();
  b.hinge = false;
  auto newh = r.apply(r.snapshot().stamp, {{arm, {}}, {{}, b}})[0];
  expect(arm.slot == newh.slot && arm.generation != newh.generation);
  reject([&] { r.apply(r.snapshot().stamp, {{arm, {}}}); });
  b.size[1] = NAN;
  reject([&] { r.apply(r.snapshot().stamp, {{newh, b}}); });
  reject([&] { r.ray({}, {}); });
  expect(r.render_probe() >= 1);
  r.start();
  auto start = r.snapshot();
  auto fall = r.step(start.stamp, 24);
  expect(std::abs(fall.poses[1].world[11] - start.poses[1].world[11] +
                  4.905 * .4 * .4) < .009);
  expect(encode_frame(fall).size() > 200);
  r.resume();
  std::this_thread::sleep_for(std::chrono::milliseconds(170));
  expect(r.pump() == 8);
  r.pause();
  r.stop();
  auto stable = r.snapshot();
  b.size = {.1, .1, .1};
  b.shape = "convex";
  b.hull = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
  reject([&] { r.apply(stable.stamp, {{newh, b}}); });
  expect(stable.stamp == r.snapshot().stamp);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
