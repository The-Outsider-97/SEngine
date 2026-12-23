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
void contacts() {
  Runtime r;
  Entity ground, box;
  ground.instance = "ground";
  box.instance = "box";
  ground.shape = box.shape = "box";
  ground.size = {1, 1, .1};
  box.size = {.1, .1, .1};
  box.position = {.2, 0, .2};
  box.mass = 3;
  auto ids = r.apply(r.snapshot().stamp, {{{}, ground}, {{}, box}});
  r.start();
  r.step(r.snapshot().stamp, 120);
  Vec push{};
  for (auto &c : r.contacts()) {
    double side = c.b == ids[1] ? 1 : -1; // the force that carries the box
    expect((c.a == ids[1] || c.b == ids[1]) && near(side * c.normal[2], 1));
    expect(near(c.point[2], .1, 1e-3) && std::abs(c.point[0] - .2) < .11);
    for (int i = 0; i < 3; i++)
      push[i] += side * c.force[i];
  }
  expect(near(push[0], 0, 1e-3) && near(push[2], 3 * 9.81, 1e-2));
}
void drives() {
  Runtime r;
  Entity base, link;
  base.instance = "base";
  link.instance = "link";
  link.shape = "box";
  link.mass = 2;
  link.hinge = true;
  link.anchor = {-.3, 0, 0};
  link.position = {.3, 0, 1};
  link.size = {.3, .05, .05};
  link.limit = 1;
  link.angle = 2;
  auto b = r.apply(r.snapshot().stamp, {{{}, base}})[0];
  link.parent = b;
  reject([&] { r.apply(r.snapshot().stamp, {{{}, link}}); });
  link.angle = .25;
  auto h = r.apply(r.snapshot().stamp, {{{}, link}})[0];
  expect(r.snapshot().poses[1].angle == .25);
  reject([&] { r.fork(); });
  r.start();
  auto stamp = r.snapshot().stamp;
  Drive hold{h, .25, 400, 40, 60};
  for (auto bad : {Drive{b, 0, 1, 1, 1}, Drive{h, 1.01, 1, 1, 1},
                   Drive{h, 0, -1, 1, 1}, Drive{h, 0, 1, 1, NAN}})
    reject([&] { r.step(stamp, 1, {}, {}, {bad}); });
  reject([&] { r.step(stamp, 1, {}, {}, {hold, hold}); });
  expect(r.snapshot().stamp == stamp);
  // Holding needs m g l cos(angle) at the hinge, and nothing else.
  auto held = r.step(stamp, 120, {}, {}, {hold}).poses[1];
  expect(std::abs(held.angle - .25) < 1e-6 && std::abs(held.rate) < 1e-6);
  expect(std::abs(std::abs(held.effort) - 2 * 9.81 * .3 * std::cos(.25)) < 1e-4);
  hold.target = -.4;
  r.step(r.snapshot().stamp, 5, {}, {}, {hold});
  auto now = r.snapshot();
  expect(std::abs(now.poses[1].rate) > .1);
  auto other = r.fork();
  auto twin = other->snapshot();
  expect(twin.stamp.world != now.stamp.world && twin.stamp.run != now.stamp.run);
  expect(twin.stamp.tick == now.stamp.tick && twin.poses[1].angle == now.poses[1].angle);
  reject([&] { other->step(twin.stamp, 1, {}, {}, {hold}); });
  auto ours = hold;
  ours.body = twin.poses[1].id;
  auto x = other->step(twin.stamp, 90, {}, {}, {ours});
  expect(r.snapshot().stamp == now.stamp && r.snapshot().poses[1].angle == now.poses[1].angle);
  auto y = r.step(now.stamp, 90, {}, {}, {hold});
  expect(x.poses[1].angle == y.poses[1].angle && x.poses[1].rate == y.poses[1].rate);
  expect(std::abs(y.poses[1].angle + .4) < 1e-3);
  // A weak motor gives way under gravity.
  hold.torque = .5;
  expect(r.step(r.snapshot().stamp, 240, {}, {}, {hold}).poses[1].angle != y.poses[1].angle);
  expect(std::abs(r.snapshot().poses[1].effort) <= .5);
}
void articulation() {
  // A slide without a motor falls like a free body, then rests at its lower end.
  Runtime r;
  Entity rail, cart, lamp;
  rail.instance = "rail";
  cart.instance = "cart";
  lamp.instance = "lamp";
  cart.slide = true;
  cart.axis = {0, 0, 1};
  cart.lower = -.5;
  cart.limit = 0;
  lamp.shape = "box";
  lamp.weld = true;
  lamp.mass = 2;
  lamp.position = {.4, 0, 0};
  reject([&] { r.apply(r.snapshot().stamp, {{{}, lamp}}); }); // a weld needs a parent
  auto free = cart;
  free.slide = false;
  reject([&] { r.apply(r.snapshot().stamp, {{{}, free}}); }); // a range needs a joint
  auto both = cart;
  both.hinge = true;
  reject([&] { r.apply(r.snapshot().stamp, {{{}, both}}); });
  reject([&] { r.apply(r.snapshot().stamp, {{{}, cart}}); }); // nothing to carry
  // Handles of one batch are not known yet, so the carrier comes with a small mass first.
  auto solid = cart;
  solid.shape = "box";
  solid.mass = 1;
  auto h = r.apply(r.snapshot().stamp, {{{}, solid}})[0];
  lamp.parent = h;
  auto l = r.apply(r.snapshot().stamp, {{{}, lamp}})[0];
  r.apply(r.snapshot().stamp, {{h, cart}});
  r.start();
  expect(near(r.snapshot().poses[0].inertia, 2, 1e-9));
  auto s = r.step(r.snapshot().stamp, 12);
  expect(near(s.poses[0].angle, -4.905 * .04, .005) && near(s.poses[0].rate, -9.81 * .2, 1e-6));
  expect(near(s.poses[1].world[11], s.poses[0].angle) && near(s.poses[1].world[3], .4));
  s = r.step(s.stamp, 240);
  expect(near(s.poses[0].angle, -.5, .01));
  // The servo carries the welded part, and only inside the range.
  reject([&] { r.step(s.stamp, 1, {}, {}, {Drive{h, .1, 800, 80, 500}}); });
  s = r.step(s.stamp, 240, {}, {}, {Drive{h, -.2, 800, 80, 500}});
  expect(near(s.poses[0].angle, -.2, 1e-6) && near(s.poses[0].effort, 2 * 9.81, 1e-3));
  // Passive damping: the speed under gravity tends to m g / d.
  r.stop();
  cart.damping = 40;
  r.apply(r.snapshot().stamp, {{h, cart}});
  r.start();
  s = r.step(r.snapshot().stamp, 45);
  expect(near(s.poses[0].rate, -2 * 9.81 / 40, 1e-3));
  // Excluded pairs pass through each other, all others collide.
  r.stop();
  Entity shelf;
  shelf.instance = "shelf";
  shelf.shape = "box";
  shelf.position = {.4, 0, -.3};
  r.apply(r.snapshot().stamp, {{{}, shelf}});
  r.start();
  expect(near(r.step(r.snapshot().stamp, 240).poses[0].angle, -.1, .01));
  r.stop();
  lamp.exclude = {"nobody"};
  reject([&] { r.apply(r.snapshot().stamp, {{l, lamp}}); });
  lamp.exclude = {"shelf"};
  r.apply(r.snapshot().stamp, {{l, lamp}});
  r.start();
  expect(near(r.step(r.snapshot().stamp, 240).poses[0].angle, -.5, .01));
  // Copies keep the arrangement.
  auto twin = r.fork();
  expect(twin->step(twin->snapshot().stamp, 1).stats.contacts == 0);
}
int main() try {
  std::cout.precision(9);
  drives();
  articulation();
  rigs();
  kinematics();
  contacts();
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
