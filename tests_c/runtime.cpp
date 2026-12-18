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
int main() try {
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
