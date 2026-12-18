#include "slai_engine/runtime.hpp"
#include <charconv>
#include <iostream>
using namespace se;
int main(int argc, char **argv) try {
  int n = 60;
  if (argc > 2)
    throw Error("usage: sengine-player [ticks]");
  if (argc == 2) {
    std::string arg = argv[1];
    auto end = arg.data() + arg.size();
    auto [p, ec] = std::from_chars(arg.data(), end, n);
    if (p != end || ec != std::errc{})
      throw Error("invalid ticks");
  }
  Runtime w;
  Entity floor, ball;
  floor.instance = "floor";
  floor.shape = "box";
  floor.position = {0, 0, -.1};
  floor.size = {2, 2, .1};
  ball.instance = "ball";
  ball.shape = "sphere";
  ball.mass = 1;
  ball.position = {0, 0, 2};
  w.apply(w.snapshot().stamp, {{{}, floor}, {{}, ball}});
  w.start();
  auto snap = w.step(w.snapshot().stamp, n);
  std::cout.precision(17);
  std::cout << "{\"intelligence\":false,\"tick\":" << snap.stamp.tick
            << ",\"z_m\":" << snap.poses[1].world[11] << "}\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
