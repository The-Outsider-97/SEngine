#pragma once
#include "world.hpp"
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
namespace se {
class Physics;
class Runtime {
  using Clock = std::chrono::steady_clock;
  const std::thread::id owner = std::this_thread::get_id();
  Config cfg;
  Scene scene;
  // The compiled scene at tick 0, and the state that runs from it.
  std::shared_ptr<const Physics> fresh;
  std::unique_ptr<Physics> backend;
  Snapshot latest;
  std::atomic<bool> cancelled = false;
  bool running = false;
  Clock::time_point last;
  double debt = 0;
  void check() const;
  void require(Stamp) const;
  void install(Scene, Stamp);
  void begin(Stamp);
  Runtime(Config, Id world);

public:
  explicit Runtime(Config = {});
  ~Runtime();
  std::vector<Handle> apply(Stamp, const std::vector<Edit> &);
  std::unique_ptr<Runtime> clone() const;
  // A separate world that continues from the current state of this run.
  std::unique_ptr<Runtime> fork() const;
  void start();
  void stop();
  void reset();
  void resume();
  void pause();
  void cancel() noexcept { cancelled.store(true); }
  Snapshot snapshot() const;
  Snapshot step(Stamp, int, const std::vector<Force> &actions = {},
                const std::vector<Motion> &motions = {},
                const std::vector<Drive> &drives = {});
  int pump();
  std::optional<Hit> ray(Vec, Vec) const;
  std::vector<Contact> contacts() const;
  int render_probe() const;
};
} // namespace se
