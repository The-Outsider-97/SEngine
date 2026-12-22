#include "slai_engine/runtime.hpp"
#include "slai_engine/physics.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
namespace se {
namespace {
Id unique() {
  static std::atomic<Id> serial{1};
  return serial.fetch_add(1);
}
} // namespace
Runtime::Runtime(Config c) : cfg(c) {
  if (!(c.dt >= .0001 && c.dt <= .05 && c.substeps >= 1 && c.substeps <= 16))
    throw Error("invalid step configuration");
  for (double x : c.gravity)
    if (!(std::abs(x) <= 100))
      throw Error("invalid gravity");
  for (double x : c.wind)
    if (!(std::abs(x) <= 100))
      throw Error("invalid wind");
  if (!(c.density >= 0 && c.density <= 2000 && c.viscosity >= 0 && c.viscosity <= 10))
    throw Error("invalid air");
  install({}, {unique(), 0, 0, 0});
}
// Without a scene yet, for copies that bring their own.
Runtime::Runtime(Config c, Id world) : cfg(c) { latest.stamp = {world, 0, 0, 0}; }
Runtime::~Runtime() = default;
void Runtime::check() const {
  if (owner != std::this_thread::get_id())
    throw Conflict("wrong runtime thread");
}
void Runtime::require(Stamp v) const {
  check();
  if (v != latest.stamp)
    throw Conflict("stale command");
}
void Runtime::install(Scene s, Stamp v) {
  validate(s, v.world);
  auto candidate = std::make_shared<const Physics>(s, v.world, cfg);
  scene = std::move(s);
  fresh = std::move(candidate);
  begin(v);
}
// Back to tick 0 of the present scene without compiling it again.
void Runtime::begin(Stamp v) {
  backend = std::make_unique<Physics>(*fresh, scene, v.world);
  latest = backend->observe(scene, v);
  cancelled = false;
  running = false;
  debt = 0;
}
std::vector<Handle> Runtime::apply(Stamp v, const std::vector<Edit> &edits) {
  require(v);
  if (v.run || edits.empty() || edits.size() > slot_budget)
    throw Conflict("invalid authoring batch");
  Scene s = scene;
  std::vector<Handle> result;
  for (auto &edit : edits) {
    if (edit.target) {
      auto h = *edit.target;
      lookup(s, v.world, h);
      s[h.slot].entity = edit.value;
      if (!edit.value)
        ++s[h.slot].generation;
      else
        result.push_back(h);
    } else {
      if (!edit.value)
        throw Error("empty edit");
      Id i = 0;
      while (i < s.size() && s[i].entity)
        i++;
      if (i >= slot_budget)
        throw Error("entity budget");
      if (i == s.size())
        s.emplace_back();
      s[i].entity = edit.value;
      result.push_back({v.world, i, s[i].generation});
    }
  }
  ++v.revision;
  install(std::move(s), v);
  return result;
}
std::unique_ptr<Runtime> Runtime::clone() const {
  check();
  std::unique_ptr<Runtime> copy(new Runtime(cfg, unique()));
  auto s = scene;
  auto v = copy->latest.stamp;
  v.revision = latest.stamp.revision;
  for (auto &slot : s)
    if (slot.entity && slot.entity->parent)
      slot.entity->parent->world = v.world;
  copy->scene = std::move(s);
  copy->fresh = fresh; // begin takes a copy for the new world
  copy->begin(v);
  return copy;
}
std::unique_ptr<Runtime> Runtime::fork() const {
  check();
  if (!latest.stamp.run)
    throw Conflict("start first");
  std::unique_ptr<Runtime> copy(new Runtime(cfg, unique()));
  auto world = copy->latest.stamp.world;
  copy->scene = scene;
  for (auto &slot : copy->scene)
    if (slot.entity && slot.entity->parent)
      slot.entity->parent->world = world;
  copy->fresh = fresh;
  copy->backend = std::make_unique<Physics>(*backend, copy->scene, world);
  copy->latest = latest;
  copy->latest.stamp.world = world;
  copy->latest.stamp.run = unique();
  copy->backend->rename(copy->latest);
  copy->latest.events.clear();
  return copy;
}
void Runtime::start() {
  check();
  if (!latest.stamp.run)
    reset();
}
void Runtime::reset() {
  check();
  begin({latest.stamp.world, unique(), 0, latest.stamp.revision});
}
void Runtime::stop() {
  check();
  if (latest.stamp.run)
    begin({latest.stamp.world, 0, 0, latest.stamp.revision});
}
void Runtime::resume() {
  check();
  if (!latest.stamp.run)
    throw Conflict("start first");
  if (!running) {
    last = Clock::now();
    running = true;
  }
}
void Runtime::pause() {
  check();
  running = false;
}
Snapshot Runtime::snapshot() const {
  check();
  return latest;
}
Snapshot Runtime::step(Stamp v, int n, const std::vector<Force> &forces,
                       const std::vector<Motion> &motions,
                       const std::vector<Drive> &drives) {
  require(v);
  if (!v.run || n < 1 || n > 10000 || forces.size() > slot_budget ||
      motions.size() > slot_budget || drives.size() > slot_budget)
    throw Error("invalid step job");
  std::vector<Event> events;
  for (int i = 0; i < n; ++i) {
    if (cancelled.exchange(false))
      throw Conflict("job cancelled between ticks");
    try {
      backend->advance(scene, v.world, forces, motions, drives);
      ++v.tick;
      latest = backend->observe(scene, v);
      if (events.size() + latest.events.size() > 65536)
        throw Error("event budget exceeded at committed tick");
      events.insert(events.end(), latest.events.begin(), latest.events.end());
    } catch (const Error &e) {
      std::clog << "SEngine tick " << latest.stamp.tick << ": " << e.what()
                << '\n';
      throw;
    }
  }
  latest.events = std::move(events);
  return latest;
}
int Runtime::pump() {
  check();
  if (!running)
    return 0;
  auto now = Clock::now();
  debt = std::min(8 * cfg.dt,
                  debt + std::chrono::duration<double>(now - last).count());
  last = now;
  int count = int(debt / cfg.dt);
  if (count) {
    step(latest.stamp, count);
    debt -= count * cfg.dt;
  }
  return count;
}
std::optional<Hit> Runtime::ray(Vec o, Vec d) const {
  check();
  return backend->ray(o, d);
}
std::vector<Contact> Runtime::contacts() const {
  check();
  return backend->contacts();
}
int Runtime::render_probe() const {
  check();
  return backend->render_probe();
}
} // namespace se
