# Native qualification · 18 December 2026

SEngine base 6ac150f497fcc3b91a00dd3198edb927ec403965. SLAI lock ffc6e109d6c00e6747fe8d3c179e266a44be3d82. Linux x86-64, Intel Xeon Platinum 8573C as exposed by the host, GCC 14.2.0, CPython 3.12.16, MuJoCo 3.3.7, pybind11 2.13.6. No upstream files changed.

## Reproduction

From SEngine, with the upstream checkout and two virtual environments prepared as in [worker setup](../SLAI_INTEGRATION.md), the local editor environment was named appenv. Both environments used requirements-worker.txt.

```bash
export SLAI_ROOT=$(realpath ../SLAI)
export SLAI_WORKER_PYTHON=$(realpath ../worker)/bin/python
pip wheel --no-deps . -w ../dist
for d in appenv worker; do
  ../$d/bin/pip install --no-deps --force-reinstall ../dist/*.whl
  ../$d/bin/pip check
done
../appenv/bin/sengine schema | cmp - api/schemas/v1.json
../appenv/bin/python -m unittest discover -s tests_py -v
cmake --preset native
cmake --build --preset native -j2
ctest --test-dir build/native --output-on-failure
for sanitizer in address,undefined thread; do
  dir=build/check-$sanitizer
  cmake -S . -B "$dir" -DCMAKE_CXX_FLAGS="-g -fsanitize=$sanitizer -fno-omit-frame-pointer -no-pie"
  cmake --build "$dir" -j3
  ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir "$dir" --output-on-failure
done
for n in 1 16; do ../appenv/bin/python tests_py/benchmark_native.py "$n"; done
```

82 tests passed in 42.960 s with zero skips, including real worker creation, missing key, stale response, cancelled request, governed native predictions, mask changes and reset before execution. Both dependency checks and schema comparison passed. Both CTest cases passed in each of Debug, ASan/UBSan and TSan. The prebuilt solver was outside compiler instrumentation. No remote CI, upstream full suite, other Python version or other OS is covered.

## Purpose and error limits

These are small, single-owner regression scenarios for interactive mechanics. Acceptance bounds cover numerical discretization and compliant constraints. No experimental validation against physical apparatus was performed.

| Scenario | Criterion | Observation |
| --- | --- | --- |
| 1 kg sphere from z=2 m, 24 ticks, 4 substeps per tick | At 0.4 s, height within 0.009 m and velocity within 1e-10 m/s of analytic free fall | Native player and installed CLI both gave 1.207025 m, velocity −3.924 m/s from CLI. Semi-implicit Euler predicts the observed −0.008175 m position bias |
| Rest on box at z=0 | Radius 0.1 m, centre error ≤0.002 m and vertical speed <0.001 m/s after 264 ticks | Passed |
| 1 kg arm, 1 m lever, 0.5 rad limit, 180 ticks | 0.48–0.53 rad after settling | 0.500331 rad printed on all five resets |
| Trigger, ray and material response | Trigger entry then exit before contact. Sphere ray within 1e-9 m, static tetrahedron within 1e-6 m. Sliding velocity reduction >0.2 m/s and rebound increase >0.05 m | Passed |
| 180 discrete actions | Same seed 91 and command stream yield identical numeric observations on this build. Seed 92 changes the trace | Passed |

## Release wheel benchmark

Compiler flags -O3 -DNDEBUG -std=c++20 -fPIC. One owner thread, no render or worker. One static floor and either one sphere or a 4×4 array at 0.35 m spacing. Each 1 kg sphere starts at z=2 m. Warm up 300 ticks, time 3,000 individual steps including binding and snapshot return. RSS includes the interpreter. These are local samples on a shared host.

| Spheres | Median µs | p95 µs | Ticks/s | Peak RSS KiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13.211 | 18.703 | 52,236 | 15,340 |
| 16 | 183.890 | 350.916 | 4,560 | 15,464 |

For comparable machines investigate a median over 1.5× baseline (19.82 or 275.84 µs) or peak RSS over 1.25× baseline across three repeats. Rebaseline on dedicated hardware before enforcing CI limits. During concurrent builds an earlier 16-body p95 reached 1,474 µs. Do not equate step throughput with displayed frame rate.

## Failures and limitations

* The first prediction was blocked by GOV-CAP-13 and GOV-LAW-04 when the classifier received a mix of numeric inputs and generated execution metadata. The final request classifies all numeric user inputs and includes the generated payload in the scoped resource digest. The same pinned gate accepted the bounded fixture. No policy override was applied.
* An initial user-site installation caused two isolated CLI failures. Reinstalling the wheel into dedicated environments fixed both. No test exclusion was used.
* LeakSanitizer failed under host tracing with detect_leaks=1. The memory-access and undefined-behaviour checks were repeated with leak scanning disabled. A separate loop of 1,001 resets with ten drop ticks per reset reported the same peak RSS of 12,008 KiB at indices 100 and 1,000. This observation cannot exclude leaks. Repeat leak scanning on a compatible runner.
