# Compile the explicitly enumerated empty module translation units.
# Backends, Python bindings and player targets are not yet implemented.
add_library(sengine_core STATIC
    src/runtime/runtime.cpp
    src/world/world.cpp
    src/rendering/rendering.cpp
    src/physics/physics.cpp
    src/animation/animation.cpp
    src/navigation/navigation.cpp
    src/sensors/sensors.cpp
    src/gameplay/gameplay.cpp
    src/audio/audio.cpp
    src/input/input.cpp
    src/serialization/serialization.cpp
)
target_include_directories(sengine_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(sengine_core PUBLIC cxx_std_20)
set_target_properties(sengine_core PROPERTIES CXX_EXTENSIONS OFF)
