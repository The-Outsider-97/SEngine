add_library(sengine_core STATIC
    src/animation/animation.cpp
    src/runtime/runtime.cpp
    src/serialization/serialization.cpp
    src/world/world.cpp
    src/rendering/rendering.cpp
    src/physics/physics.cpp
)
target_include_directories(sengine_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(sengine_core PUBLIC cxx_std_20)
set_target_properties(sengine_core PROPERTIES CXX_EXTENSIONS OFF)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
 "from importlib.metadata import distribution; print(distribution('mujoco').locate_file('mujoco'))"
 OUTPUT_VARIABLE MJ OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
add_library(mujoco SHARED IMPORTED)
target_include_directories(mujoco INTERFACE "${MJ}/include")
if(MSVC)
 # The Windows wheel contains the DLL without an import library.
 set(dll "${MJ}/mujoco.dll")
 execute_process(COMMAND "${CMAKE_LINKER}" /dump /exports "${dll}"
   OUTPUT_VARIABLE exports COMMAND_ERROR_IS_FATAL ANY)
 string(REGEX MATCHALL "[ 	](mj[a-zA-Z0-9_]+)" entries "${exports}")
 list(JOIN entries "\n" symbols)
 file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/mujoco.def" "LIBRARY mujoco.dll\nEXPORTS\n${symbols}\n")
 execute_process(COMMAND "${CMAKE_AR}" /def:mujoco.def /machine:x64 /out:mujoco.lib
   WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" COMMAND_ERROR_IS_FATAL ANY)
 set_target_properties(mujoco PROPERTIES IMPORTED_LOCATION "${dll}"
   IMPORTED_IMPLIB "${CMAKE_CURRENT_BINARY_DIR}/mujoco.lib")
elseif(APPLE)
 set_target_properties(mujoco PROPERTIES IMPORTED_LOCATION "${MJ}/libmujoco.3.3.7.dylib")
else()
 set_target_properties(mujoco PROPERTIES IMPORTED_LOCATION "${MJ}/libmujoco.so.3.3.7")
endif()
set_target_properties(sengine_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(sengine_core PUBLIC mujoco)
add_executable(sengine-player player/main.cpp)
target_link_libraries(sengine-player PRIVATE sengine_core)
if(SENGINE_PYTHON)
 find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
 find_package(pybind11 CONFIG REQUIRED)
 pybind11_add_module(_native NO_EXTRAS bindings/python/module.cpp)
 target_link_libraries(_native PRIVATE sengine_core)
 set_target_properties(_native PROPERTIES BUILD_WITH_INSTALL_RPATH ON
 INSTALL_RPATH "$ORIGIN/../mujoco" LIBRARY_OUTPUT_DIRECTORY "${EXTENSION_DIR}" LIBRARY_OUTPUT_DIRECTORY_RELEASE "${EXTENSION_DIR}")
endif()
if(BUILD_TESTING)
 add_executable(runtime_test ../tests_c/runtime.cpp)
 target_link_libraries(runtime_test PRIVATE sengine_core)
 add_test(NAME runtime COMMAND runtime_test)
 add_test(NAME player COMMAND sengine-player 60)
endif()

if(MSVC)
 add_custom_command(TARGET sengine-player POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
  "${dll}" "$<TARGET_FILE_DIR:sengine-player>")
 if(BUILD_TESTING)
  add_dependencies(runtime_test sengine-player)
 endif()
endif()
