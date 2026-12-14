# 3.26 for the SABIModule component of FindPython.
cmake_minimum_required(VERSION 3.26)

# Project settings
project(cripser LANGUAGES CXX)
# nanobind requires C++17 or newer.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Optimised unless another build type is given (setup.py passes Release or
# Debug; multi-config generators choose at build time).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# nanobind requires CMake's unified `Python` package (not legacy `Python3`)
# and the SABIModule component for STABLE_ABI / Limited API builds.
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)

# Locate nanobind installed by the active Python interpreter (declared in
# pyproject.toml's build-system.requires, so always available during builds).
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import nanobind, sys; sys.stdout.write(nanobind.cmake_dir())"
    OUTPUT_VARIABLE nanobind_DIR
    RESULT_VARIABLE _nanobind_status
)
if(NOT _nanobind_status EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind via the active Python interpreter (${Python_EXECUTABLE}). Install it with `pip install nanobind`.")
endif()
find_package(nanobind CONFIG REQUIRED)


# Include directories
include_directories("src/")

# Create static libraries
add_library(mylib STATIC
    src/compute_pairs.cpp
    src/compute_pairs_modp.cpp
    src/coboundary_enumerator.cpp
    src/coboundary_enumerator_periodic.cpp
    src/critical_pairs.cpp
    src/dense_cubical_grids.cpp
    src/joint_pairs.cpp
    src/persistence.cpp
    src/ph_2d.cpp
)

# Only the Python bindings expose representative cycles and zigzag persistence.
add_library(python_algorithms OBJECT
    src/representatives.cpp
    src/zigzag.cpp
    src/zigzag_reduction.cpp
    src/zigzag_runs.cpp
)

# The computation uses std::thread (parallel.h, ph_2d.cpp).
find_package(Threads REQUIRED)
target_link_libraries(mylib PUBLIC Threads::Threads)

# Python module using nanobind, for both constructions. STABLE_ABI lets a
# single wheel built on Python ≥3.12 cover all newer CPython versions
# (Limited API / abi3).
nanobind_add_module(_cripser STABLE_ABI src/cubicalripser_pybind.cpp src/zigzag_pybind.cpp)
target_link_libraries(_cripser PRIVATE mylib python_algorithms)

# setup.py packages this target, including with multi-config generators.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_cripser-$<CONFIG>.path"
              CONTENT "$<TARGET_FILE:_cripser>")

# Inject package version from setup.py if provided
if(DEFINED CRIPSER_VERSION)
  message(STATUS "Injecting version ${CRIPSER_VERSION} into the extension")
  target_compile_definitions(_cripser PRIVATE VERSION_INFO="${CRIPSER_VERSION}")
endif()

# Command-line executables: the V-construction, and the T-construction
add_executable(cubicalripser src/cubicalripser.cpp src/image_io.cpp)
target_link_libraries(cubicalripser PRIVATE mylib)

add_executable(tcubicalripser src/cubicalripser.cpp src/image_io.cpp)
target_link_libraries(tcubicalripser PRIVATE mylib)
target_compile_definitions(tcubicalripser PRIVATE CRIPSER_TCONSTRUCTION)

# Optional: Group libraries and executables in folders in IDEs
set_target_properties(mylib python_algorithms _cripser cubicalripser tcubicalripser PROPERTIES FOLDER "cripser")
