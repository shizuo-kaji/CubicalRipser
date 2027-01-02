# SPDX-License-Identifier: LGPL-3.0-or-later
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

option(BUILD_PYTHON "Build the Python extension" ON)
option(BUILD_C_API "Build the shared library with a C interface" OFF)

# Include directories
include_directories("src/")

# Every binary holds a digest of the sources, by which the Python package and
# the tests recognize one built from other sources.  The digest is computed at
# every build, and its header changes only with the sources; every object
# includes it, and so is compiled again, since a synced file can change and
# still be older than the object built from its previous contents.
set(CRIPSER_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_target(source_digest
    COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DOUTPUT=${CRIPSER_GENERATED_DIR}/source_digest.h"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/source_digest.cmake"
    BYPRODUCTS "${CRIPSER_GENERATED_DIR}/source_digest.h"
    VERBATIM)
function(cripser_add_source_digest target)
    target_include_directories(${target} PRIVATE "${CRIPSER_GENERATED_DIR}")
    add_dependencies(${target} source_digest)
    if(MSVC)
        # Use the conforming lambda processor for C++17 constexpr captures.
        target_compile_options(${target} PRIVATE /FIsource_digest.h /Zc:lambda /utf-8)
    else()
        target_compile_options(${target} PRIVATE "SHELL:-include source_digest.h")
    endif()
endfunction()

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
cripser_add_source_digest(mylib)

# The computation uses std::thread (parallel.h, ph_2d.cpp).
find_package(Threads REQUIRED)
target_link_libraries(mylib PUBLIC Threads::Threads)

if(BUILD_PYTHON)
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

    # Only the Python bindings expose Euler curves, representative cycles and
    # zigzag persistence.
    add_library(python_algorithms OBJECT
        src/betti_numbers.cpp
        src/euler_curve.cpp
        src/representatives.cpp
        src/vectorization.cpp
        src/zigzag.cpp
        src/zigzag_reduction.cpp
        src/zigzag_runs.cpp
    )
    cripser_add_source_digest(python_algorithms)

    # Python module using nanobind, for both constructions. STABLE_ABI lets a
    # single wheel built on Python ≥3.12 cover all newer CPython versions
    # (Limited API / abi3).
    nanobind_add_module(_cripser STABLE_ABI src/cubicalripser_pybind.cpp src/zigzag_pybind.cpp)
    target_link_libraries(_cripser PRIVATE mylib python_algorithms)
    cripser_add_source_digest(_cripser)

    # setup.py packages this target, including with multi-config generators.
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/_cripser-$<CONFIG>.path"
                  CONTENT "$<TARGET_FILE:_cripser>")

    # Inject package version from setup.py if provided
    if(DEFINED CRIPSER_VERSION)
      message(STATUS "Injecting version ${CRIPSER_VERSION} into the extension")
      target_compile_definitions(_cripser PRIVATE VERSION_INFO="${CRIPSER_VERSION}")
    endif()
    set_target_properties(python_algorithms _cripser PROPERTIES FOLDER "cripser")
endif()

# Command-line executables: the V-construction, and the T-construction
add_executable(cubicalripser src/cubicalripser.cpp src/image_io.cpp)
target_link_libraries(cubicalripser PRIVATE mylib)
cripser_add_source_digest(cubicalripser)

add_executable(tcubicalripser src/cubicalripser.cpp src/image_io.cpp)
target_link_libraries(tcubicalripser PRIVATE mylib)
target_compile_definitions(tcubicalripser PRIVATE CRIPSER_TCONSTRUCTION)
cripser_add_source_digest(tcubicalripser)

include(GNUInstallDirs)
install(TARGETS cubicalripser tcubicalripser RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES LICENSE COPYING LICENSES/npy.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/cripser)

if(BUILD_C_API)
    add_library(cripser_c SHARED src/cripser_c.cpp)
    target_link_libraries(cripser_c PRIVATE mylib)
    cripser_add_source_digest(cripser_c)
    target_include_directories(cripser_c PUBLIC include)
    target_compile_definitions(cripser_c PRIVATE CRIPSER_C_EXPORTS)
    set_target_properties(cripser_c PROPERTIES OUTPUT_NAME cripser
                          CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    # Keep the static C++ implementation out of the shared library's public ABI.
    if(APPLE)
        target_link_options(cripser_c PRIVATE
            "LINKER:-exported_symbol,_cripser_abi_version"
            "LINKER:-exported_symbol,_cripser_options_init"
            "LINKER:-exported_symbol,_cripser_compute_ph"
            "LINKER:-exported_symbol,_cripser_compute_ph_f32"
            "LINKER:-exported_symbol,_cripser_free_result")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(exports "${CMAKE_CURRENT_BINARY_DIR}/cripser.map")
        file(GENERATE OUTPUT "${exports}"
             CONTENT "{ global: cripser_abi_version; cripser_options_init; cripser_compute_ph; cripser_compute_ph_f32; cripser_free_result; local: *; };\n")
        target_link_options(cripser_c PRIVATE "LINKER:--version-script,${exports}")
        set_property(TARGET cripser_c APPEND PROPERTY LINK_DEPENDS "${exports}")
    endif()

    install(TARGETS cripser_c
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES include/cripser.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

    include(CTest)
    if(BUILD_TESTING)
        enable_language(C)
        add_executable(c_api_smoke tests/c_api_smoke.c)
        target_compile_features(c_api_smoke PRIVATE c_std_99)
        target_link_libraries(c_api_smoke PRIVATE cripser_c)
        add_test(NAME c_api_smoke COMMAND c_api_smoke)
    endif()
endif()

# Optional: Group libraries and executables in folders in IDEs
set_target_properties(mylib cubicalripser tcubicalripser PROPERTIES FOLDER "cripser")
