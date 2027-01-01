# SPDX-License-Identifier: LGPL-3.0-or-later
# Writes OUTPUT, a header with a digest of the C++ sources under SOURCE_DIR:
# the SHA-256 of the lines "name sha256" of src/*.cpp, *.h and *.hpp,
# include/cripser.h and CMakeLists.txt, sorted by name.  cripser/_build_check.py computes the same.
file(GLOB names RELATIVE "${SOURCE_DIR}"
     "${SOURCE_DIR}/src/*.cpp" "${SOURCE_DIR}/src/*.h" "${SOURCE_DIR}/src/*.hpp")
list(APPEND names CMakeLists.txt include/cripser.h)
list(SORT names COMPARE STRING CASE SENSITIVE)
set(lines "")
foreach(name IN LISTS names)
    file(SHA256 "${SOURCE_DIR}/${name}" hash)
    string(APPEND lines "${name} ${hash}\n")
endforeach()
string(SHA256 digest "${lines}")
set(text "#define CRIPSER_SOURCE_DIGEST \"${digest}\"\n")
set(old "")
if(EXISTS "${OUTPUT}")
    file(READ "${OUTPUT}" old)
endif()
# An unchanged header keeps its time, so nothing is compiled again.
if(NOT text STREQUAL old)
    file(WRITE "${OUTPUT}" "${text}")
endif()
