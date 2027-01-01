/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* image_io.h

Input files of the command-line programs: NumPy (.npy), Perseus (.txt),
CSV (.csv) and DIPHA (.complex).
*/

#pragma once

#include <cstdint>
#include <string>
#include <vector>

enum file_format { DIPHA, PERSEUS, NUMPY, CSV };

// An input array: shape[a] for the dim axes (1 for the others), with axis 0
// varying fastest in `values` if fortran_order and the last axis otherwise.
struct InputImage {
  uint8_t dim{0};
  uint32_t shape[4]{1, 1, 1, 1};
  bool fortran_order{true};
  std::vector<double> values;
};

// Throws std::runtime_error for an unreadable or malformed file.
InputImage read_input_image(const std::string &filename, file_format format, double threshold);
