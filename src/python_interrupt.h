/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* Ctrl-C during a computation called from Python (see interrupt.h). */

#pragma once

#include <nanobind/nanobind.h>

#include "interrupt.h"

// Remembers Python's main thread, the only one that handles signals.  Called
// once, when the module is loaded.
void remember_main_thread();
bool on_main_thread();

// Runs f(interrupt) without the GIL.  On Python's main thread, a signal whose
// handler raises, as that of Ctrl-C does, ends f and raises here.
template <typename F> auto without_gil(F &&f) {
  cubicalripser::Interrupt signals([] {
    nanobind::gil_scoped_acquire gil;
    return PyErr_CheckSignals() != 0;
  });
  try {
    nanobind::gil_scoped_release no_gil;
    return f(on_main_thread() ? &signals : nullptr);
  } catch (const cubicalripser::Interrupted &) {
    throw nanobind::python_error(); // the exception of the handler
  }
}
