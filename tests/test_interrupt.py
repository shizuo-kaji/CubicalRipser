# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Ctrl-C stops a long computation (src/interrupt.h)."""

import subprocess
import sys

import pytest

SCRIPT = """
import gc, signal, sys, time
import numpy as np
import cripser

def interrupt_after(seconds):
    # By the system, as Ctrl-C comes: a Python thread could not run while the
    # lists are made.
    if sys.platform == "win32":
        import ctypes
        timer = ctypes.c_void_p()
        interrupt = ctypes.cast(ctypes.pythonapi.PyErr_SetInterrupt, ctypes.c_void_p)
        assert ctypes.windll.kernel32.CreateTimerQueueTimer(
            ctypes.byref(timer), None, interrupt, None, int(1000 * seconds), 0, 0)
    else:
        signal.signal(signal.SIGALRM, signal.default_int_handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)

noise = np.random.default_rng(0).random
cripser.computePH(noise((8, 8, 8)))
data = {data}
interrupt_after({delay})
start = time.perf_counter()
try:
    {call}
except KeyboardInterrupt:
    print("stopped")
else:
    print(f"finished in {{time.perf_counter() - start}} s")
assert gc.isenabled()
assert len(cripser.computePH(noise((8, 8, 8))))
"""


# Each of these takes a second or more.  In "lists", most of the time goes into
# the returned lists.
@pytest.mark.parametrize("data, call, delay", [
    ("noise((144, 144, 144))", "cripser.computePH(data, n_threads=1)", 0.2),
    ("noise((144, 144, 144))", "cripser.computePH(data, n_threads=1, coeff=3, periodic=True)", 0.2),
    ("noise((80, 80, 80))", "cripser.computePH(data, critical=False)", 0.2),
    ("noise((4000, 4000))", "cripser.computePH(data, n_threads=1)", 0.2),
    ("noise((4000, 4000))", "cripser.computePH(data, top_dim=True, embedded=True, n_threads=1)", 0.2),
    ("noise((1600, 1600))", "cripser.computePH(data, representatives=True, n_threads=1)", 0.2),
    ("noise((1600, 1600))", "cripser.computePH(data, representatives=True)", 1.0),
    ("noise((60, 320, 320)) < 0.5", "cripser.compute_zigzag(data)", 0.2),
    ("np.broadcast_to(noise(1), (4000, 1000, 1000))",
     "cripser.euler_curve(data, value_range=(0, 1))", 0.2),
    ("np.broadcast_to((noise(1024) < 0.5).view(np.uint8), (8000, 2000, 1024))",
     "cripser.betti_numbers(data, n_threads=1)", 0.2),
], ids=["3D", "3D periodic", "every cell", "2D", "2D top_dim", "representatives", "lists", "zigzag", "Euler curve", "Betti numbers"])
def test_interrupt(data, call, delay):
    out = subprocess.run([sys.executable, "-c", SCRIPT.format(data=data, call=call, delay=delay)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "stopped"
