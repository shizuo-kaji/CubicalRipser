# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Backward-compatible shim: ``import tcripser`` provides ``cripser.tcripser``.

Its ``computePH`` computes the T-construction, as ``cripser.computePH_T`` does.
"""

from cripser.tcripser import *  # noqa: F401,F403
