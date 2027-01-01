# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The T-construction under its former module name.

``cripser.tcripser.computePH`` is ``cripser.computePH_T``. The extension
module ``cripser._cripser`` computes both constructions.
"""

from ._cripser import computePH_T as computePH, __version__  # type: ignore  # noqa: F401

__all__ = ["computePH"]
