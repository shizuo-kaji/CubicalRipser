"""The T-construction under its former module name.

``cripser.tcripser.computePH`` is ``cripser.computePH_T``. The extension
module ``cripser._cripser`` computes both constructions.
"""

from ._cripser import computePH_T as computePH, __version__  # type: ignore  # noqa: F401

__all__ = ["computePH"]
