"""Human-in-the-loop governance for optimization strategies.

The package is deliberately an outer workflow layer.  It does not replace the
optimization, mapping, or LCIA engines; approved strategy versions are passed
back to those existing functions by :mod:`src.hitl.revalidate`.
"""

from .schema import (
    DECISIONS,
    DIMENSIONS,
    HITL_STATES,
    ChangeClass,
    ValidationError,
)

__all__ = [
    "DECISIONS",
    "DIMENSIONS",
    "HITL_STATES",
    "ChangeClass",
    "ValidationError",
]
