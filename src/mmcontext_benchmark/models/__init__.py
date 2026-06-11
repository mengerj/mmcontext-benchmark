"""Deprecated location. External-model integrations now live as *adapters*.

Use :mod:`mmcontext_benchmark.adapters` instead:

* ``mmcontext_benchmark.adapters.scsa.ScsaAdapter``
* ``mmcontext_benchmark.adapters.cellwhisperer.CellWhispererAdapter``

This module is kept only so old imports don't hard-crash; it re-exports the
adapters under their previous names.
"""

import warnings

warnings.warn(
    "mmcontext_benchmark.models is deprecated; use mmcontext_benchmark.adapters.",
    DeprecationWarning,
    stacklevel=2,
)

from mmcontext_benchmark.adapters.cellwhisperer import CellWhispererAdapter
from mmcontext_benchmark.adapters.scsa import ScsaAdapter

__all__ = ["ScsaAdapter", "CellWhispererAdapter"]
