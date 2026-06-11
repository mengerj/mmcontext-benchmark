"""Container execution for external competitor tools.

Each external tool (CellWhisperer, SCSA) ships as its own image with a
self-contained entrypoint under this package. :class:`ContainerRunner` launches
them via Docker or Apptainer.
"""

from mmcontext_benchmark.containers.runner import ContainerConfig, ContainerRunner

__all__ = ["ContainerRunner", "ContainerConfig"]
