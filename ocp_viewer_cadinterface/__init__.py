"""Show any object that implements ``__cad_interface__`` in the OCP viewers.

Installing the package is all it takes: the viewers import
``ocp_viewer_cadinterface.show`` through its entry point. This module imports
nothing, so that importing the package registers nothing.
"""

from ._version import __version__

__all__ = ["__version__"]
