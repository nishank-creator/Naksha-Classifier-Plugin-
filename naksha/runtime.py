"""Check that the host application provides the required libraries."""
from importlib import import_module
import sys

HOST_MODULES = ('numpy', 'scipy.spatial', 'scipy.sparse.csgraph', 'laspy', 'PySide6.QtCore')


def verify_host_runtime():
    for name in HOST_MODULES:
        try:
            import_module(name)
        except (ImportError, OSError, ValueError) as exc:
            repair = ('Repair or update the Naksha installation. A separate Python installation is not required.'
                      if getattr(sys, 'frozen', False) else
                      'Install the library in the same Python environment used to run Naksha.')
            raise RuntimeError(f"Naksha could not load the required host library '{name}'. "
                               f'{repair}\n{exc}') from exc
