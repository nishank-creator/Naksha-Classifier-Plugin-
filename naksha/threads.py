"""One CPU thread budget for the whole plugin: 80% of the usable logical CPUs.

NAKSHA_PLUGIN_CPU_PERCENT changes the share (1-100). NAKSHA_PLUGIN_CPU_THREADS or
NAKSHA_PLUGIN_THREADS sets an exact count and takes precedence.
"""
import os
import threading
from contextlib import contextmanager

_local = threading.local()

DEFAULT_PERCENT = 80


def usable_cpus():
    """Logical CPUs this process may run on (respects affinity limits)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        pass
    try:
        import psutil
        return max(1, len(psutil.Process().cpu_affinity()))
    except Exception:
        return max(1, os.cpu_count() or 1)


def _env_number(name):
    raw = os.environ.get(name, '').strip()
    return int(raw) if raw.isdigit() and int(raw) >= 1 else None


@contextmanager
def budget(size, numba=True):
    previous = getattr(_local, 'size', None)
    _local.size = max(1, size)
    try:
        if numba:
            limit_numba()
        yield
    finally:
        _local.size = previous
        if numba:
            limit_numba()


def count():
    if getattr(_local, 'size', None) is not None:
        return _local.size
    return machine_budget()


def machine_budget():
    for name in ('NAKSHA_PLUGIN_CPU_THREADS', 'NAKSHA_PLUGIN_THREADS'):
        exact = _env_number(name)
        if exact:
            return min(exact, 256)
    percent = min(100, _env_number('NAKSHA_PLUGIN_CPU_PERCENT') or DEFAULT_PERCENT)
    return max(1, (usable_cpus() * percent + 50) // 100)


def limit_numba():
    """Apply the budget to Numba. The setting is local to the calling thread."""
    try:
        import numba
        numba.set_num_threads(max(1, min(count(), numba.config.NUMBA_NUM_THREADS)))
    except Exception:
        pass
