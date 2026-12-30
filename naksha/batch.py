"""Background PRJ copies with bounded concurrency and per-file CPU budgets."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from threading import Lock

from . import threads
from .host import PrjFileSession


def capacity(paths, cpu):
    # Reserve working space for TINs, raster layers, arrays and LAZ buffers.
    # This is an admission estimate, not an allocator or OS memory limit.
    import laspy
    try:
        import psutil
        available = int(psutil.virtual_memory().available * 0.6)
    except ImportError:
        return 1
    cap = int(os.getenv("NAKSHA_PLUGIN_BATCH_MB", "0")) * 1024**2
    if cap > 0:
        available = min(cap, available)
    largest = 0
    for path in paths:
        with laspy.open(path) as src:
            largest = max(largest, int(src.header.point_count))
    estimate = 512 * 1024**2 + largest * 448
    return max(1, min(2, cpu, len(paths), available // estimate))


def run(paths, destinations, classify, check, progress):
    paths = list(paths)
    if len({os.path.normcase(os.path.realpath(path)) for path in paths}) != len(paths):
        raise ValueError("Duplicate PRJ file selected")
    cpu = threads.count()
    workers = capacity(paths, cpu)
    values = [0] * len(paths)
    lock = Lock()

    def process(i):
        check()
        session = PrjFileSession(None, paths[i])
        def emit(value, text):
            check()
            with lock:
                values[i] = max(values[i], int(value))
                progress(sum(values) // len(paths),
                         f"PRJ {i+1}/{len(paths)} {os.path.basename(paths[i])} | {text}")
        try:
            with threads.budget(cpu // workers):
                before, after, report = classify(session, emit)
                check()
                changed = session.apply(before, after, destinations,
                                        progress=lambda f, text: emit(95 + 5*f, text))
                return session.output_path, changed
        finally:
            session.close()

    results = [None] * len(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process, i): i for i in range(len(paths))}
        try:
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        except Exception:
            for task in futures:
                task.cancel()
            raise
    return results
