"""Background threads and the main thread.

Blender data may only be touched on the main thread. _call_on_main lets
background code ask the main thread to do a piece of Blender work and wait for
it; _note shows live progress from the job running on this thread.
"""

import queue
import threading

from .errors import ServiceError


_MAIN_CALLS = queue.Queue()


def _call_on_main(fn, *args, timeout=180):
    """Run fn on Blender's main thread (rendering must) and wait for it. From the main thread
    itself (tests, timers) it simply calls fn."""
    if threading.current_thread() is threading.main_thread():
        return fn(*args)
    box, ev = {}, threading.Event()
    _MAIN_CALLS.put((fn, args, box, ev))
    if not ev.wait(timeout):
        raise ServiceError("Blender's main thread didn't answer in time")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _drain_main_calls():
    while True:
        try:
            fn, args, box, ev = _MAIN_CALLS.get_nowait()
        except queue.Empty:
            return
        try:
            box["value"] = fn(*args)
        except Exception as e:  # handed back to the waiting thread
            box["error"] = e
        finally:
            ev.set()


_TLS = threading.local()  # per-job hooks: .note(text) shows live progress under the status


def _note(text):
    fn = getattr(_TLS, "note", None)
    if fn:
        try:
            fn(text)
        except Exception:
            pass
