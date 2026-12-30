"""Threads for work that numpy, SciPy or the chip does in one long call, during which Python is free for the others.
Whatever runs in Python itself goes through crew.py. Each thread but the first holds a core that nobody has, as a helper does, so
threads that start threads, and other runs beside this one, share what is left."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import sys
from threading import Lock

from .machine import cores, held


def together(work, items, most=None):
    """What [work(i) for i in items] gives, side by side, `most` of them at once where each one holds much memory."""
    items = list(items)
    with held(min(len(items), most or len(items))-1) as more:
        if not more: return [work(i) for i in items]
        from ready import inherit_arrays
        def one(item):
            try: return work(item)
            except MemoryError as exc:
                from .agent import too_large
                exc.reason = too_large(exc)                  # the refusal belongs to this thread
                raise
        # A direct Python launcher such as gpu may have started without -X thread_inherit_context.
        with ThreadPoolExecutor(1+more, initializer=None if sys.flags.thread_inherit_context else inherit_arrays) as pool:
            return list(pool.map(one, items))


class Library(ct.CDLL):
    """A library compiled with linux/native/dispatch, whose loops run in threads of its own. While any call into it goes on,
    it holds the cores that nobody has, and all its loops share them."""

    def __init__(self, path):
        super().__init__(str(path))
        door, taken, calls, crew = Lock(), ExitStack(), 0, self.ashen_crew

        class Call(self._FuncPtr):
            _flags_, _restype_ = self._FuncPtr._flags_, self._FuncPtr._restype_

            def __call__(call, *args):
                nonlocal calls
                with door:
                    try:
                        more = taken.enter_context(held(cores()))
                        crew(more)
                        taken.callback(crew, -more)
                        calls += 1
                    except BaseException:
                        if not calls: taken.close()
                        raise
                try: return super().__call__(*args)
                finally:
                    with door:
                        calls -= 1
                        if not calls: taken.close()
        self._FuncPtr = Call


def batches(n, size=50000):
    """n rows in pieces that keep a core busy for a while and stay near it."""
    return [slice(i, min(i+size, n)) for i in range(0, n, size)]
