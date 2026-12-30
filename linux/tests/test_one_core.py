"""All of Ashen works through one core, mac/studio/crew.py. Nothing beside it may start helpers or say how many it wants."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
CORE = {f"mac/studio/{name}.py" for name in ("crew", "once", "machine", "threads")}
# These wait for something while the work goes on: a film being written, a window, the network. None is there for speed.
WAITING = {"linux/encode.py", "mac/encode.py", "mac/ashen_core/ordered_v1.py", "mac/studio/live.py", "mac/studio/listen.py", "mac/studio/update.py",
           "linux/lib/media.py", "gpu/video.py"}
# These start Python once more for something that goes on by itself: a film, a look for news, a shot asked for its length.
# The GPU dependency test launches the CLI with site packages disabled.
ASIDE = {"gpu/test_backend.py", "mac/studio/film.py", "mac/studio/listen.py", "mac/studio/update.py"}
POOLS = {"ThreadPoolExecutor", "ProcessPoolExecutor", "InterpreterPoolExecutor", "ThreadPool", "Pool", "Process", "Thread", "Timer",
         "start_new_thread", "start_joinable_thread", "to_thread", "run_in_executor", "forkpty"}
COUNTS = {"cpu_count", "process_cpu_count", "sched_getaffinity", "cores", "seats"}


def faults(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            asked = {a.name for a in node.names} if (getattr(node, "module", "") or "").split(".")[-1] in ("machine", "os") else set()
            if asked & COUNTS: yield node.lineno, "counts the cores itself"
            names = {a.name.split(".")[0] for a in node.names} | {(getattr(node, "module", "") or "").split(".")[0]}
            if names & (POOLS | {"multiprocessing", "fork"}): yield node.lineno, "starts workers of its own"
        if isinstance(node, ast.Attribute) and (node.attr in POOLS or node.attr == "fork" and getattr(node.value, "id", "") == "os"): yield node.lineno, "starts workers of its own"
        if isinstance(node, ast.Attribute) and node.attr == "executable": yield node.lineno, "starts another Python"
        if isinstance(node, ast.Attribute) and node.attr in COUNTS: yield node.lineno, "counts the cores itself"
        if isinstance(node, ast.keyword) and node.arg in ("workers", "max_workers", "n_jobs"):
            try: ast.literal_eval(node.value)
            except ValueError: continue
            yield node.value.lineno, "names a number of workers"


class OneCore(unittest.TestCase):
    def test_all_work_goes_through_it(self):
        found = []
        for folder in ("mac", "linux", "gpu"):
            for path in sorted((ROOT/folder).rglob("*.py")):
                here = path.relative_to(ROOT).as_posix()
                if here in CORE | WAITING or "/tests/" in here or "site-packages" in here: continue
                found += [f"{here}:{line} {what}" for line, what in sorted(set(faults(path.read_text())))
                          if here not in ASIDE or what != "starts another Python"]
        self.assertFalse(found, "\nGive this work to the core. from .crew import each, every, once, hands\n"+"\n".join(found))


if __name__ == "__main__":
    unittest.main()
