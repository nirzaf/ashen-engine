"""Many of something, on every core this machine has to spare. Nothing else in Ashen starts processes or threads for speed.

    from .crew import each, every, once
    houses = each(build_house, rows)             # what [build_house(r) for r in rows] gives, in that order
    houses = every(build_house, rows)            # the same, when they are wanted again later. See once.py

Write the work on one item as a plain function of a module, or a functools.partial of one: arguments in, arrays out, its own
seed, nothing shared written. Do not think about cores, sizes or batches. The first items are begun here and timed, and only
when the rest is worth it do other processes help. Arrays travel through shared memory. The first item that fails raises what
the plain loop raises. A call from inside another one is no different: whoever has nothing to do comes, at any depth. `flow` gives the
results one by one and holds few, and `several` takes calls of different functions. Long calls of numpy, SciPy or the chip go
side by side in threads with together() of threads.py. A library with threads of its own gets as many as hands() says."""
from collections import deque
from contextlib import contextmanager, suppress
from functools import cache, partial
from hashlib import blake2b
import os
import pickle
import select
import signal
import socket
import subprocess
import sys
import threading
from time import monotonic, process_time

from ready import loading
from . import once as files
from .machine import Machine, cores, memory, promise, ran, seat, seats, spare, union, weight
from .once import once                        # for whoever takes both from here
from .table import DONE, FAILED, SLICE, Table
from .wire import hear, pack, say, words

starts = {"warm": 0.}                         # seconds until a helper can work, once one has shown it
bare = process_time()-loading()              # what this process needed to come here, but for loading


def start(kind=None):
    """Seconds until one more can work. A new one has to load what was loaded here."""
    kind = kind or ("warm" if idle else "new")
    return starts[kind] if kind in starts else bare+loading()
inside = False                               # whether this is a helper
path = tuple(sys.path)                       # where Ashen lies. What a job adds is there for that job only
begin = []                                   # what a launcher did to this process before anything else. Helpers do it too
current = threading.local()                  # .job is the loop this thread is in, if others can help with that
idle, busy, parting = [], threading.Lock(), None         # helpers without work, whether somebody has the crew, and when idle ones go


class Refused(RuntimeError):
    """The chip will take no more work from this process."""


class Work:
    """What is done for one item after another: a function, or a class of this kind when that needs more. It is pickled once,
    with all the items, for every helper."""
    sequence = 0                             # for movies, the preferred number of consecutive frames per worker
    ahead = 1                                # how many items are under way at once, when starting one only sets something going
    builds = False                           # whether the first item also makes what all the others need

    def open(self):
        """In a helper, before its first item."""

    def close(self):
        """In a helper, after its last."""

    def start(self, item):
        """Begin an item. Gives a call that finishes it and gives its result."""

    def take(self, item, answer):
        """That result, for whoever asked."""
        return answer

    def kin(self, item):
        """Items of a kind share what the first of them makes, so whoever began one kind stays with it."""

    def overlap(self, item, answer):
        """How many neighbouring views a second renderer would have to repeat."""
        return 0

    def second(self, item):
        """Where in the film this item belongs."""
        return item

    def chip(self):
        """When the graphics chip worked for this since the last call, as pairs of seconds."""
        return ()


class Call(Work):
    """A plain function. What it gives in another process comes with what that hangs on."""
    def __init__(self, function):
        self.function = function

    def start(self, item):
        return partial(files.tracked, self.function, item) if inside else lambda: (self.function(item), {})

    def take(self, item, answer):
        return files.taken(*answer, self.function, item)


def answers(work, items, more):
    """The number of each item, how it ended and what it gave, in order. more(wait) gives the next number, or None: for now if
    it was not to wait, and otherwise for good. So whatever comes next is begun while the last is still under way."""
    begun = deque()

    def oldest():
        k, finish, wrong = begun.popleft()
        if wrong is None:
            try: return k, DONE, finish()
            except Exception as problem: wrong = problem
        return k, FAILED, wrong
    while True:
        if len(begun) == work.ahead or (k := more(not begun)) is None and begun:       # nobody is asked for what cannot be begun yet
            yield oldest()
            continue
        if k is None: return
        try: begun.append((k, work.start(items[k]), None))
        except Refused as problem: yield k, FAILED, problem
        except Exception as problem: begun.append((k, None, problem))


def bulk(result):
    return sum(map(bulk, result)) if isinstance(result, (tuple, list)) else getattr(result, "nbytes", 0)


def failed(wrong):
    """Send a refusal with its sizes and shot line. Trying it again here can exhaust the parent too."""
    if not isinstance(wrong, MemoryError): return str(wrong)
    from .agent import failure
    report = failure(wrong)
    error = MemoryError(report["message"])
    error.report = report
    if hasattr(wrong, "shot"): error.shot = wrong.shot
    return error


# A helper.

def serve(link, life):
    from . import engine, machine, update
    global inside
    machine.films += 1                                           # what is drawn in here is a part of what somebody waits for
    inside, link = True, socket.socket(fileno=link)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with suppress(PermissionError): os.nice(10)                  # windows and whoever asked come first, where allowed
    gone = threading.Thread(target=lambda: (os.read(life, 1), files.clear(), os._exit(1)), daemon=True)     # who asked died
    gone.start()
    orders, batch, cpu, since, last = deque(), [], 0., 0., None

    def report(*words):
        with suppress(OSError): say(link,*words)

    def tell():
        """Everything made since the last word."""
        nonlocal batch, cpu, since
        before, cpu = cpu, process_time()
        say(link, "made", batch, monotonic()-loading()-since, cpu-before, work.chip(), weight())
        batch, since = [], monotonic()-loading()

    def more(wait):
        """The next item that was ordered, after a look for new orders."""
        nonlocal cpu, since, last
        word = lambda seconds=0: select.select([link], [], [], seconds)[0]
        while (wait and not orders) or word():
            if not orders and not word(.005):                    # nothing to do, so whoever has much of something gets a hand
                if files.lend(word, lambda: say(link, "lends")):
                    before, cpu, since = cpu, process_time(), monotonic()-loading()
                    say(link, "lent", cpu-before, weight())
                continue
            order, *what = hear(link)
            if order == "rest": return None
            if order == "leave":                                 # what is not begun goes to somebody who has nothing to do
                if batch: tell()
                left = [k for run in orders for k in run]
                if left: orders.clear(); lasts.add(last); alone.difference_update(left)
                say(link, "left", left)
                continue
            run, = what
            orders.append(run)
            if order == "again":
                # Collect each of these before starting the next. One of them stopped a process.
                alone.update(run)
        if not orders or alone and not wait: return None
        k, orders[0] = orders[0][0], orders[0][1:]
        if not orders[0]:
            orders.popleft()
            lasts.add(k)
        last = k
        return k
    try:
        generation = update.generation()
        for one in hear(link)[1]: one()
        while True:
            forget()
            _, sys.path[:], files.trail.film = hear(link)
            if engine is None:
                engine = update.use()
                if update.generation() != generation:
                    return
            files.fresh()
            while len(what := hear(link, change=False)) == 1: files.unpack(*what)
            work, items = what
            work.open()
            batch, lasts, alone, met, since = [], set(), set(), set(), monotonic()-loading()
            for k, state, answer in answers(work, items, more):
                if state == FAILED and isinstance(answer, Refused): return report("refused", k)
                batch.append((k, state, answer if state is DONE else failed(answer)))
                if alone or k in lasts or (kin := work.kin(items[k])) not in met and not met.add(kin) or monotonic()-loading()-since > .05 or bulk(answer) > 1 << 20:
                    tell()
                    alone.discard(k)
            work.close()
            del what, work, items
            engine.__exit__(None, None, None)
            engine = None
    except Refused:
        report("refused", None)
    except (EOFError, ConnectionError):
        gone.join()
    except MemoryError as wrong:
        report("cannot", failed(wrong))
    except Exception as wrong:
        report("cannot", f"{type(wrong).__name__}: {wrong}")


def forget():
    """Drop the modules that lay beside somebody's shot. The next one may have others of the same name."""
    theirs = tuple(os.path.join(os.path.abspath(p), "") for p in sys.path if p not in path)
    for name, module in list(sys.modules.items()):
        if theirs and (getattr(module, "__file__", None) or "").startswith(theirs): del sys.modules[name]


@cache
def life():
    return os.pipe()                                             # never written to. Helpers read its end


class Helper:
    def __init__(self):
        self.link, theirs = socket.socketpair()
        code = "import sys; sys.path[:] = {!r}; import ready; from studio.crew import serve; serve({}, {})"
        one = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1")
        self.seat = self.process = self.trunks = None
        try:
            with theirs:
                self.process = subprocess.Popen([sys.executable, "-I", "-B", "-X", "thread_inherit_context=1", "-c", code.format([*path], theirs.fileno(), life()[0])],
                                                stdin=subprocess.DEVNULL, stdout=2, pass_fds=(theirs.fileno(), life()[0]), env={**os.environ, **one})
            say(self.link, "begin", [*begin, partial(files.join, files.folder, files.least)])
        except BaseException:
            self.end()
            raise

    def take(self, seat, packed, where, kind, film=None):
        say(self.link, "path", where, film)
        self.seat, self.spoke, self.kind = seat, monotonic(), kind
        self.taken = self.spoke
        self.owes = self.last = self.holds = 0                   # items without an answer, those of the last order, bytes
        self.shown = False                                       # whether it has made something, and so holds what that needs
        self.drew = False                                        # whether any of its answers used the GPU
        self.lends = False                                       # whether it is at somebody's list
        self.undelivered = False
        self.left = None                                         # when it may be asked to leave what it has not begun
        self.ran = None                                          # how long it had calculated when it was last thought to hang
        trunks = files.packed()
        if trunks is not self.trunks: self.trunks, self.has = trunks, 0
        for file in (*trunks[self.has:], packed): socket.send_fds(self.link, [b"."], [file])
        self.has = len(trunks)

    def leave(self):
        """Give the core back."""
        if self.seat is not None: os.close(self.seat)
        self.seat = None

    def end(self):
        self.leave()
        self.link.close()
        if self.process:
            self.process.kill()
            self.process.wait()


@contextmanager
def command():
    """A server can answer many commands. Each has its own allowance of fresh processes."""
    try: yield
    finally:
        if h := getattr(current, "spare", None): h.end()
        current.spare, current.tried = None, 0


def elsewhere(function, item):
    """Finish a drawing outside a job. Keep the same helper for the rest of the command."""
    if not files.folder:
        files.open_folder()
        files.filing = False
    packed = pack(Call(function), [item], folder=files.folder)
    try:
        while True:
            h = getattr(current, "spare", None)
            if not h:
                if getattr(current, "tried", 0) == 2:
                    raise RuntimeError("macOS refused three processes drawing this picture. Try a smaller picture or lower quality.")
                current.tried = getattr(current, "tried", 0)+1
                current.spare = h = Helper()
            try:
                h.take(None, packed, sys.path, "new", getattr(files.trail, "film", None))
                say(h.link, "again", [0])
                while not select.select([h.link], [], [], 10)[0]:
                    if h.ran == (now := ran(h.process.pid)): raise EOFError      # it hangs
                    h.ran = now
                word, *more = hear(h.link)
            except (OSError, EOFError):
                h.end()
                current.spare = None
                if current.tried == 2: raise
                continue
            if word == "refused":
                h.end()
                current.spare = None
                continue
            if word == "cannot" and isinstance(more[0], MemoryError): raise more[0]
            if word == "cannot": raise RuntimeError(more[0])
            batch, _, cpu, spans, _ = more
            Machine.note(cpu, spans)
            say(h.link, "rest")
            (_, state, answer), = batch
            if state == FAILED and isinstance(answer, MemoryError): raise answer
            if state == FAILED: raise RuntimeError(answer)
            return answer[0]
    finally:
        os.close(packed)


def helper():
    """One that is still warm, or a new one."""
    while idle:
        h = idle.pop()
        if h.process.poll() is None: return h
        h.end()
    return Helper()


def dismiss():
    """Nobody needed them for a minute."""
    if busy.acquire(blocking=False):
        while idle: idle.pop().end()
        busy.release()


def unsent(work, items):
    """The name of what cannot be pickled, or is given something that cannot."""
    f = getattr(work, "function", work)
    for one in items:
        try: words(one)
        except Exception:
            if isinstance(one, tuple) and callable(one[0]): f = one[one[0] is once]
            break
    f = getattr(f, "func", f)
    return getattr(f, "__qualname__", type(f).__name__)


class Foreman(threading.Thread):
    """Hires helpers, hands them items and replaces any process the chip refuses."""

    def __init__(self, job):
        super().__init__(daemon=True)
        self.job, self.table, self.packed = job, job.table, None
        self.crew, self.most, self.looked, self.over = [], cores()-1, 0., False
        self.failures, self.wrong, self.away = {}, None, False
        self.recheck, self.short = 0., False                     # when to look at the memory again, and whether there was too little
        self.size = 0                                            # the most that a helper of this job has held
        self.longest = 0.                                        # seconds between two words of a helper, at most, so far
        self.since, self.rates, self.pause = None, [], 1         # see weigh
        self.going, self.went, self.calm = None, False, 0.       # see spares
        self.ear, self.knock = os.pipe()                        # a byte here ends the wait for the helpers, see Job.close

    def run(self):
        try:
            while not self.over:
                if self.job.lost is not None and not self.away:
                    self.away = True                             # one helper now has the core of whoever asked
                    self.most += 1
                    self.replace(self.job, self.job.lost)
                # A quick reply can empty a helper's queue on every pass.
                # Refill independent CPU work before hire() checks for idle hands.
                refill = self.table.sequence == 1 and not self.job.gpu_bound()
                if refill: self.order()
                while self.hire(): self.order()
                if not refill: self.order()
                self.listen()
                for h in [h for h in self.crew if h.seat is not None and h.holds and not (h.owes or h.lends or self.table.free or self.job.run or self.queued()) and monotonic()-h.spoke > .05]:
                    self.part(h, warm=True)                      # its core is free for others, until somebody posts a list
                self.weigh()
        except Exception as problem:
            self.wrong = problem
        finally:
            while self.crew: self.part(self.crew[-1], warm=not self.failures and not self.crew[-1].owes and spare() >= 0)
            if self.packed: os.close(self.packed)
        if (wrong := self.wrong) and not self.failures and select.select([], [2], [], 1)[1]:           # nothing is said where nobody reads
            said = f"The rest is done in one process. {type(wrong).__name__}: {wrong}"
            if isinstance(wrong, pickle.PicklingError): said = f"{unsent(self.job.work, self.job.items)} is done in one process. It or what it is given cannot be sent to another one"
            print(said[:500], file=sys.stderr)

    def wake(self):
        if self.knock is not None: os.write(self.knock, b".")

    def hush(self):
        """Close the pipe, once. Its numbers may soon be those of other files."""
        ends, self.ear, self.knock = (self.ear, self.knock), None, None
        for end in ends:
            if end is not None: os.close(end)

    def parcel(self):
        """The work and its items, once for all helpers."""
        try: return pack(self.job.work, self.job.items, folder=files.folder)
        except TypeError as wrong: raise pickle.PicklingError from wrong

    def part(self, h, warm=False):
        if h.seat is None and not self.over and not self.wrong:
            raise RuntimeError("The process drawing the film stopped answering")
        self.crew.remove(h)
        self.table.give_back(h)
        if h is self.going:                                      # it goes for good, whoever sends it
            self.going, self.went, warm = None, True, False
            with self.table.news:
                self.job.recent.clear()                      # measure again without that renderer
                self.table.load = 1.
        self.table.workers = 1+len(self.crew)-self.away
        self.since, self.rates = None, []
        with suppress(OSError):
            if warm:
                h.leave()
                say(h.link, "rest")
                return idle.append(h)
        h.end()
        with suppress(OSError): files.tidy()

    def hire(self):
        """One more helper, if its share in what is left is more than its start costs, and as long as there is memory for as
        much as any of them has held. Until one of them has shown that, it is what whoever asked holds, who does the same. When
        memory gets short, and letting go of what was kept has not helped, there is one helper less, and soon another. The next
        one comes when there is room for all that such a one takes, not for what it has when it begins."""
        n, shown = len(self.crew), [h.holds for h in self.crew if h.shown]
        self.size = max(self.size, *shown, 0)
        lists = sum(int(name.split("-")[-1]) for name in files.posted())/1000/(n+1)
        worth = self.job.wants_help(lists)
        # A renderer can grow by gigabytes between opening a shot and returning
        # its first frame. Measure that before opening another on the same GPU.
        if self.table.sequence and n > len(shown) and (self.job.gpu_bound() or self.away or not shown):
            # A helper working through a CPU list has no first frame to report.
            # It can still use company once it has actually begun lending.
            worth = lists > start() and all(h.shown or h.lends for h in self.crew)
        worth = worth and all(h.owes or h.lends or monotonic()-h.taken < start(h.kind) for h in self.crew)
        if self.going or self.went and self.full() is not False: worth = False       # first see how the chip does without the one that went
        if not worth and (not (n or idle) or monotonic()-self.looked < .1): return
        self.looked = monotonic()
        if monotonic() < self.recheck: return
        last = next((h for h in reversed(self.crew) if h.seat is not None), None)                 # not the one that draws for whoever asked
        if (idle or last) and spare() < 0:                       # rather one less than a machine that swaps
            self.recheck = monotonic()+max(1., self.job.pace())
            if not self.short: self.short = True                 # everybody lets go of what he keeps first
            elif idle: idle.pop().end()
            else:
                self.size = max(self.size, weight(last.process.pid))
                self.part(last)
            return
        self.short = False
        size = self.size or weight()
        has = weight(idle[-1].process.pid) if idle else 0        # one that is still warm holds some of that already
        if n >= self.most or not worth or (core := seat(max(1, size-has))) is None: return
        try: self.add(core, size)
        except OSError: self.most = n
        else:
            if self.went: self.went, self.pause, self.calm = False, 2*self.pause, monotonic()+30*self.pause
        return len(self.crew) > n

    def add(self, core, size=0, fresh=False):
        h = None
        try:
            kind = "warm" if idle and not fresh else "new"
            h = Helper() if fresh else helper()
            self.packed = self.packed or self.parcel()
            h.take(core, self.packed, self.job.path, kind, self.job.film)
            h.size = size
            if core is not None: promise(core, h.process.pid, size)
            self.crew.append(h)
            self.table.workers = 1+len(self.crew)-self.away
            return h
        except BaseException:
            if core is not None and (not h or h.seat is None): os.close(core)
            if h: h.end()
            raise

    def renew(self, old):
        if old is self.job: return self.add(None, fresh=True)
        self.crew.remove(old)
        core, old.seat = old.seat, None
        try:
            old.end()
            files.tidy()
        except BaseException:
            if core is not None: os.close(core)
            raise
        return self.add(core, max(old.holds, old.size), fresh=True)          # it has all of that still to take

    def send(self, h, word, run):
        try: say(h.link, word, run)
        except OSError:
            # A helper that heard nothing can look busy forever.
            self.table.give_back(h)
            if h.undelivered: raise                              # the replacement could not hear either
            self.renew(h).undelivered = True
            return False
        h.undelivered = False
        return True

    def replace(self, old, k):
        """A fresh process takes every item the old one still owes, including those begun here."""
        owed = [i for i, owner in enumerate(self.table.who) if owner is old]
        if not owed: return self.part(old)
        if k is None: k = owed[0]
        self.failures[k] = self.failures.get(k, 0)+1
        if self.failures[k] == 3:
            second = self.job.work.second(self.job.items[k])
            wrong = Refused(f"macOS refused three processes at {second:g} s in the film. Try a smaller picture or lower quality.")
            wrong.second = second
            if old is self.job or old.seat is None: raise wrong
            self.table.settle(k, FAILED, wrong)
            return self.part(old)
        h = self.renew(old)
        self.table.transfer(old, h, owed)
        h.owes = h.last = len(owed); h.left = monotonic()+SLICE
        self.send(h, "again", owed)

    def order(self):
        """Something to do for everybody who has none, or has only begun the last. The first item of a helper
        is wanted only when it can be ready."""
        if self.job.work.builds and not self.job.count and self.job.lost is None: return  # they came for a list, and nobody knows yet what an item costs
        for h in self.crew[:-1] if len(self.rates) == 1 else self.crew:
            if h is self.going: continue
            if self.table.sequence > 1 and h.owes >= self.job.work.ahead: continue
            if h.owes > h.last or h.owes and not h.holds: continue
            if h.owes >= self.job.work.ahead and h.owes*self.table.pace(h) > .1: continue        # nothing waits behind something long
            with self.table.news:
                # A helper for a posted CPU list need not open a renderer too.
                if self.table.sequence and h.seat is not None and not h.drew:
                    if self.table.load >= .97 or self.going: continue
                    if self.went and self.full() is None: continue
                    if self.job.gpu_bound() and any(self.job.recent) and any(q is not h and q.owes and not q.drew for q in self.crew): continue
                run = self.table.claim(h, self.job.pace(), start(h.kind) if self.job.count and not h.holds else 0, stay=h.owes > 0)
            if not run: continue
            h.owes, h.last, h.left = h.owes+len(run), len(run), monotonic()+SLICE
            if h.owes == h.last: h.spoke = monotonic()
            if not self.send(h, "order", run): break
        Machine.most(sum(h.owes > 0 for h in self.crew), frames=bool(self.table.sequence))
        # The short time slice for independent tasks would break every slow
        # exposure run apart before it had finished warming its first frame.
        if self.table.sequence > 1: return
        waits = any(h.holds and not h.owes for h in self.crew)
        if waits and self.job.run and self.job.left < monotonic(): self.job.leave()              # it takes longer than was thought
        elif (waits or self.job.idle) and (deep := [h for h in self.queued() if h.left < monotonic()]):
            h = max(deep, key=lambda h: h.owes)
            h.left = None
            self.send(h, "leave", ())

    def queued(self):
        """Helpers that may have items they have not begun, and can be asked for them."""
        return [h for h in self.crew if h.left and h.owes > 1]

    def listen(self):
        ready = select.select([self.ear, *(h.link for h in self.crew)], [], [], .02)[0]
        for h in [h for h in self.crew if h.link in ready]:
            try:
                word, *more = hear(h.link)
            except (EOFError, ConnectionError):                  # it is gone
                self.most = len(self.crew)-1
                self.part(h)
                continue
            if word == "refused":
                self.replace(h, more[0])
                continue
            if word == "cannot" and isinstance(more[0], MemoryError): raise more[0]
            if word == "cannot": raise RuntimeError(more[0])     # nor could any other
            if h.lends: self.longest = max(self.longest, monotonic()-h.spoke)
            if h.lends or word == "lends": h.spoke = monotonic()
            h.lends = word == "lends"
            if word == "lent":
                Machine.note(more[0], ())
                h.holds = more[1]
            if word == "left":
                self.table.put_back(h, more[0])
                h.last = h.owes = h.owes-len(more[0])
            if word != "made": continue
            batch, wall, cpu, spans, holds = more
            if not h.holds: starts[h.kind] = max(0., monotonic()-h.taken-wall)
            self.job.timed(h, batch[0], len(batch), wall, spans)
            self.longest, h.spoke, h.holds = max(self.longest, monotonic()-h.spoke), monotonic(), holds
            if h.seat is not None and not h.shown: promise(h.seat, h.process.pid, 0)              # from here on it is seen in what is free
            h.shown = True
            if spans: h.drew = True
            h.owes -= len(batch)
            Machine.note(cpu, spans)
            for answer in batch:
                self.job.weigh(answer[2])
                self.table.settle(*answer)
        for h in [h for h in self.crew if (h.owes or h.lends) and monotonic()-h.spoke > 10+10*self.longest]:
            if h.ran != (now := ran(h.process.pid)):             # it is at something long
                h.ran, h.spoke = now, monotonic()
                continue
            self.most = len(self.crew)-1                         # it hangs
            self.part(h)

    def weigh(self):
        """Whether the last helper makes anything faster: a second with it, one without and one with it again. When less than
        half of its share was missed it goes, and the one before it is next. Otherwise that is asked again, ever later.
        Only the chip can be so full. What needs the cores alone goes faster with every one of them, and where one piece takes
        ten times as long as another such a count says nothing."""
        if self.table.sequence: return self.spares()             # a short pause measures the cost of breaking up runs and waiting for earlier frames
        n, now = len(self.crew), monotonic()
        if not n or not any(one.chip for one in self.table.kinds.values()) or self.crew[-1].seat is None or not all(h.holds for h in self.crew) or not self.table.free or len({id(q) for q in self.table.with_.values()}) > 1:
            self.since, self.rates = None, []
            return
        if len(self.rates) == 1 and self.crew[-1].owes: return
        self.since = self.since or (now, self.table.came)
        time, count = now-self.since[0], self.table.came-self.since[1]
        if time < (1 if self.rates else self.pause) or count < 4*n: return
        self.rates.append(count/time)
        self.since = None
        if len(self.rates) == 3:
            one, two, three = self.rates
            self.rates, self.pause = [], 2*self.pause
            if two > (one+three)/2*(1-.5/(n+1)):
                self.most, self.pause = n-1, 1
                self.part(self.crew[-1])

    def spares(self):
        """Frames of a film can fill the chip long after somebody came to help with them. From then on the last helper makes nothing
        faster and still holds gigabytes. So it finishes what it has begun and goes, and then the one before it, for as long
        as the chip stays full. When it has time left somebody comes again, and stays twice as long as the last time."""
        if self.going not in self.crew: self.going = None
        if self.going:
            if not (self.going.owes or self.going.lends): self.part(self.going)
            return
        if monotonic() < self.calm: return
        # A helper lending only CPU time never reports a frame. It neither
        # keeps an extra renderer alive nor replaces one in this decision.
        if any(h.owes and not h.shown for h in self.crew): return
        h = next((h for h in reversed(self.crew) if h.drew and h.seat is not None), None)
        if h is None: return
        if not self.full(): return
        with self.table.news:
            one = self.table.with_.get(h)
            # A new cut starts with just one frame to measure its cost. Don't
            # discard that window before its only renderer can claim the run.
            if one and one.at == 1 and not one.count and (not one.met or one.overlap) and one.free:
                if self.table.next(one, min(self.table.stop, self.table.at+self.table.window)): return
            self.going = h
        # Finish the reserved stretch. Memory pressure can still evict it immediately.
        if h.owes and not (one and one.overlap): self.send(h, "leave", ())

    def full(self):
        """Whether the chip has all it can do, or None as long as too few frames have shown it."""
        with self.table.news:
            recent = self.job.recent
            if recent and not any(recent): return False
            if len(recent) < recent.maxlen//4: return None
            return self.table.load >= .97 and sum(map(bool, recent)) >= recent.maxlen//4


# Whoever asks.

class Job:
    """One loop. This side makes items as well, in the order they are wanted, and could make all of them."""

    def __init__(self, work, items, flowing=False):
        self.work, self.items = work if isinstance(work, Work) else Call(work), items
        self.table, self.flowing = Table(len(items), [self.work.kin(x) for x in items], self.work.builds, self.work.sequence), flowing
        if flowing: self.table.window = cores()                  # until a result has shown how much many of them hold
        # Independent exposures can also fill the GPU. Keep enough history
        # to distinguish sustained load from the first few frames.
        self.recent = deque(maxlen=max(32, self.table.sequence) if self.table.sequence else 0)
        self.heaviest = 1
        self.made = self.foreman = self.lost = None
        self.path = sys.path[:]                                  # where what the items need is found
        self.film = getattr(files.trail, "film", None)
        self.run, self.left, self.idle = (), 0., False           # items this side has claimed and not begun, until when nobody else takes them, whether there was none
        self.asked = inside or len(items) < 2 or cores() < 2    # for help, which happens once
        self.count, self.wall, self.began = 0, 0., monotonic()-loading()   # items timed here, and the seconds they took
        self.cpu, self.chip, self.built = 0., 0., 0.             # on this core, on the chip, and for what all of them need
        self.door, self.bell = threading.Lock(), None
        # Inside a frame there can be thousands of small lists. Time their first
        # item directly instead of scheduling a timer for every list. make() can
        # still recruit the crew as soon as that item is complete.
        if not self.asked and not self.work.builds and not getattr(current, "job", None):
            self.bell = threading.Timer(2*start()/(len(items)-1), self.call)
            self.bell.daemon = True
            self.bell.start()

    def pace(self):
        """Seconds of an item. The first takes at least as long as it did so far."""
        return max(1e-9, self.wall/self.count if self.count else monotonic()-loading()-self.began)

    def cost(self):
        """Seconds of an item that others could take over. While the chip works, or something else is waited for, nobody can."""
        return min(self.cpu, max(0., self.wall-self.chip))/self.count if self.count else self.pace()

    def timed(self, worker, first, count, wall, spans):
        k, state, answer = first
        with self.table.news:
            one = self.table.kin[k]
            if self.table.sequence > 1 and not one.met and state == DONE:
                one.overlap = self.work.overlap(self.items[k], answer)
            self.table.timed(worker, k, count, wall, union(spans))
            if self.table.sequence:
                self.recent.append(spans)
                self.table.load = self.occupancy()

    def gpu_bound(self):
        """Measure one new renderer at a time for shared views or GPU-heavy frames."""
        return self.chip > 0 and (self.table.sequence > 1 or self.chip >= self.cpu)

    def occupancy(self):
        """Use completed GPU work, counting overlapping queues once. Reconsider as the shot changes."""
        spans = [span for batch in self.recent for span in batch]
        if not spans: return 0.
        # A cold exposure window can fill the GPU. Independent frames limited
        # by CPU work can start together before a full history is available.
        if len(self.recent) <= self.work.ahead:
            return 0. if self.table.sequence == 1 and self.cpu > self.chip else 1.
        length = max(end for _, end in spans)-min(start for start, _ in spans)
        return union(spans)/length if length > 0 else 0.

    def wants_help(self, extra=0.):
        """Independent frames can fill all free cores. For other work, compare the
        time saved with startup. Extra is the share of a nested list."""
        if extra > start(): return True
        if self.work.builds and not self.count: return False
        with self.table.news:
            if self.table.sequence:
                end = min(self.table.stop, self.table.at+self.table.window)
                if not any(self.table.next(one, end) for one in self.table.kinds.values()): return False
                # This applies to a fresh cut too. CPU-only work has no GPU intervals.
                if self.table.load >= .97: return False
                if self.table.sequence == 1: return self.table.free >= self.work.ahead
                # The idle part of a run must pay for redrawing its neighbours.
                # Another shot has no such overlap, nor do CPU-only tasks.
                gain, kind = self.table.best(self.pace())
                if gain <= start() or kind is None: return False
                if kind.at and not kind.overlap and (load := self.table.load):
                    run = min(self.table.sequence, min(kind.free, self.table.window)/(kind.at+1))
                    if run*(1-load) <= load*self.table.sequence/8: return False
                return True
            return self.table.best(self.pace(), part=self.cost()/self.pace())[0] > start()

    def mine(self, wait):
        with self.table.news:
            # A helper can give back the first missing frame before it leaves,
            # even with no debt left at part(). Check before starting more work.
            if self.table.sequence > 1 and self.run and self.table.at < self.run[0] and self.table.who[self.table.at] is None:
                self.leave()
            if not self.run: self.run, self.left = self.table.claim(self, self.pace(), stay=not wait), monotonic()+SLICE
            self.idle = not self.run
            if self.run:
                k, self.run = self.run[0], self.run[1:]
                return k

    def leave(self):
        """Give back what is not begun here."""
        with self.table.news: self.run = self.table.put_back(self, self.run) or ()

    def make(self):
        """One more item. False when none is left to be made here."""
        if self.foreman and self.foreman.wrong and (self.foreman.failures or self.lost is not None): raise self.foreman.wrong
        if self.lost is not None: return False
        self.made = self.made or answers(self.work, self.items, self.mine)
        wall, cpu, load, outer = monotonic(), process_time(), loading(), getattr(current, "job", None)
        current.job = self if len(self.items) > 1 else outer or self
        try: answer = next(self.made, None)
        finally: current.job = outer
        if answer is None:
            self.made = None
            return False
        if answer[1] == FAILED and isinstance(answer[2], Refused):
            self.refuse(answer[0])
            return True
        load = loading()-load
        wall, spans = monotonic()-wall-load, self.work.chip()
        cpu = min(wall, max(0., process_time()-cpu-load))        # threads of a library may do it for this one
        Machine.note(0, spans)
        if self.work.builds and not self.count and not self.built:
            self.built = cpu
        else:
            self.count, self.wall, self.cpu, self.chip = self.count+1, self.wall+wall, self.cpu+cpu, self.chip+union(spans)
        self.weigh(answer[2])
        self.timed(self, answer, 1, wall, spans)
        self.table.settle(*answer)
        if not self.asked and self.count: self.call()
        return True

    def weigh(self, result):
        """Results wait for the ones before them, in an eighth of what Ashen may still take, or of the tenth it leaves alone."""
        if not self.flowing: return
        self.heaviest = max(self.heaviest, bulk(result))
        self.table.window = max(1, max(spare(), memory()[0]//10)//8//self.heaviest)

    def refuse(self, k):
        if inside: raise Refused("macOS takes no more graphics work from this process")
        self.made, self.lost = None, k
        self.call()

    def call(self, more=0.):
        """Ask for help, if a second pair of hands would save more than its start costs. `more` is how many seconds a loop
        within an item still takes."""
        with self.door:
            if self.lost is None and (self.asked or not self.wants_help(more/2)): return
            if self.foreman: return
            if not busy.acquire(blocking=False):
                if self.lost is not None: raise Refused("Could not start a fresh process to draw this frame")
                return
            self.asked = True
            try:
                sys.setswitchinterval(.0005)                     # the foreman needs little time, but soon
                files.open_folder()
                files.filing = True                              # from here on nobody makes what another is making
                self.foreman = Foreman(self)
                self.foreman.start()
            except Exception:                                    # no folder or no thread to be had
                if self.foreman: self.foreman.hush()
                self.foreman = None
                sys.setswitchinterval(.005)
                busy.release()
                if self.lost is not None: raise

    def result(self, k):
        found = self.table.take(k)
        while not found: found = self.table.take(k, wait=not (self.make() or files.filing and files.lend(lambda: k in self.table.answers)))
        state, answer = found
        if state == FAILED:
            if isinstance(answer, MemoryError): answer.item = self.items[k]
            if isinstance(answer, Exception): raise answer
            if self.lost is not None: raise RuntimeError(answer)
            try: answer = self.work.start(self.items[k])()
            except Refused:
                self.table.mend(k, self)
                self.refuse(k)
                return self.result(k)
            self.table.mend(k)
        return self.work.take(self.items[k], answer)

    def close(self):
        global parting
        if self.bell: self.bell.cancel()
        with self.door: self.asked = True
        if self.foreman:
            self.foreman.over = True
            self.foreman.wake()                                  # else it may wait for a word nobody will say
            self.foreman.join()
            self.foreman.hush()
            files.filing = False
            sys.setswitchinterval(.005)
            if parting: parting.cancel()
            if self.foreman.failures or self.lost is not None:
                while idle: idle.pop().end()
            else:
                parting = threading.Timer(60, dismiss)
                parting.daemon = True
                parting.start()
            self.foreman = None                                  # closing again does nothing: the crew may be another's by then
            busy.release()


def each(work, items):
    """[work(x) for x in items], only sooner."""
    if within() and not isinstance(work, Work): return beside([(work, x) for x in items])
    items = list(items)
    if not items: return []
    if len(items) == 1 and not isinstance(work, Work): return [work(items[0])]
    job = Job(work, items)
    try:
        return [job.result(k) for k in range(len(job.items))]
    finally:
        job.close()


def every(function, items):
    """[once(function, x) for x in items], only sooner."""
    return several([(once, function, x) for x in items])


def several(calls):
    """[f(*args) for f, *args in calls], only sooner. The functions may differ. What a call of once() gives is kept."""
    if within(): return beside(calls)
    out, names = {}, [files.name(args[0], args[1:]) if f is once else None for f, *args in calls]
    new = {key or n: call for n, (key, call) in enumerate(zip(names, calls)) if not (files.here(key, call[1] if call[0] is once else call[0]) if key else call[0] is once)}
    try: made = each(files.offered, new.values()) if new else ()
    except MemoryError: raise
    except Exception:                                            # one that only this process can name comes last, and may have been the first to fail
        if any(f is once and key is None for key, (f, *_) in zip(names, calls)):
            for f, *args in calls: f(*args)
        raise
    for (key, call), told in zip(new.items(), made):
        if call[0] is once: files.accept(key, told)
        else: out[key] = told
    return [files.find(key, args[0], args[1:]) if key else out[n] if n in out else f(*args) for n, (key, (f, *args)) in enumerate(zip(names, calls))]


def within():
    """Whether the cores may all have work already."""
    # While a shot needs no other renderer, its CPU work can still use every free core.
    job = getattr(current, "job", None)
    return inside or busy.locked() or (job and len(job.items) > 1 and not job.table.sequence)


def beside(calls):
    """The same where the cores may all have work: one after another. When that takes a while the list is posted, and whoever
    has nothing to do begins somewhere else in it. Nobody waits here but for what somebody is making."""
    names, out, note, began = [files.name(args[0], args[1:]) if f is once else None for f, *args in calls], {}, None, monotonic()
    try:
        for n, (f, *args) in enumerate(calls):
            left = 0. if note is not None or not n else (monotonic()-began)/n*(len(calls)-n)
            if left > .01 and not busy.locked() and not inside and (job := getattr(current, "job", None)): job.call(left)
            if left > .01 and files.filing:
                once_only = os.urandom(8)                        # a name for what nobody wants twice
                names[n:] = [names[k] if g is once else blake2b(once_only+k.to_bytes(8), digest_size=16).hexdigest() for k, (g, *_) in enumerate(calls[n:], n)]
                note = False                                     # with no room for the list all is done here
                with suppress(Exception): note = files.post([(key, *((q[0], tuple(q[1:])) if g is once else (g, tuple(q))), g is once) for key, (g, *q) in zip(names[n:], calls[n:]) if isinstance(key, str)], left)
            try:
                if f is once: names[n] and files.find(names[n], args[0], args[1:], wait=False)
                elif not note: out[n] = f(*args)
                elif made := files.begin(names[n], f, args): out[n] = made[0]
            except MemoryError as wrong:
                wrong.item = calls[n]
                raise
            except Exception: break                              # the first failure is met below, after all before it
        for n, (f, *args) in enumerate(calls):
            if n not in out: out[n] = files.find(names[n], args[0], args[1:]) if f is once else files.pick(names[n], f, args) if note else f(*args)
        return [out[n] for n in range(len(calls))]
    finally:
        if note: files.tear(*note, [key for key, (f, *_) in zip(names, calls) if key and f is not once])


def hands():
    """How many threads a library may start here, as in tree.query(p, workers=hands()): one, and one for each core nobody has."""
    return 1+seats()


def flow(work, items):
    """The same one by one, for results too large to hold all of them."""
    job = Job(work, list(items), flowing=True)
    try:
        for k in range(len(job.items)): yield job.result(k)
    finally:
        job.close()
