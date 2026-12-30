"""What this machine has, asked when it is needed, and what a piece of work made of it. No number about any machine stands here."""
from contextlib import contextmanager, suppress
import ctypes as ct
from functools import cache
from itertools import count, islice
import mmap
import os
from pathlib import Path
import resource
from stat import S_ISDIR
import sys
import tempfile
from time import monotonic, process_time, sleep

TRIAL = os.environ.get("ASHEN_CREW")         # "4+4,8" tries how work would be spread with 4 fast and 4 slow cores and 8 GB


def asked(name, kind=ct.c_uint64):
    value, size = kind(), ct.c_size_t(ct.sizeof(kind))
    if sys.platform != "darwin" or ct.CDLL(None).sysctlbyname(name.encode(), ct.byref(value), ct.byref(size), None, 0):
        return None
    return value.value


@cache
def host():
    return ct.CDLL(None).mach_host_self()


def free_pages(whole):
    """Those nobody has, and those with something the system can drop. What other apps hold is not among them, though the
    system calls it available, as it could be pressed together or swapped out. HOST_VM_INFO64 counts speculative pages as free."""
    stats = (ct.c_uint*64)()
    count = ct.c_uint(len(stats))
    if ct.CDLL(None).host_statistics64(host(), 4, stats, ct.byref(count)):
        return 0
    # File pages include speculative and inactive files. Inactive anonymous pages still need backing.
    reclaimable = max(0, stats[0]-stats[23])+stats[22]+stats[34]
    return max(0, min(reclaimable, whole//mmap.PAGESIZE-stats[3]-stats[32]))    # neither wired nor compressed


def groups(name, kind=""):
    """What the control groups of a container say about this process, from its own up to the outermost. Where the system is
    older each kind has a tree of its own."""
    with suppress(OSError):
        own = [line.strip().split(":", 2)[2] for line in open("/proc/self/cgroup") if kind in line.split(":")[1].split(",")]
        top = Path("/sys/fs/cgroup"); place = Path(top, kind, *(q for k in own for q in k.split("/") if q not in ("", "..")))
        for one in (place, *place.parents):
            if not one.is_relative_to(top): break
            with suppress(OSError):
                yield one, (one/name).read_text().split()


@cache
def cores():
    """Real cores, fast and slow. Two threads of one core do not calculate twice as much. A slow one shows in its pace."""
    if TRIAL:
        return sum(map(int, TRIAL.split(",")[0].split("+")))
    if own := asked("hw.physicalcpu", ct.c_int):
        return own
    here = os.sched_getaffinity(0)
    with suppress(OSError):
        here = {Path(f"/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list").read_text() for k in here}
    shares = [int(q[0])//int(q[1]) for _, q in groups("cpu.max") if q[0] != "max"]
    return max(1, min([len(here), *shares]))


def memory():
    """All of it, and what can be had now without pushing anything out."""
    if TRIAL:                                                    # other apps have a third, and Ashen what it really holds
        whole = int(float(TRIAL.split(",")[1])*2**30)
        here()
        return whole, max(0, whole*2//3-sum(weight(process) for process, _ in told("trial")))
    if whole := asked("hw.memsize"): return whole, free_pages(whole)*mmap.PAGESIZE
    has = {k: int(v.split()[0])*1024 for k, v in (line.split(":") for line in open("/proc/meminfo"))}
    whole, free = has["MemTotal"], has["MemAvailable"]
    for now, idle, some in (("memory.current", "inactive_file", groups("memory.max")),
                            ("memory.usage_in_bytes", "total_inactive_file", groups("memory.limit_in_bytes", "memory"))):
        for place, most in some:
            if most[0] == "max": continue
            stat = (place/"memory.stat").read_text().split()     # files read long ago count as used there, and can be dropped
            used = int((place/now).read_text())-int(stat[stat.index(idle)+1])
            whole, free = min(whole, int(most[0])), min(free, int(most[0])-used)
    return whole, free


TEST_ROOM = int(os.environ.get("ASHEN_TEST_ROOM", sys.maxsize))


def affordable():
    """What one process may take at once. Leave a tenth for the system. A quarter is always there, because a busy
    computer makes room by moving out what nobody uses."""
    whole, free = memory()
    return max(free-whole//10, whole//4)


def fits(size):
    """Room for one request, including what it gathers in small pieces."""
    return size <= TEST_ROOM and (size < 64 << 20 or size <= affordable())


def spare():
    """What Ashen may still take. That is what is free now, whoever has the rest, less a tenth of the memory, so that nothing
    is ever swapped, and less what helpers were promised and do not hold yet. Every process of Ashen goes by this, again and
    again. When there is less than nothing it lets go of what it keeps, and when that is not enough, of its helpers.
    The promises are read first. What a helper takes in between then counts twice for a moment, and never not at all."""
    films = [*told("film")]
    alone = len(films) == 1 and films[0][0] in (os.getpid(), os.getppid())
    due = owed(told("core"))+(0 if alone else owed(films))       # a film that is alone may use what it was promised for helpers, too
    whole, free = memory()
    return free-whole//10-due


@cache
def share(most):
    """Bytes for something small that each process keeps for itself. With one on every core it is a 32nd of the memory at most."""
    return min(most, memory()[0]//(32*cores()))


def owed(promised):
    """What was promised and is not held yet."""
    return sum(max(0, most-weight(process)) for process, most in promised if most)


def weight(process=None, own=False):
    """What a process of this user holds, on the chip too. This one, if none is named, and nothing for 0, which is one to come.
    Linux counts what several share for each of them. `own` is without that, and so what is free once it has gone."""
    if process is None: process = os.getpid()
    if sys.platform != "darwin":
        with suppress(OSError):
            held, shared = map(int, Path(f"/proc/{process}/statm").read_text().split()[1:3])
            return (held-shared if own else held)*mmap.PAGESIZE
        return 0
    out = (ct.c_uint64*64)()
    ct.CDLL(None).proc_pid_rusage(process, 0, out)
    return out[9] or (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if process == os.getpid() else 0)


def ran(process):
    """How long a process of this user has calculated, in a unit of the system. It only tells whether that goes on."""
    if sys.platform != "darwin":
        return Path(f"/proc/{process}/stat").read_text().rsplit(")", 1)[1].split()[11:13]
    out = (ct.c_uint64*64)()
    ct.CDLL(None).proc_pid_rusage(process, 0, out)
    return out[2:4]


def ledger():
    """Where all of Ashen that this user runs finds one another, wherever each puts its temporary files. If it
    may not write there it goes by those of its own place."""
    home = "/tmp"
    if sys.platform == "darwin":
        with suppress(OSError, ValueError):
            home = os.confstr(65537) or home                # _CS_DARWIN_USER_TEMP_DIR
    for folder in (home, None):
        with suppress(OSError):
            place = f"{folder or tempfile.gettempdir()}/ashen-cores-{os.getuid()}"
            os.makedirs(place, 0o700, exist_ok=True)
            if (what := os.lstat(place)).st_uid == os.getuid() and S_ISDIR(what.st_mode) and os.access(place, os.W_OK): return Path(place)
    return Path(place)


LEDGER = ledger()                            # no shot is made from what lies there. See MADE in reel.py


def lies(what, k):
    """The file that stands for a core. A trial is a machine of its own."""
    return f"{LEDGER}/{what}-{f'{TRIAL}-' if TRIAL else ''}{k}"


def taken(k, what="core"):
    """A core for a helper, if no other helper of this user has it. The system frees it when the file closes, however this process ends."""
    import fcntl
    with suppress(OSError):                                      # nor one whose file somebody else has put there, or cannot be opened
        file = os.open(lies(what, k), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(file, 0)                                # what the last one was promised
            return file
        except OSError:
            os.close(file)


def promise(file, process, most):
    """Write down who has this core, and how much memory it will come to hold."""
    os.pwrite(file, f"{process:<20}{most:<20}".encode(), 0)


def told(what):
    """What promise() wrote for each core that somebody has now, also one that this process may not use. Whoever takes a core
    takes the first that is free, so there is no file after the first that is missing."""
    import fcntl
    for k in count():
        try: file = os.open(lies(what, k), os.O_RDONLY | os.O_NOFOLLOW)
        except OSError: return
        try:
            if not (said := os.pread(file, 40, 0)): continue
            try: fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)            # nobody has it, and what stands there is old
            except BlockingIOError: yield int(said[:20]), int(said[20:])
        finally: os.close(file)


@cache
def here():
    """In a trial every process says that it is there, for all of them to know what Ashen holds."""
    promise(file := next(f for k in range(99) if (f := taken(k, "trial")) is not None), os.getpid(), 0)
    return file


def seat(most=0):
    """A core that no helper has now, for one that will come to hold so much memory. None if there is no core, or no room for
    that. It is written down first and counted then, so two who ask at the same moment never both get the same memory."""
    file = next((file for k in range(cores()-1) if (file := taken(k)) is not None), None)
    if file is None or not most: return file
    promise(file, 0, most)
    if spare() >= 0: return file
    os.close(file)


FILM = 8 << 30                               # what the process that asked for a large film comes to hold more than before, without its helpers
films = 0                                    # those this process is at, or helps with. One inside another never waits for it


def largest():
    """A place for a film, or None when there is no memory for a large one beside those that are being drawn. The first one always
    gets one. What helpers hold counts as free, as a film goes before them: once it is promised its memory the others see that
    there is too little, and let go of as many as it takes. One at a time looks."""
    import fcntl
    with open(os.open(lies("door", 0), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "rb") as door:
        fcntl.flock(door, fcntl.LOCK_EX)
        first = not any(True for _ in told("film"))
        if not first and spare()+sum(weight(process, own=True) for process, _ in told("core")) < FILM: return
        file = next((file for k in range(99) if (file := taken(k, "film")) is not None), None)
        if file is None: raise OSError("No place for a film")
        try: promise(file, os.getpid(), weight()+FILM)
        except BaseException: os.close(file); raise
        return file


@contextmanager
def film(waits=None):
    """While a whole film is drawn. The first one begins at once, with every core and the chip. Another begins as soon as there is
    room for it beside the others, or when they are done, whichever Ashen of this user they come from. Together they would take
    about as long, and more memory than there is. `waits` hears None when that begins, and then how many seconds it took. Gives
    a call for when the film has shown what it holds."""
    global films
    file = began = None
    said = False
    try:
        while not films:
            try: file = largest()
            except OSError: break                                # where no file can be locked each goes by itself, as spare() says
            if file is not None: break
            began = began or monotonic()
            if waits and not said and monotonic()-began > 1: said = waits(None) or True
            sleep(.2)
        films += 1
        try:
            if waits and began: waits(monotonic()-began)
            yield lambda: file is not None and promise(file, os.getpid(), 0)
        finally: films -= 1
    finally:
        if file is not None: os.close(file)


@contextmanager
def held(most):
    """Cores that no helper has now, at most so many of them, for as long as this goes on. Gives how many there are."""
    files = [*islice((file for k in range(cores()-1) if (file := taken(k)) is not None), max(0, most))]
    try: yield len(files)
    finally:
        for file in files: os.close(file)


def seats():
    """How many cores no helper has now."""
    return sum((file := taken(k)) is not None and not os.close(file) for k in range(cores()-1))


def union(spans, low=0., high=float("inf")):
    """Seconds in which at least one of some spans ran."""
    total = 0.
    for a, b in sorted(spans):
        a, low = max(a, low), max(low, min(b, high))
        total += max(0., low-a)
    return total


class Machine:
    """What a piece of work made of this machine, from the first line to the last."""
    accounts = []                                                # those that are open

    def __enter__(self):
        self.began, self.cpu, self.spans, self.helpers = monotonic(), process_time(), [], 0
        self.frame_helpers = self.late = 0
        self.accounts.append(self)
        return self

    def __exit__(self, *problem):
        self.accounts.remove(self)

    @classmethod
    def note(cls, cpu, spans):
        """Seconds of a core that a helper used, and when the chip worked."""
        for one in cls.accounts:
            one.cpu -= cpu
            one.spans.extend(spans)

    def waited(self, seconds):
        """Seconds in line behind other films. They say nothing about how well the cores were used."""
        self.began, self.late = self.began+seconds, self.late+seconds

    @classmethod
    def most(cls, helpers, frames=False):
        for one in cls.accounts:
            one.helpers = max(one.helpers, helpers)
            if frames: one.frame_helpers = max(one.frame_helpers, helpers)

    def told(self):
        """How many cores were at work on average, the most helpers at once, and the part of the time the chip had work."""
        wall = monotonic()-self.began
        out = {"cores": round((process_time()-self.cpu)/wall, 1), "helpers": self.helpers, "frame_helpers": self.frame_helpers}
        if self.late: out["waited"] = round(self.late, 1)
        return {**out, "chip": round(union(self.spans, self.began)/wall, 2)} if self.spans else out
