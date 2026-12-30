"""Who has which item of a loop, and what came of it. All that whoever asks and the foreman of the crew know in common stands
here, and nothing about items stands anywhere else."""
from bisect import bisect_left
from collections import defaultdict
import threading

SLICE = .1                                   # seconds of work somebody takes at once. When it turns out longer he gives back what he has not begun
DONE, FAILED = "done", "failed"


class Kind:
    """Items that share what the first of them makes, so each worker that comes to them pays for that."""
    def __init__(self):
        self.items, self.low, self.free = [], 0, 0               # their numbers, the place before which none is nobody's, how many are
        self.overlap = 0                                        # neighbouring views another renderer must draw again
        self.at, self.met = 0, set()                             # how many work on these, and who has done one
        self.first, self.count, self.busy, self.chip = None, 0, 0., 0.       # seconds of a first one, and of so many others, on the chip too


class Table:
    """Every item is nobody's (None), somebody's, done or failed. The first answer to one counts and stays. No item at or after
    the first failure is given out, so no later failure can come before it."""

    def __init__(self, count, kin=None, builds=False, sequence=0):
        self.sequence = sequence
        self.load, self.following = 0., {}          # recent GPU occupancy and the next frame each renderer can reuse views for
        self.kinds, self.with_, self.builds = defaultdict(Kind), {}, builds     # with_ has the kind each worker is at
        self.kin = [self.kinds[one] for one in kin or [None]*count]
        for k, one in enumerate(self.kin):
            one.items.append(k)
            one.free += 1
        self.who, self.answers = [None]*count, {}
        self.at = 0                          # the item wanted now
        self.free = self.stop = self.window = count      # how many are nobody's, the first failure, how far ahead of the one wanted
        self.came, self.workers = 0, 1
        self.news = threading.Condition()

    def stretch(self, one, end, workers):
        """How many consecutive frames fit, leaving space for the other renderers' results."""
        first = one.items[one.low]
        room = min(one.free, end-first, self.window//max(2, workers), 3*self.sequence)
        if 2*self.minimum(one) <= one.free <= 2*room:
            room = (one.free+1)//2
        # A reel can return to the same layers after a blend, and a worker
        # that stopped can leave a hole before another renderer's frames.
        for k in range(first+1, first+room):
            if self.kin[k] is not one or self.who[k] is not None: return k-first
        return room

    @staticmethod
    def minimum(one):
        """Give a cold renderer at least eight exposure windows to amortize its first one."""
        return 8*(one.overlap+1)

    def worth_split(self, one, run):
        """The idle GPU time in a run must cover drawing its neighbours again."""
        return self.load < .97 and run >= self.minimum(one) and run*(1-self.load) > self.load*one.overlap

    def claim(self, worker, pace, after=0, stay=False):
        """Items in a row for a worker who can begin `after` so many seconds: from the first that is nobody's, or past those
        that others will have done by then. With `stay` only of the kind it is at. One of a kind nobody has timed takes `pace`."""
        with self.news:
            end = min(self.stop, self.at+self.window)
            one = self.with_.get(worker)
            # Drain pending pictures before switching back to a returned frame,
            # even if it belongs to a different stretch of the same shot.
            gap = self.sequence > 1 and self.at < end and self.who[self.at] is None
            if gap and stay: return range(0)
            same = one and self.next(one, end)
            if same and self.sequence > 1:
                first = one.items[one.low]
                if gap: same = first == self.at
                elif one.overlap and one.at > 1 and self.following.get(worker) != first:
                    # Jumping past another run is cold even on the same cut.
                    # Look for a different cut if this tail belongs to its neighbour.
                    same = self.worth_split(one, self.stretch(one, end, one.at))
            if not same:
                if stay or not (one := self.best(pace, end)[1]): return range(0)
                if old := self.with_.get(worker): old.at -= 1
                self.following.pop(worker, None)
                self.with_[worker] = one
                one.at += 1
            if self.builds and worker not in one.met: after += self.costs(one, pace)[1]
            skip = 0 if self.sequence > 1 else int(after/self.costs(one, pace)[0]*(one.at-1))
            nobodys = [k for k in one.items[one.low:one.low+skip+1] if k < end and self.who[k] is None]
            first = last = nobodys[-1]
            most = max(1, min(self.free//(4*self.workers), int(SLICE/max(one.busy/one.count, 1e-9)))) if one.count else 1
            if one.overlap:
                most = max(1, self.stretch(one, end, one.at))
            elif self.sequence > 1 and one.count:
                # Reserve consecutive frames but deliver each as soon as it is ready.
                # Leave room for other workers inside the output memory window.
                # Don't keep splitting the tail into runs shorter than a few exposures.
                share = max(self.sequence//2, one.free//max(2, self.workers))
                most = max(1, min(self.sequence, self.window//max(2, self.workers), share))
            while last < min(end, first+most) and self.who[last] is None and self.kin[last] is one:
                self.who[last] = worker
                last += 1
            if one.overlap: self.following[worker] = last
            self.free -= last-first
            one.free -= last-first
            return range(first, last)

    def next(self, one, end):
        """Whether one of these can be had."""
        while one.low < len(one.items) and self.who[one.items[one.low]] is not None: one.low += 1
        return one.low < len(one.items) and one.items[one.low] < end

    def best(self, pace, end=None, part=1.):
        """The kind somebody new is needed for most: the first nobody is at, or else where his share is most above what coming
        there costs. Gives also how many seconds that is, if others can take over that part of the work. While the chip has
        all it can do, for longer than it takes to come to a kind, that is nothing."""
        if self.sequence and end is None and self.load >= .97:
            return 0., None                    # no new renderer on a full GPU, even for another cut
        if self.sequence > 1 and end is not None and self.at < end and self.who[self.at] is None:
            # Already running. Always take the frame blocking delivery, however short the run.
            wanted = self.kin[self.at]
            if self.next(wanted, end): return 0., wanted
        gain, best, new, at = 0., None, None, [one for one in self.kinds.values() if one.at and one.count]
        full = not self.sequence and sum(one.at*one.chip/max(one.busy, 1e-9) for one in at) > .9 and sum(one.free*one.chip/one.count for one in at) > self.costs(Kind(), 0.)[1]
        if self.sequence > 1 and end is None:
            # A different cut can start only when its frames fit in memory.
            limit = min(self.stop, self.at+self.window)
        else:
            limit = self.stop if end is None else end
        for one in self.kinds.values():
            if not one.free or not self.next(one, limit): continue
            if self.sequence > 1 and one.at:
                # Both a new hire and an idle helper must earn the cost of a
                # cold window. Wait for the first frame to say what it keeps.
                if not one.met: continue
                if one.overlap:
                    if not one.count or not self.worth_split(one, self.stretch(one, limit, one.at+1)): continue
            each, opening = self.costs(one, pace)
            new = new or not one.at and one
            if self.sequence and end is not None:
                # Already running. The cost of starting a process is sunk.
                if best is None or one.items[one.low] < best.items[best.low]: best = one
                continue
            if self.sequence > 1:
                # A survey is shared. A helper still pays for local setup.
                if one.at and one.free < self.sequence//4: continue
                opening = min(opening, each*self.sequence/8)
            if (more := part*(one.free*each/(one.at+1)+(-opening if one.at else opening))) > gain: gain, best = more, one
        # GPU timestamps overlap CPU preparation and the other queues. They
        # cannot tell whether another core can prepare a run of frames.
        if self.sequence and end is not None: return 0., best
        return (0., new) if full else (gain, new or best)

    def costs(self, one, pace):
        """Seconds for an item of a kind, and for coming to it. What nobody came to yet may cost as much as the worst so far."""
        each = max(1e-9, one.busy/one.count if one.count else pace)
        if not self.builds: return each, 0.
        return each, max(0., (max(q.first or 0. for q in self.kinds.values()) if one.first is None else one.first)-each)

    def pace(self, worker):
        one = self.with_.get(worker)
        return one.busy/one.count if one and one.count else 0.

    def timed(self, worker, k, count, seconds, chip=0.):
        """How long somebody needed for so many of the kind of item k, and how much of it the chip worked. The first he does
        of a kind stands alone."""
        with self.news:
            one = self.kin[k]
            if self.builds and worker not in one.met: one.first = min(seconds, one.first or seconds)
            else: one.count, one.busy, one.chip = one.count+count, one.busy+seconds, one.chip+chip
            one.met.add(worker)

    def settle(self, k, state, answer):
        with self.news:
            if self.who[k] in (DONE, FAILED): return
            if self.who[k] is None: self.free, self.kin[k].free = self.free-1, self.kin[k].free-1
            self.who[k], self.answers[k] = state, answer
            if state is FAILED: self.stop = min(self.stop, k)
            else: self.came += 1
            self.news.notify_all()

    def transfer(self, old, new, owed):
        """A new worker takes the place of the old one."""
        with self.news:
            self.following.pop(old, None)
            if old in self.with_: self.with_[new] = self.with_.pop(old)
            for k in owed: self.who[k] = new

    def give_back(self, worker):
        with self.news:
            self.following.pop(worker, None)
            if one := self.with_.pop(worker, None): one.at -= 1
            self.put_back(worker, range(self.at, len(self.who)))

    def put_back(self, worker, items):
        """Those of the items that are his are nobody's again."""
        with self.news:
            for k in items:
                if self.who[k] is worker:
                    one = self.kin[k]
                    if worker in self.following: self.following[worker] = min(k, self.following[worker])
                    # The items are ordered. Reopen only as far back as the first
                    # returned frame, even on a long film.
                    if one.low and k <= one.items[one.low-1]:
                        one.low = bisect_left(one.items, k, 0, one.low)
                    self.who[k], one.free = None, one.free+1
                    self.free += 1
            self.news.notify_all()

    def take(self, k, wait=False):
        """How item k ended and what it gave, or None as long as nobody knows."""
        with self.news:
            self.at = k
            if wait and k not in self.answers: self.news.wait(.1)
            if k in self.answers: return self.who[k], self.answers.pop(k)

    def mend(self, k, owner=DONE):
        """What failed elsewhere was done after all, or somebody took it over."""
        with self.news:
            self.who[k] = owner
            self.stop = next((j for j in range(k, len(self.who)) if self.who[j] == FAILED), len(self.who))
